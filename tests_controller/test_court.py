"""Physical G1 court checks. Synthetic flight and full-controller episodes are distinct."""
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from g1_badminton.demo import contact_feed
from g1_badminton.experiment import kinematics, run
from g1_badminton.reference import TIMES, forehand, place, standing
from g1_badminton.scene import FACE_X, Grip, face, make_model
from g1_badminton.shuttle import Feed, Shuttle
from twist_baseline.controller import Controller, FrozenPolicy, JOINTS


@pytest.fixture(scope="module")
def weights():
    return FrozenPolicy()


def test_payload_inertia_and_mapping():
    empty, loaded = make_model(), make_model(Grip())
    assert (loaded.nq,loaded.nv,loaded.nu)==(32,31,25)
    assert [loaded.joint(i+1).name for i in range(25)]==JOINTS
    assert [loaded.actuator(i).name for i in range(25)]==JOINTS
    np.testing.assert_array_equal(loaded.actuator_trnid,empty.actuator_trnid)
    np.testing.assert_allclose(loaded.body_mass.sum()-empty.body_mass.sum(),.085,atol=1e-12)
    racket = loaded.body("racket")
    assert loaded.body("right_rubber_hand").id == racket.parentid[0]
    assert racket.jntnum[0] == 0
    center = (.016*(.075+FACE_X-.1)/2+.034*FACE_X)/.085
    np.testing.assert_allclose(racket.ipos,[center,0,0],atol=1e-10)
    # Transverse principal moments exceed axial inertia for a long thin racket.
    axial, small, large = sorted(racket.inertia)
    assert .00012 < axial < .00022 and .004 < small < large < .005
    heavier_head = make_model(replace(Grip(),rim_mass_fraction=.55)).body("racket")
    assert np.isclose(heavier_head.mass[0],.085) and heavier_head.ipos[0] > center
    ids = loaded.geom_bodyid==racket.id
    assert not loaded.geom_contype[ids].any() and not loaded.geom_conaffinity[ids].any()


def test_rigid_face_pose_and_velocity():
    grip = Grip.rolled(80)
    model = make_model(grip)
    d=mujoco.MjData(model)
    pose = forehand(2.65)[1]
    velocity = np.random.default_rng(23).normal(size=model.nv)
    kinematics(model,d,pose,velocity)
    initial=face(model,d)
    hand=d.body("right_rubber_hand")
    relative=np.empty(9)
    mujoco.mju_quat2Mat(relative,np.asarray(grip.quat))
    rotation=hand.xmat.reshape(3,3)@relative.reshape(3,3)
    expected=hand.xpos+hand.xmat.reshape(3,3)@grip.pos+rotation[:,0]*FACE_X
    np.testing.assert_allclose(initial.center,expected,atol=1e-12)
    np.testing.assert_allclose(initial.normal,rotation[:,2],atol=1e-12)
    dt=1e-7
    mujoco.mj_integratePos(model,pose,velocity,dt)
    kinematics(model,d,pose,velocity)
    after=face(model,d)
    np.testing.assert_allclose((after.center-initial.center)/dt,initial.velocity,atol=3e-6)
    np.testing.assert_allclose((after.normal-initial.normal)/dt,np.cross(initial.omega,initial.normal),atol=4e-6)


def test_reference_limits_support_and_placement():
    model=make_model(Grip())
    data=mujoco.MjData(model)
    feet=[model.body(side+"_ankle_roll_link").id for side in ("left","right")]
    for t in np.linspace(0,6,301):
        ref,pose=place(forehand(t),[-2,.3],.4,np.zeros(2))
        assert np.isfinite(ref).all() and ref.shape==(33,)
        np.testing.assert_array_equal(ref[8:],pose[7:])
        assert (pose[7:] >= model.jnt_range[1:,0]).all() and (pose[7:] <= model.jnt_range[1:,1]).all()
        data.qpos[:]=pose
        mujoco.mj_kinematics(model,data)
        if t==0:
            start=data.xpos[feet].copy()
        np.testing.assert_array_equal(start,data.xpos[feet])
    for t in TIMES[1:-1]:
        left, right = forehand(t-1e-4)[0], forehand(t+1e-4)[0]
        np.testing.assert_allclose(left,right,rtol=0,atol=2e-9)


@pytest.mark.parametrize("velocity,clear,region", [((5,0,4),True,"opponent"),((5,0,0),False,None),
                                                    ((5,6,5),True,"out")])
def test_synthetic_flight(velocity,clear,region):
    s=Shuttle(Feed(0,(-2,0,1.3),velocity))
    for i in range(2000):
        s.advance(i*.001,.001)
    assert s.stopped and s.hit is None and s.net["clear"] is clear
    assert (s.landing["region"] if s.landing else None)==region


def test_feed_replay_and_miss(tmp_path,weights):
    def episode(name,case):
        return run(tmp_path/name,"contact",feed=contact_feed(case),weights=weights)
    a=episode("first","nominal")
    b=episode("second","nominal")
    missed=episode("miss","wide")
    assert a["hit"] == b["hit"] and 2.55 < a["hit"]["time"] < 2.65
    assert missed["hit"] is None and missed["landing"]["region"]=="own"
    assert not a["fall"] and a["recovery_min_height_m"]>.7
    # One-way impact: identical robot trajectories across hits and misses.
    with np.load(tmp_path/"first"/"actual.npz") as first, np.load(tmp_path/"miss"/"actual.npz") as last:
        np.testing.assert_array_equal(first["qpos"],last["qpos"])
    p=np.array(a["hit"]["incoming"])
    q=np.array(a["hit"]["outgoing"])
    u=np.array(a["hit"]["surface"])
    n=np.array(a["hit"]["normal"])
    assert abs(np.dot(q-u,n)+.8*np.dot(p-u,n)) < 1e-9


def test_court_reset_and_tracker_isolation(weights):
    a,b=(Controller(weights=weights,model=make_model(Grip())) for _ in range(2))
    ref=standing()[0]
    a.step(ref)
    assert not np.any(b.history) and not np.any(b.last_action)
    original=a.data.qpos.copy()
    a.reset()
    assert not np.any(a.last_action) and not np.any(a.history) and a.data.time==0
    b.step(ref)
    a.step(ref)
    np.testing.assert_array_equal(original,b.data.qpos)
    np.testing.assert_array_equal(original,a.data.qpos)


def test_open_grip_physical_return(tmp_path, weights):
    result = run(tmp_path/"lift","contact",grip=Grip.rolled(96),feed=contact_feed("nominal"),weights=weights)
    assert result["legal_return"] and not result["fall"]
    assert result["hit"]["time"] < result["net"]["time"] < result["landing"]["time"]
    assert result["net"]["clearance_m"] > .15
    assert result["landing"]["region"] == "opponent"


def test_display_state_isolation(tmp_path, weights):
    def inspect(model, data, t):
        mujoco.mj_resetData(model, data)
        model.opt.gravity[:] = 0
    for key, draw in [("headless",None),("display",inspect)]:
        run(tmp_path/key,"swing",seconds=.1,weights=weights,display=draw)
    with np.load(tmp_path/"headless"/"actual.npz") as expected, np.load(tmp_path/"display"/"actual.npz") as actual:
        np.testing.assert_array_equal(actual["qpos"],expected["qpos"])
