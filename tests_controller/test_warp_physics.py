"""Optional smoke checks for the dedicated Warp environment."""
import mujoco
import pytest
import torch

pytest.importorskip("mujoco_warp")

from g1_badminton.warp_physics import WarpPhysics, newton_model
from g1_badminton.warp_smoke import compare

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_g1_newton_settings():
    model = newton_model()
    assert model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    assert model.opt.iterations == 50
    assert model.opt.timestep == .001
    with pytest.raises(ValueError):
        WarpPhysics(0)


@cuda
def test_views_control_and_reset():
    sim = WarpPhysics(2)
    stand = sim.qpos.clone()
    for view, width in [(sim.qpos, 32), (sim.qvel, 31), (sim.ctrl, 25)]:
        assert view.is_cuda and view.shape == (2, width)
    assert sim.ctrl.data_ptr() == sim.data.ctrl.ptr
    sim.ctrl[1, -1] = 1
    sim.step()
    assert not torch.equal(sim.qvel[0], sim.qvel[1])
    vel = sim.qvel.clone()
    sim.reset(stand[0], sim.qvel)
    assert torch.equal(sim.qvel, vel)
    assert torch.equal(sim.qpos, stand)
    assert not sim.ctrl.any()
    sim.reset()
    assert not sim.qvel.any()
    with pytest.raises(ValueError):
        sim.step(torch.zeros(23))


@cuda
def test_open_loop_smoke():
    report = compare()
    assert all(report["finite"].values())
    assert not report["overflow_worlds"]
    assert not report["cpu_warnings"]
    # Regression bounds for this seed and 10 ms horizon only.
    assert report["max_abs_error"]["qpos"] < 1e-5
    assert report["max_abs_error"]["qvel"] < 1e-3
