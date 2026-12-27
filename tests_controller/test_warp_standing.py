"""Tensor contract tests also run in the baseline CPU environment."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from g1_badminton.warp_controller import TensorTracker
from g1_badminton.warp_standing import compare, metrics, preflight
from twist_baseline.controller import BODY, DEFAULT, WRISTS, Controller, pd_control


def test_shared_states_and_reset():
    cpu = Controller(solver="Newton")
    tracker = TensorTracker(cpu.tracker.weights)
    assert preflight(cpu, tracker)["passed"]
    assert not tracker.history.any() and not tracker.last_action.any()


def test_raw_history_wrist_mapping_and_pd():
    action = torch.linspace(-12, 12, 23)
    tracker = TensorTracker(SimpleNamespace(device="cpu", module=lambda obs: action[None]))
    tracker.reference[27], tracker.reference[32] = .3, -.7
    pos, vel = torch.zeros(32), torch.arange(31).float()
    quat, gyro = torch.tensor([1., 0., 0., 0.]), torch.zeros(3)
    first = tracker.observation(pos, vel, quat, gyro)
    assert first.shape == (1155,) and not first[105:].any()
    assert not first[59:82][[4, 5, 10, 11]].any()
    target = tracker.targets(first)
    np.testing.assert_allclose(target[BODY], DEFAULT + .5*action.clamp(-10, 10).numpy())
    np.testing.assert_allclose(target[WRISTS], [.3, -.7])
    second = tracker.observation(pos, vel, quat, gyro)
    assert torch.equal(second[82:105], action)
    assert torch.equal(second[-105:], first[:105])
    assert not second[105:-105].any()
    for speed in (vel, -vel):
        expected, count = pd_control(target.numpy(), SimpleNamespace(qpos=pos.numpy(),
                                                                    qvel=speed.numpy()))
        torque, clipped = tracker.pd_control(target, pos, speed)
        np.testing.assert_allclose(torque, expected, atol=1e-6)
        assert clipped == count > 0


def test_fall_and_saturation():
    pose = np.zeros(32)
    pose[2] = .8
    pose[4] = np.sin(np.deg2rad(40))
    result = metrics([pose], 5, True)
    assert result["fell"] and result["max_tilt_deg"] == pytest.approx(80)
    assert result["saturation_fraction"] == .01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_single_world_standing():
    pytest.importorskip("mujoco_warp")
    report = compare(.04)
    assert report["preflight"]["passed"]
    assert not report["cpu_warnings"] and not report["overflow_warnings"]
    for key in ("cpu", "warp"):
        assert report[key]["finite"] and not report[key]["fell"]
        assert report[key]["frames"] == 2
    for key in ("min_pelvis_m", "mean_joint_rmse_rad", "max_tilt_deg", "saturation_fraction"):
        assert report["warp"][key] == pytest.approx(report["cpu"][key], abs=1e-4)


@pytest.mark.parametrize("worlds", [1, 16, 64, 128, 256])
def test_batch_matches_singletons(worlds):
    weights = Controller(solver="Newton").tracker.weights
    batch = TensorTracker(weights, worlds)
    single = TensorTracker(weights)
    rng = torch.Generator().manual_seed(42)
    pos, vel, quat, gyro = [torch.randn(worlds, width, generator=rng)
                            for width in (32, 31, 4, 3)]
    quat = torch.nn.functional.normalize(quat)
    batch.reference[:, 8] += torch.arange(worlds)*.001
    batch.reference[:, 27] = torch.arange(worlds)*.002
    batch.history.normal_(generator=rng)
    batch.last_action.normal_(generator=rng)
    obs = batch.observation(pos, vel, quat, gyro)
    for i in {0, worlds//2, worlds-1}:
        single.reference.copy_(batch.reference[i])
        single.history.copy_(batch.history[i])
        single.last_action.copy_(batch.last_action[i])
        expected = single.observation(pos[i], vel[i], quat[i], gyro[i])
        torch.testing.assert_close(obs[i], expected)
    target = batch.targets(obs)
    torque, counts = batch.pd_control(target, pos, vel)
    for i in {0, worlds//2, worlds-1}:
        single.reference.copy_(batch.reference[i])
        expected = single.targets(obs[i])
        torch.testing.assert_close(batch.last_action[i], single.last_action, atol=1e-4, rtol=0)
        torch.testing.assert_close(target[i], expected, atol=5e-5, rtol=0)
        control, count = single.pd_control(expected, pos[i], vel[i])
        torch.testing.assert_close(torque[i], control, atol=.008, rtol=0)
        assert counts[i] == count
    assert torch.equal(batch.history[:, -1], obs[:, :105])
    assert torch.equal(batch.history[:, :-1], obs[:, 210:].reshape(worlds, 9, 105))
    mask = torch.arange(worlds) % 2 == 0
    state = (batch.history, batch.last_action, batch.target, batch.reference)
    before = [x.clone() for x in state]
    batch.reset(mask)
    for x, old in zip(state, before):
        assert torch.equal(x[~mask], old[~mask])
    assert all(not x[mask].any() for x in state[:3])
    assert (batch.reference[mask] == batch.stand).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_batched_standing_reset():
    wp = pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    from g1_badminton.warp_controller import WarpController
    from g1_badminton.warp_physics import WarpPhysics
    from twist_baseline.controller import FrozenPolicy

    with torch.cuda.stream(torch.cuda.Stream()):
        sim = WarpPhysics(16)
        gpu = WarpController(sim, FrozenPolicy(device=sim.device))
        tracker = gpu.tracker
        mask = torch.arange(16, device=sim.device) % 2 == 1
        tracker.reference[:, 27] = mask.float()*.1
        initial = sim.qpos.clone()
        _, finite, flags = gpu.step()
        assert finite.all() and not flags.any()
        assert torch.equal(tracker.target[:, 19], tracker.reference[:, 27])
        state = (sim.qpos, sim.qvel, sim.ctrl, sim.sensors, wp.to_torch(sim.data.time),
                 wp.to_torch(sim.data.qacc_warmstart), tracker.history, tracker.reference,
                 tracker.last_action, tracker.target)
        before = [x.clone() for x in state]
        gpu.reset(mask)
        for x, old in zip(state, before):
            assert torch.equal(x[~mask], old[~mask])
        assert torch.equal(sim.qpos[mask], initial[mask])
        assert (tracker.reference[mask] == tracker.stand).all()
        for x in (sim.ctrl, sim.qvel, tracker.history, tracker.target, tracker.last_action):
            assert not x[mask].any()
        _, finite, flags = gpu.step()
        assert finite.all() and not flags.any()
        assert (sim.qpos[:, 2] > .4).all()
