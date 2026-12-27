from types import SimpleNamespace

import numpy as np
import pytest
import torch

from g1_badminton import throughput as bench
from g1_badminton.warp_controller import WarpController
from g1_badminton.warp_motion import samples
from twist_baseline.controller import STAND


def test_parity_commands_and_reset():
    initial, refs, _ = samples(bench.SWING, False, 130)
    np.testing.assert_array_equal(bench.initial_pose("forehand"), initial)
    for frame in (1, 130):
        np.testing.assert_array_equal(bench.reference("forehand", frame), refs[frame-1])
        np.testing.assert_array_equal(bench.reference("stand", frame), STAND.astype(np.float32))
    assert bench.initial_pose("stand") is None


def test_aggregate_rates_and_mode_baselines():
    rows = [bench.rates(backend, size, 300, dict(wall_s=wall, warnings={}, falls=0))
            for backend, size, wall in (("cpu", 1, 6), ("cpu", 2, 4), ("cpu", 6, 15),
                                        ("warp", 16, 8))]
    bench.speedups(rows)
    gpu = rows[-1]
    assert gpu["physics_steps_s"] == 12000
    assert gpu["controller_frames_s"] == 600
    assert gpu["episodes_s"] == 2
    assert gpu["vs_cpu_1"] == 12
    assert gpu["vs_cpu_fastest"] == 4
    rows[1]["warnings"] = {"warning": 1}
    bench.speedups(rows)
    assert gpu["vs_cpu_fastest"] == 5


def test_batched_loop_keeps_transient_diagnostics():
    sim = SimpleNamespace(nworld=2, device="cpu", overflow=torch.zeros(2, dtype=torch.int32))
    tracker = SimpleNamespace(reference=torch.empty(2, 33))
    poses = torch.zeros(2, 32)
    commands = []

    def step():
        commands.append(tracker.reference.clone())
        poses[:, 2] = .79
        if len(commands) == 1:
            poses[0, 2] = .3
            return None, torch.tensor([True, False]), torch.tensor([0, 2])
        return None, torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.int64)

    gpu = SimpleNamespace(sim=sim, tracker=tracker, qpos=poses, step=step)
    trace, valid, flags = bench.gpu_loop(gpu, "forehand", 3)
    assert bench.falls(trace.numpy()) == 1
    assert valid.tolist() == [True, False]
    assert flags.tolist() == [0, 2]
    for i, command in enumerate(commands, 1):
        np.testing.assert_array_equal(command.numpy(), np.tile(bench.reference("forehand", i), (2, 1)))


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_smoke(cuda_graph):
    pytest.importorskip("mujoco_warp")
    result = bench.gpu_run("stand", 1, 2, profile=True, cuda_graph=cuda_graph)
    assert result["cuda_graph"] is cuda_graph
    stages = result["mean_ms_per_batched_frame"]
    if cuda_graph:
        assert stages["physics_graph"]["calls_per_frame"] == 1
        assert "physics" not in stages
    else:
        assert stages["physics"]["calls_per_frame"] == 20
    assert result["wall_s"] > 0
    assert result["falls"] == 0
    assert not result["warnings"]


def test_capture_failure_is_explicit_and_keeps_eager(monkeypatch):
    def unavailable():
        raise RuntimeError("unsupported device")

    monkeypatch.setattr(torch.cuda, "CUDAGraph", unavailable)
    gpu = WarpController.__new__(WarpController)
    gpu._graph = None
    with pytest.raises(RuntimeError, match="CUDA graph capture failed: unsupported device"):
        gpu.capture_physics()
    assert gpu._graph is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_graph_matches_eager_after_target_changes_and_partial_reset():
    wp = pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    from g1_badminton.warp_physics import WarpPhysics

    sim = WarpPhysics(2, court=True)
    gpu = WarpController(sim, bench.FrozenPolicy(device=sim.device))
    seconds = wp.to_torch(sim.data.time)
    mask = torch.tensor([True, False], device=sim.device)

    def rollout():
        gpu.reset()
        diagnostics = []
        states = []
        for frame in range(3):
            if frame == 2:
                gpu.reset(mask)
            gpu.tracker.reference[1, 27] = .1 * (frame + 1)
            diagnostics.append(gpu.step())
            states.append([x.clone() for x in (seconds, sim.qpos, sim.qvel, sim.ctrl,
                                              sim.sensors, gpu.tracker.target, gpu.tracker.history)])
        return states, diagnostics

    expected, diagnostics = rollout()
    before = seconds.clone()
    gpu.capture_physics()
    torch.testing.assert_close(seconds, before, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual, replay = rollout()
        for frame, (state, baseline) in enumerate(zip(actual, expected)):
            for value, reference in zip(state, baseline):
                torch.testing.assert_close(value, reference, atol=1e-4, rtol=1e-4)
            for value, reference in zip(replay[frame], diagnostics[frame]):
                assert torch.equal(value, reference)
        torch.testing.assert_close(seconds, seconds.new_tensor([.02, .06]))
