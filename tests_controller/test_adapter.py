"""Intermediate parity and episode lifecycle checks for the pinned G1 adapter."""
import ast
from collections import deque

import mujoco
import numpy as np
import pytest
import torch

from twist_baseline.controller import Controller, FrozenPolicy, STAND, pd_control
from twist_baseline.motion import Motion
from test_contract import UPSTREAM, definitions


@pytest.fixture(scope="module")
def weights():
    return FrozenPolicy()


def test_nonstanding_intermediates(weights):
    path = UPSTREAM / "deploy_real/server_low_level_g1_sim.py"
    scope = dict(np=np)
    definitions(path, scope)
    definitions(UPSTREAM / "deploy_real/data_utils/rot_utils.py", scope, ["quatToEuler"])
    # Read the upstream constructor's assignments without its viewer/Redis setup.
    cls = scope["RealTimePolicyController"]
    oracle = cls.__new__(cls)
    scope["self"] = oracle
    attrs = {"default_dof_pos", "stiffness", "damping", "torque_limits", "action_scale", "ankle_idx"}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "attr", None) in attrs:
            exec(compile(ast.Module([node], []), str(path), "exec"), scope)

    sim = Controller(weights=weights)
    oracle.data = sim.data
    motion = Motion()
    reference, qpos = motion.frame(0.84)
    sim.reset(qpos)
    rng = np.random.default_rng(802)
    sim.data.qvel[:] = rng.normal(size=31)
    mujoco.mj_forward(sim.model, sim.data)
    previous = rng.normal(size=23).astype("f")
    history = deque(rng.normal(size=(10, 105)).astype("f"), maxlen=10)
    sim.tracker.last_action = previous.copy()
    sim.history.extend(row.copy() for row in history)
    reference[[27, 32]] = [0.923456789, -1.132456789]

    q, v, body, vel, _, _, quat, gyro = oracle.extract_data()
    mimic, wrists = scope["extract_mimic_obs_to_body_and_wrist"](reference.astype("f"))
    vel[oracle.ankle_idx] = 0
    current = np.r_[mimic, gyro*0.25, scope["quatToEuler"](quat)[:2],
                    body-oracle.default_dof_pos, vel*0.05, previous]
    expected_obs = np.r_[current, np.asarray(history).ravel()].astype("f")
    np.testing.assert_allclose(sim.tracker.observation(sim.data, reference), expected_obs, rtol=0, atol=1e-7)
    with torch.inference_mode():
        action = weights.module(torch.from_numpy(expected_obs)[None]).numpy()[0]
    body_target = oracle.default_dof_pos + np.clip(action, -10, 10)*oracle.action_scale
    expected_target = scope["aggregate_wrist_dof_pos"](body_target, wrists)
    target = sim.tracker.targets(sim.data, reference)
    np.testing.assert_allclose(sim.last_action, action, rtol=0, atol=1e-7)
    np.testing.assert_allclose(target, expected_target, rtol=0, atol=1e-7)
    history.append(current.astype("f"))
    np.testing.assert_array_equal(sim.history, history)
    raw = (expected_target-q)*oracle.stiffness-v*oracle.damping
    torque, saturated = pd_control(target, sim.data)
    np.testing.assert_allclose(torque, np.clip(raw, -oracle.torque_limits, oracle.torque_limits), atol=1e-5, rtol=0)
    assert saturated == np.count_nonzero(abs(raw) > oracle.torque_limits) > 0


def test_independent_seeded_replay(weights):
    first, second = Controller(weights=weights), Controller(weights=weights)
    assert first.policy is second.policy
    assert all(not p.requires_grad for p in first.policy.parameters())
    motion = Motion()
    def replay(sim):
        t = np.random.default_rng(91).uniform(0, motion.duration)
        sim.reset(motion.frame(t)[1])
        assert not np.any(sim.history) and not np.any(sim.last_action)
        assert not np.any(sim.data.qvel) and sim.data.time == 0
        rows = []
        for i in range(1, 7):
            sim.step(motion.frame(t+i*0.02)[0])
            rows.append(np.r_[sim.data.qpos, sim.last_action, sim.history[-1]])
        assert np.isfinite(rows).all()
        return rows

    trajectory = replay(first)
    assert not np.any(second.history) and not np.any(second.last_action)
    snapshot = first.data.qpos.copy()
    np.testing.assert_array_equal(trajectory, replay(second))
    np.testing.assert_array_equal(first.data.qpos, snapshot)
    np.testing.assert_array_equal(trajectory, replay(first))


@pytest.mark.parametrize("bad", [np.zeros(32), np.zeros((1, 33)), np.full(33, np.nan), np.full(33, np.inf)])
def test_bad_reference_is_atomic(weights, bad):
    sim = Controller(weights=weights)
    sim.step(STAND)
    history, action, qpos = np.array(sim.history), sim.last_action.copy(), sim.data.qpos.copy()
    with pytest.raises(ValueError):
        sim.step(bad)
    np.testing.assert_array_equal(history, sim.history)
    np.testing.assert_array_equal(action, sim.last_action)
    np.testing.assert_array_equal(qpos, sim.data.qpos)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA passthrough")
def test_cuda_inference_on_cpu_rollout(weights):
    sim = Controller(weights=weights)
    gpu = FrozenPolicy(device="cuda")
    motion = Motion()
    sim.reset(motion.frame(0)[1])
    max_abs_error = 0.0
    for tick in range(1, 21):
        reference = motion.frame(tick*0.02)[0]
        observation = sim.tracker.observation(sim.data, reference)
        action = gpu.infer(observation)
        np.testing.assert_array_equal(action, gpu.infer(observation))
        sim.step(reference)
        max_abs_error = max(max_abs_error, float(np.max(np.abs(action-sim.last_action))))
    assert max_abs_error < 2e-5
