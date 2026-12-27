"""Release decisions and physical rollouts against the scalar contracts."""
import gymnasium as gym
import numpy as np
import pytest
import torch

from g1_badminton.curriculum import Curriculum, split_of
from g1_badminton.shuttle import Feed
from g1_badminton.env import EventReward, ForehandEnv, decode_action
from g1_badminton.planner import Motion, branch_time
from g1_badminton.rewards import SparseReward, ShapedReward
from g1_badminton.warp_env import BatchedMotion, WarpForehandEnv, branch_times, reward_components
from g1_badminton.warp_shuttle import OPPONENT, OUT


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_actions_and_motion(device):
    motion = BatchedMotion(device)
    actions = torch.tensor([[0.]*6, [-1, 1, -1, 1, 1, -1], [1, -1, 1, -1, -.4, .3],
                            [.45, .72, -.26, .48, -.21, -.98]], device=device)
    releases = torch.tensor([2.23, 2.35, 2.351, 2.47], dtype=torch.float64, device=device)
    params = motion.decode(actions)
    branches = branch_times(releases)
    refs = motion.references(params, branches)
    assert refs.shape == (4, 300, 33)
    for i, (a, release) in enumerate(zip(actions.cpu().numpy(), releases.tolist())):
        swing = decode_action(a)
        expected = [*vars(swing.base).values(), swing.lateral_m, swing.vertical_m]
        np.testing.assert_allclose(params[i].cpu(), expected, atol=1e-14, rtol=0)
        branch = branch_time(release)
        assert branches[i] == branch
        cpu = Motion(branch, swing)
        target = np.stack([cpu(k*.02)[0] for k in range(1, 301)]).astype(np.float32)
        np.testing.assert_allclose(refs[i].cpu(), target, rtol=0, atol=1e-7)
        prefix = round(branch*50)
        torch.testing.assert_close(refs[i, :prefix], motion.nominal[:prefix].float(), rtol=0, atol=0)
    for bad in (1.01, -1.01, np.nan, np.inf):
        with pytest.raises(ValueError):
            motion.decode(actions.fill_(bad))


def test_planner_withdrawals():
    motion = BatchedMotion("cpu")
    branches = branch_times(torch.tensor([2.3, 2.4], dtype=torch.float64))
    for branch, refs in zip(branches.tolist(), motion.withdrawal(branches), strict=True):
        withdrawal = Motion(branch, None)
        expected = np.stack([withdrawal(k*.02)[0] for k in range(1, 301)])
        np.testing.assert_array_equal(refs.numpy(), expected.astype(np.float32))


@pytest.mark.parametrize("reward", [SparseReward(), ShapedReward(), EventReward()])
def test_reward_parity(reward):
    base = dict(contact=True, contact_x_m=-1., contact_s=2.6, net_s=3., net_clear=True,
                legal_return=True, landing_region="opponent", min_miss_m=0., fall=False,
                recovered=True, truncated=False, stroke_slip_m_s=.07, saturation_fraction=.01,
                abstained=False)
    rows = [base, dict(base, legal_return=False, net_clear=False, fall=True),
            dict(base, net_s=2.4, landing_region="out", legal_return=False, truncated=True),
            dict(base, contact=False, legal_return=False, min_miss_m=.03, stroke_slip_m_s=1.),
            dict(base, contact=False, legal_return=False, min_miss_m=.02, truncated=True),
            dict(base, contact_x_m=.1, legal_return=False, saturation_fraction=.6),
            dict(base, abstained=True), dict(base, abstained=True, contact=False, min_miss_m=.02)]
    tensors = {key: torch.tensor([row[key] for row in rows]) for key in base if key != "landing_region"}
    tensors["landing_region"] = torch.tensor([OPPONENT, OPPONENT, OUT, OUT, OUT, OUT, OPPONENT, OPPONENT])
    terms = reward_components(reward, tensors)
    for i, row in enumerate(rows):
        assert {k: v[i].item() for k, v in terms.items()} == pytest.approx(reward.components(row))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nominal_and_selective_reset():
    pytest.importorskip("mujoco_warp")
    env = WarpForehandEnv(256, reward="shaped")
    try:
        curriculum = Curriculum()
        feed = curriculum.sample(np.random.default_rng(7))
        obs, _ = env.reset(options={"feed": feed})
        assert obs.is_cuda and obs.shape == (256, 7)
        with ForehandEnv(reward="shaped") as cpu:
            initial, _ = cpu.reset(options={"feed": feed})
            target, score, done, limit, scalar = cpu.step(np.zeros(6))
        np.testing.assert_array_equal(obs.cpu(), np.tile(initial, (env.nworld, 1)))
        a = torch.zeros(env.nworld, 6, device=env.device)
        with pytest.raises(ValueError):
            env.step(a+1.1)
        final, reward, terminated, truncated, info = env.step(a)
        assert all(v.is_cuda for v in (final, reward, terminated, truncated))
        assert all(t.is_cuda for k, t in info.items() if k != "reward_components")
        assert terminated.all() and not truncated.any()
        assert info["contact"].all() and info["legal_return"].all() and info["recovered"].all()
        assert (info["contact_s"] < info["net_s"]).all() and (info["net_s"] < final[:, 0]).all()
        assert (reward > 15).all() and (reward <= 16).all()
        assert done and not limit and scalar["legal_return"] and scalar["recovered"]
        assert (reward-score).abs().max() < .01
        np.testing.assert_allclose(final.cpu(), np.tile(target, (env.nworld, 1)), atol=.005, rtol=0)
        print("nominal worlds, returns, recoveries, mean reward:", env.nworld,
              info["legal_return"].sum().item(), info["recovered"].sum().item(), reward.mean().item())
        saved = env.sim.qpos.clone()
        history = env.controller.tracker.history.clone()
        mask = torch.arange(env.nworld, device=env.device) % 2 == 0
        replay, _ = env.reset(mask=mask, options={"feed": feed})
        for state, prefix in zip(env._robot_state(), env._prefix, strict=True):
            torch.testing.assert_close(state[mask], prefix[mask], rtol=0, atol=0)
        torch.testing.assert_close(env.sim.qpos[~mask], saved[~mask])
        torch.testing.assert_close(env.controller.tracker.history[~mask], history[~mask])
        torch.testing.assert_close(replay[mask], obs[mask])
        torch.testing.assert_close(replay[~mask, 1:], final[~mask, 1:])
        last, r, t, u, details = env.step(a)
        assert torch.equal(details["valid"], mask) and torch.equal(t, mask)
        assert not u.any() and not r[~mask].any()
        torch.testing.assert_close(last[~mask], final[~mask])
        assert details["legal_return"][mask].all() and details["recovered"][mask].all()
        # Floating point contact reductions can vary on replay. Check the
        # trajectory separately from the exact checkpoint restoration above.
        torch.testing.assert_close(last[mask], final[mask], rtol=0, atol=1e-4)
        with pytest.raises(gym.error.ResetNeeded, match="reset"):
            env.step(a)
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("stage", [None, "central"])
def test_seeded_launch_and_time_limit(stage):
    pytest.importorskip("mujoco_warp")
    curriculum = Curriculum(start=stage) if stage else None
    env = WarpForehandEnv(3, curriculum=curriculum, max_seconds=2.5, reward="sparse")
    scalar = ForehandEnv(curriculum=curriculum, max_seconds=2.5)
    try:
        expected, _ = scalar.reset(seed=19)
        obs, _ = env.reset(seed=19)
        np.testing.assert_allclose(obs[0].cpu(), expected, rtol=0, atol=1e-12)
        assert torch.unique(obs, dim=0).shape[0] == 3
        if stage:
            for row in obs.tolist():
                assert split_of(Feed(row[0], tuple(row[1:4]), tuple(row[4:]))) == "train"
        next_obs, _ = env.reset(mask=[True, False, True])
        assert torch.equal(obs[1], next_obs[1]) and not torch.equal(obs[0], next_obs[0])
        replay, _ = env.reset(seed=19)
        torch.testing.assert_close(obs, replay, atol=0, rtol=0)
        out, r, t, u, info = env.step(torch.zeros(3, 6, device=env.device))
        assert u.all() and not t.any() and not info["recovered"].any()
        assert not r.any() and (info["seconds"] == 2.5).all()
        assert (out[:, 0] == 2.5).all()
        assert info["branch_s"].tolist() == [branch_time(x) for x in obs[:, 0].tolist()]
    finally:
        env.close()
        scalar.close()
