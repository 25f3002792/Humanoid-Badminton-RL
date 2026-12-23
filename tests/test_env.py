import numpy as np
import pytest
import mujoco
from gymnasium.utils.env_checker import check_env
from badminton_humanoid import BadmintonHumanoidEnv


@pytest.mark.parametrize("task", ["balance", "intercept", "return"])
def test_gym_api_and_deterministic_seed(task):
    env = BadmintonHumanoidEnv(task=task, randomize=True)
    try:
        check_env(env, skip_render_check=True)
        first, _ = env.reset(seed=42)
        second, _ = env.reset(seed=42)
        np.testing.assert_array_equal(first, second)
        assert env.action_space.shape == (23,)
        assert env.observation_space.shape == (113,)
        assert env.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    finally:
        env.close()


def test_time_limit_is_truncation_and_reset_is_required():
    env = BadmintonHumanoidEnv(max_seconds=.02)
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(np.zeros(23))
    assert truncated and not terminated and info["is_success"]
    with pytest.raises(RuntimeError):
        env.step(np.zeros(23))
    env.close()


def test_invalid_action_and_physical_fall():
    env = BadmintonHumanoidEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.full(23, np.nan))
    with pytest.raises(ValueError):
        env.step(np.zeros(2))
    env.data.qpos[2] = .5
    mujoco.mj_forward(env.model, env.data)
    _, _, terminated, truncated, info = env.step(np.zeros(23))
    assert terminated and not truncated and info["outcome"] == "fall"
    env.close()


def test_scoring_requires_contact_net_clear_and_in_bounds_landing():
    env = BadmintonHumanoidEnv(task="return")
    env.reset(seed=0)
    env.hit = True
    assert env._flight_events(np.array([-.1, 0., 2.]), np.array([.1, 0., 2.])) == 2
    assert env.cleared
    assert env._flight_events(np.array([3., 0., .1]), np.array([3., 0., -.1])) >= 10
    assert env.success and env.outcome == "legal_return"
    env.reset(seed=0)
    env._flight_events(np.array([3., 0., .1]), np.array([3., 0., -.1]))
    assert not env.success
    env.reset(seed=0)
    env.hit = True
    env._flight_events(np.array([-.1, 0., 1.]), np.array([.1, 0., 1.]))
    assert env.outcome == "net_or_side_fault" and not env.cleared
    env.reset(seed=0)
    env.hit = env.cleared = True
    env._flight_events(np.array([7., 0., .1]), np.array([7., 0., -.1]))
    assert not env.success
    env.close()


def test_real_step_contact_terminates_intercept_task():
    env = BadmintonHumanoidEnv(task="intercept")
    env.reset(seed=0)
    center, normal, _, _ = env.racket_state()
    env.shuttle_pos = center+.02*normal
    env.shuttle_vel = -20*normal
    _, reward, terminated, truncated, info = env.step(np.zeros(23))
    assert terminated and not truncated and reward > 4
    assert info["hit"] and info["is_success"] and info["outcome"] == "contact"
    env.close()


def test_random_rollouts_finite_and_finish():
    env = BadmintonHumanoidEnv(task="return", randomize=True)
    for seed in range(5):
        env.reset(seed=seed)
        env.action_space.seed(seed)
        for _ in range(env.max_steps):
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert np.isfinite(obs).all() and np.isfinite(reward)
            if terminated or truncated:
                break
        else:
            pytest.fail("Episode did not finish by the declared time limit")
    env.close()


def test_local_feeds_stay_on_own_side_and_above_ground():
    env = BadmintonHumanoidEnv(task="return", randomize=True, feed_spread=.25)
    for seed in range(25):
        env.reset(seed=seed)
        assert env.shuttle_pos[0] < 0 and env.shuttle_pos[2] > 0
    env.close()


def test_return_scoring_can_be_reached_by_simulated_outgoing_flight():
    # Inject an outgoing shot to test the flight-to-scoring pipeline, not a learned swing.
    env = BadmintonHumanoidEnv(task="return")
    env.reset(seed=0)
    env.shuttle_pos = np.array([-2., 0., 1.8])
    env.shuttle_vel = np.array([12., 0., 6.])
    env.hit = True
    for _ in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(np.zeros(23))
        if terminated or truncated:
            break
    assert info["net_cleared"] and info["outcome"] == "legal_return"
    env.close()
