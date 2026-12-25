"""Headless Gym API, physical reset and Phase 4G compatibility."""
from itertools import product

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from g1_badminton.demo import contact_feed
from g1_badminton.env import EventReward, ForehandEnv, decode_action
from g1_badminton.experiment import run
from g1_badminton.planner import Motion
from g1_badminton.reachability import measurements
from g1_badminton.reference import Forehand
from g1_badminton.spatial import SpatialForehand
from twist_baseline.controller import FrozenPolicy


@pytest.fixture(scope="module")
def weights():
    return FrozenPolicy()


def test_checker(weights):
    env = ForehandEnv(weights=weights)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_action_mapping():
    assert decode_action(np.zeros(6)) == SpatialForehand()
    assert decode_action([-1, 1, -1, 1, 1, -1]) == SpatialForehand(Forehand(-120,1.15,.85,10), .025,-.03)
    assert decode_action([0,0,0,0,-1,0]).lateral_m == -.05
    assert decode_action([0,0,0,0,0,1]).vertical_m == .06
    for signs in product((-1.,1.), repeat=6):
        action = decode_action(signs)
        assert abs(action.lateral_m)/.05+abs(action.vertical_m)/.06 <= 1
    for a in (np.zeros(4), np.zeros((1,6)), [np.nan]*6, [np.inf]*6, [-1.01]*6, [1.1]*6):
        with pytest.raises(ValueError):
            decode_action(a)


def test_reset_and_physical_isolation(weights):
    a, b = (ForehandEnv(weights=weights) for _ in range(2))
    try:
        with pytest.raises(gym.error.ResetNeeded):
            a.step(np.zeros(6))
        a.reset(seed=1)
        previous = a._episode
        x, info = a.reset(seed=23)
        assert previous.gi_frame is None
        y, _ = b.reset(seed=23)
        assert not info and x.shape == (7,)
        np.testing.assert_array_equal(x, y)
        x[:] = -1
        action = np.array([.25, -.2, .1, .3, -.8, .4])
        with pytest.raises(ValueError):
            a.step(np.ones(6)*2)
        first = a.step(action)
        second = b.step(action)
        np.testing.assert_array_equal(first[0], second[0])
        assert first[1:] == second[1:]
        assert first[2:4] == (True, False)
        with pytest.raises(gym.error.ResetNeeded):
            a.step(action)
        assert not np.array_equal(a.reset()[0], y)
    finally:
        a.close()
        b.close()
    a.close()
    assert a._episode is None and a._weights is None


def test_launch_observation_and_zero_spatial_parity(weights):
    feed = contact_feed("nominal")
    env = ForehandEnv(weights=weights, reward=EventReward(contact=.3, legal_return=2))
    try:
        obs, info = env.reset(options={"feed":feed})
        np.testing.assert_array_equal(obs, [feed.release, *feed.position, *feed.velocity])
        assert info == {}
        terminal, reward, done, truncated, result = env.step(np.zeros(6))
        assert done and not truncated and env.observation_space.contains(terminal)
        assert result["legal_return"] and reward == pytest.approx(2.3)
        assert result["recovered"] and result["min_miss_m"] == 0.
        assert result["seconds"] == 6.
        obs, _ = env.reset(options={"feed":feed})
        action = np.array([.5,-.5,.5,-.5,0,0])
        _, _, _, _, result = env.step(action)
        expected = measurements(run(None, "contact", feed=feed, weights=weights,
                                    swing_reference=Motion(2.4, Forehand(60,.925,1.075,-5))))
        assert all(result[k] == v for k,v in expected.items())
    finally:
        env.close()


def test_distribution_and_cutoff(weights):
    with pytest.raises(ValueError):
        ForehandEnv(arrival_ranges={"arrival_s":(2.5,3.)})
    env = ForehandEnv(weights=weights, arrival_ranges={"arrival_s":(2.55,2.55)}, max_seconds=2.5)
    try:
        obs, _ = env.reset(seed=20)
        assert obs[0] == 2.3
        terminal, _, done, truncated, result = env.step(np.zeros(6))
        assert not done and truncated and result["seconds"] == 2.5
        assert not result["recovered"] and env.observation_space.contains(terminal)
    finally:
        env.close()
