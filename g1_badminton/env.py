"""One release-time decision per stationary G1 forehand. No viewer or training loop."""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from twist_baseline.controller import FrozenPolicy
from .cloning import decode
from .experiment import contact_episode
from .planner import Motion, branch_time
from .reachability import ARRIVAL, launch, measurements
from .rewards import ShapedReward, SparseReward
from .shuttle import Feed, Shuttle
from .spatial import LIMITS, SpatialForehand


@dataclass(frozen=True)
class EventReward:
    contact: float = .1
    legal_return: float = 1.
    fall: float = -1.

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("Reward weights must be finite")

    def components(self, info):
        return {event: float(weight*info[event]) if event == "fall" or not info.get("abstained") else 0.
                for event, weight in vars(self).items()}

    def __call__(self, info):
        return sum(self.components(info).values())


def decode_action(action):
    """Phase 4E first four components, then Phase 4G radial L1 projection."""
    a = np.asarray(action)
    if (a.shape != (6,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all()
            or np.any(a < -1) or np.any(a > 1)):
        raise ValueError("Expected six finite actions in [-1, 1]")
    spatial = a[4:].astype(float)
    spatial /= max(1., np.abs(spatial).sum())
    return SpatialForehand(decode(a[:4]), *(LIMITS*spatial))


def _distribution(overrides):
    ranges = dict(ARRIVAL)
    for name, interval in (overrides or {}).items():
        if name not in ranges:
            raise ValueError(f"Unknown feed coordinate {name}")
        lo, hi = interval
        if not ARRIVAL[name][0] <= lo <= hi <= ARRIVAL[name][1]:
            raise ValueError(f"{name} must stay within {ARRIVAL[name]}")
        ranges[name] = (lo, hi)
    return np.array(list(ranges.values()), dtype=float).T


class ForehandEnv(gym.Env):
    """A contextual bandit with a full physical episode between decision and reward."""

    metadata = {"render_modes": []}

    def __init__(self, *, arrival_ranges=None, reward=EventReward(), max_seconds=6., weights=None,
                 curriculum=None):
        super().__init__()
        self.action_space = gym.spaces.Box(-1., 1., shape=(6,), dtype=np.float64)
        self.observation_space = gym.spaces.Box(
            low=np.array([0., -50., -50., -1e-9, -100., -100., -100.]),
            high=np.array([6., 50., 50., 50., 100., 100., 100.]), dtype=np.float64)
        if curriculum is not None and arrival_ranges is not None:
            raise ValueError("Configure feed ranges on the curriculum or the standalone environment")
        self.curriculum = curriculum
        self._lo, self._hi = _distribution(arrival_ranges)
        if not 2.5 <= max_seconds <= 6 or abs(max_seconds*50-round(max_seconds*50)) > 1e-9:
            raise ValueError("Time limit must be a 20 ms boundary in [2.5, 6] seconds")
        self.max_seconds = max_seconds
        if isinstance(reward, str):
            if reward not in ("sparse", "shaped"):
                raise ValueError("Expected sparse or shaped reward")
            reward = ShapedReward() if reward == "shaped" else SparseReward()
        self.reward = reward
        self._weights = weights
        self._episode = None
        self._closed = False

    def _sample_feed(self):
        if self.curriculum is not None:
            return self.curriculum.sample(self.np_random)
        state = self.np_random.uniform(self._lo, self._hi)
        state[-1] = round(state[-1], 3)
        return launch(state)

    def _discard(self):
        if self._episode is not None:
            self._episode.close()
            self._episode = None

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("Environment is closed")
        super().reset(seed=seed)
        self._discard()
        options = options or {}
        if options.keys() - {"feed"}:
            raise ValueError("Only a launch Feed may be supplied at reset")
        if self.curriculum is not None and "feed" in options:
            raise ValueError("Use a separate fixed evaluation environment for replay feeds")
        feed = options["feed"] if "feed" in options else self._sample_feed()
        if not isinstance(feed, Feed):
            raise TypeError("Expected a Feed")
        initial = Shuttle(feed)
        if (not 2.23 <= feed.release <= 2.47 or abs(feed.release*1000-round(feed.release*1000)) > 1e-9
                or not self.observation_space.contains(np.r_[feed.release, initial.p, initial.v])):
            raise ValueError("Expected an in-range launch on a 1 ms tick between 2.23 and 2.47 s")
        if self._weights is None:
            self._weights = FrozenPolicy()
        self._episode = contact_episode(feed, self._weights, self.max_seconds)
        observation = next(self._episode)
        if isinstance(observation, dict):
            self._discard()
            raise RuntimeError("Robot fell during the common preparation")
        self._branch = branch_time(feed.release)
        return observation, {}

    def step(self, action):
        return self._execute(decode_action(action))

    def withdraw(self):
        """Baseline-only planner abstention, outside the continuous swing space."""
        return self._execute(None)

    def _execute(self, swing):
        if self._episode is None:
            raise gym.error.ResetNeeded("Call reset before each decision")
        try:
            result = self._episode.send(Motion(self._branch, swing))
        finally:
            self._discard()
        info = measurements(result)
        info.update(seconds=result["seconds"], abstained=swing is None, branch_s=self._branch,
                    action=None if swing is None else dict(**vars(swing.base), lateral_m=swing.lateral_m,
                                                           vertical_m=swing.vertical_m))
        terminated = bool(info["fall"] or info["seconds"] >= 6.)
        info.update(truncated=not terminated, stroke_slip_m_s=result["stroke_slip_m_s"],
                    contact_x_m=result["hit"]["point"][0] if result["hit"] else None,
                    net_s=result["net"]["time"] if result["net"] else None,
                    landing_region=result["landing"]["region"] if result["landing"] else None)
        if hasattr(self.reward, "components"):
            components = self.reward.components(info)
        else:
            components = {"custom": float(self.reward(info))}
        info["reward_components"] = components
        return result["last_shuttle"], float(sum(components.values())), terminated, not terminated, info

    def close(self):
        self._discard()
        self._weights = None
        self._closed = True
