"""Release-only Phase 4 adapters. Planner abstention uses env.withdraw()."""
import numpy as np

from .cloning import HIGH, LOW, action_vector, predict
from .planner import plan
from .shuttle import Feed


def fixed_action(observation):
    return np.zeros(6)


def random_action(observation, rng):
    """The historical random baseline varies only the first four dimensions."""
    return np.r_[rng.uniform(-1., 1., size=4), 0., 0.]


def bc_action(observation, policy):
    model, mean, scale = policy
    x = np.asarray(observation, dtype=np.float32).reshape(1, 7)
    return np.r_[predict(model, "cpu", x, mean, scale)[0].astype(float), 0., 0.]


def planner_action(observation, bank):
    feed = Feed(float(observation[0]), tuple(observation[1:4]), tuple(observation[4:]))
    action = plan(feed, bank[0], bank[1]).motion.swing
    if action is None:
        return None
    values = 2*(action_vector(action)-LOW)/(HIGH-LOW)-1
    return np.r_[np.clip(values, -1., 1.), 0., 0.]
