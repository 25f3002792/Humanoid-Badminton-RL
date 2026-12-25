"""Local face-center adjustments through bounded whole-body references."""
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real

import mujoco
import numpy as np

from .reference import BOUNDS, TIMES, Forehand
from .scene import Grip, make_model

# Waist roll, right shoulder pitch/roll/yaw and elbow. No independent torso action.
JOINTS = np.array([13, 20, 21, 22, 23])
LIMITS = np.array([.05, .06])


@lru_cache(maxsize=2)
def mapping(coordinated=True):
    """Damped IK about the nominal reference crossing, with a face-normal penalty."""
    model = make_model(Grip.rolled(96))
    data = mujoco.MjData(model)
    data.qpos[:] = Forehand()(2.577)[1]
    mujoco.mj_forward(model, data)
    jp, jr = np.empty((2, 3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, model.site("face").id)
    n = data.site("face").xmat.reshape(3, 3)[:, 2]
    J = np.vstack([jp, .30*np.cross(jr.T, n).T])[:, 6+JOINTS]
    if not coordinated:
        J[:, 0] = 0.
    inverse = np.linalg.solve(J.T@J + .05**2*np.eye(len(JOINTS)), J.T)
    gains = inverse[:, 1:3]
    # The scaled L1 ball reaches each joint extremum on an axis. The affected
    # base angles are bounded by keyframes at the two amplitude endpoints.
    excursion = np.max(np.abs(gains)*LIMITS, axis=1)
    poses = np.array([Forehand(amplitude=a)(t)[0][8+JOINTS]
                      for a in BOUNDS["amplitude"] for t in TIMES])
    low, high = model.jnt_range[1+JOINTS].T
    if np.any(poses-excursion <= low) or np.any(poses+excursion >= high):
        raise ValueError("Correction envelope exceeds G1 joint limits")
    gains.setflags(write=False)
    return gains


@dataclass(frozen=True)
class SpatialForehand:
    """Local targets in metres. Use inside Motion for release-time application."""
    base: Forehand = Forehand()
    lateral_m: float = 0.
    vertical_m: float = 0.

    def __post_init__(self):
        for value, bound in zip((self.lateral_m, self.vertical_m), LIMITS):
            if isinstance(value, bool) or not isinstance(value, Real) or not abs(value) <= bound:
                raise ValueError(f"Expected finite offset within ±{bound} m")

        if abs(self.lateral_m)/LIMITS[0] + abs(self.vertical_m)/LIMITS[1] > 1+1e-12:
            raise ValueError("Combined spatial budget exceeded")

    def __call__(self, t):
        ref, pose = self.base(t)
        if not self.lateral_m and not self.vertical_m:
            return ref, pose
        return corrected(self.base, t, ref, pose, mapping() @ [self.lateral_m, self.vertical_m])


def corrected(base, t, ref, pose, delta):
    """Blend a fixed joint correction in the base swing's time coordinates."""
    _, _, start, top, end, fade, *_ = base.times
    if start < t < fade:
        u = min(1., (t-start)/(top-start), (fade-t)/(fade-end))
        w = u**3*(10-15*u+6*u*u)
        ref[8+JOINTS] += w*delta
        pose[7:] = ref[8:]
    return ref, pose
