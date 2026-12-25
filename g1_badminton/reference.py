"""Stationary two-foot forehand and world placement of complete reference poses."""
from dataclasses import dataclass
from numbers import Real

import mujoco
import numpy as np

from twist_baseline.controller import STAND

TIMES = np.array([0, .8, 1.5, 2.3, 2.85, 3.25, 4.3, 6])
# Offsets from standing, waist yaw, left shoulder pitch, right shoulder pitch,
# right shoulder roll/yaw, elbow and wrist roll. Root and support chain stay fixed.
INDICES = [12, 15, 20, 21, 22, 23, 24]
KEYS = np.array([
    [0,0,0,0,0,0,0], [0,0,0,0,0,0,0],
    [0,-.12,-.15,-.16,-.1,.12,.1],
    [-.32,-.24,.14,-.35,-.55,.20,-.20],
    [.25,.13,-.55,-.16,.38,-.23,.25],
    [.32,.17,-.66,-.12,.49,-.14,.30],
    [0,0,0,0,0,0,0], [0,0,0,0,0,0,0],
])


BOUNDS = dict(timing_offset_ms=(-120, 120), duration_multiplier=(.85, 1.15),
              amplitude=(.85, 1.15), wrist_roll_deg=(-10, 10))
# Ramp the wrist bias in during preparation and out during recovery.
WRIST_WEIGHT = np.array([0, 0, 0, 1, 1, 1, 0, 0])


def standing():
    return STAND.copy(), np.r_[0,0,STAND[0],1,0,0,0,STAND[8:]]


@dataclass(frozen=True)
class Forehand:
    """Sample a stationary forehand at episode time t (seconds). Positive offset delays it."""
    timing_offset_ms: float = 0.
    duration_multiplier: float = 1.
    amplitude: float = 1.
    wrist_roll_deg: float = 0.

    def __post_init__(self):
        for name, (low, high) in BOUNDS.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
                raise ValueError(f"{name} must be in [{low}, {high}]")
            object.__setattr__(self, name, float(value))

    @property
    def times(self):
        # Dilate about nominal impact. Adding a delta preserves the original knots exactly.
        return TIMES + (TIMES - 2.60)*(self.duration_multiplier - 1) + self.timing_offset_ms/1000

    def __call__(self, t):
        if not np.isfinite(t):
            raise ValueError("Sample time must be finite")
        times = self.times
        i = np.searchsorted(times[1:-1], t)
        u = np.clip((t-times[i])/(times[i+1]-times[i]), 0, 1)
        blend = u**3*(10-15*u+6*u*u)
        ref, qpos = standing()
        ref[8+np.array(INDICES)] += self.amplitude*((1-blend)*KEYS[i]+blend*KEYS[i+1])
        weight = (1-blend)*WRIST_WEIGHT[i] + blend*WRIST_WEIGHT[i+1]
        ref[32] += weight*np.deg2rad(self.wrist_roll_deg)
        qpos[7:] = ref[8:]
        return ref, qpos


def forehand(t, amplitude=1.0, *, timing_offset_ms=0., duration_multiplier=1., wrist_roll_deg=0.):
    return Forehand(timing_offset_ms, duration_multiplier, amplitude, wrist_roll_deg)(t)


def place(frame, origin, heading, anchor):
    ref, qpos = (a.copy() for a in frame)
    c, s = np.cos(heading), np.sin(heading)
    qpos[:2] = np.asarray(origin) + np.array([[c,-s],[s,c]]) @ (qpos[:2]-anchor)
    if heading:
        quat = qpos[3:7].copy()
        mujoco.mju_mulQuat(qpos[3:7], np.array([np.cos(heading/2),0,0,np.sin(heading/2)]), quat)
        ref[3] = np.arctan2(np.sin(ref[3]+heading), np.cos(ref[3]+heading))
    return ref, qpos
