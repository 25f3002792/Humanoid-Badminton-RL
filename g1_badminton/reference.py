"""Stationary two-foot forehand and world placement of complete reference poses."""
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


def standing():
    return STAND.copy(), np.r_[0,0,STAND[0],1,0,0,0,STAND[8:]]


def forehand(t, amplitude=1.0):
    if not 0 < amplitude <= 1:
        raise ValueError("Validated swing amplitude range is (0,1]")
    i = np.searchsorted(TIMES[1:-1], t)
    u = np.clip((t-TIMES[i])/(TIMES[i+1]-TIMES[i]), 0, 1)
    blend = u**3*(10-15*u+6*u*u)
    ref, qpos = standing()
    ref[8+np.array(INDICES)] += amplitude*((1-blend)*KEYS[i]+blend*KEYS[i+1])
    qpos[7:] = ref[8:]
    return ref, qpos


def place(frame, origin, heading, anchor):
    ref, qpos = (a.copy() for a in frame)
    c, s = np.cos(heading), np.sin(heading)
    qpos[:2] = np.asarray(origin) + np.array([[c,-s],[s,c]]) @ (qpos[:2]-anchor)
    if heading:
        quat = qpos[3:7].copy()
        mujoco.mju_mulQuat(qpos[3:7], np.array([np.cos(heading/2),0,0,np.sin(heading/2)]), quat)
        ref[3] = np.arctan2(np.sin(ref[3]+heading), np.cos(ref[3]+heading))
    return ref, qpos
