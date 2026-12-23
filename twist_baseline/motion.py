"""Single supplied TWIST motion, preserving MotionLib's sampling convention.

Adapted from third_party/twist/pose/pose/utils/motion_lib_pkl.py (TWIST MIT)
and the NVIDIA BSD-3-Clause quaternion helpers preserved beside it.
"""
import hashlib
import pickle

import numpy as np

from .controller import BODY, ROOT, euler

MOTION_SHA256 = "b086971f0a0192a6b347a8a371f93f6377fd03eb7f26bf72453b6032b12d0693"


def multiply(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate((aw*bv+bw*av+np.cross(av, bv), aw*bw-np.sum(av*bv, axis=-1, keepdims=True)), axis=-1)


def inverse_rotate(q, v):
    w, xyz = q[3], q[:3]
    return v*(2*w*w-1)-np.cross(xyz, v)*2*w+xyz*2*np.dot(xyz, v)


def smooth(x):
    return np.stack([np.convolve(c, np.ones(19, dtype=np.float32)/19, mode="same") for c in x.T], axis=1)


def slerp(a, b, t):
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot >= 1:
        return a.copy()
    sine = np.sqrt(1-dot*dot)
    if sine < 0.001:
        return 0.5*a+0.5*b  # upstream's small-angle fallback, intentionally retained
    angle = np.arccos(dot)
    return (np.sin((1-t)*angle)*a+np.sin(t*angle)*b)/sine


class Motion:
    def __init__(self, path=ROOT / "assets/motions/mocap_0.pkl"):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != MOTION_SHA256:
            raise ValueError("Supplied motion checksum mismatch; refusing to unpickle")
        data = pickle.loads(raw)
        self.fps = float(data["fps"])
        self.pos = np.asarray(data["root_pos"], dtype=np.float32)
        self.rot = np.asarray(data["root_rot"], dtype=np.float32)  # xyzw
        self.joints = np.asarray(data["dof_pos"], dtype=np.float32)
        self.duration = (len(self.pos)-1)/self.fps
        delta = np.diff(self.pos, axis=0)*self.fps
        self.vel = smooth(np.concatenate((delta, delta[-1:])))
        conjugate = self.rot[:-1].copy()
        conjugate[:, :3] *= -1
        dq = multiply(self.rot[1:], conjugate)
        w = np.clip(dq[:, 3], -1, 1)
        sine = np.sqrt(1-w*w)
        angle = 2*np.arccos(w)
        angle = np.arctan2(np.sin(angle), np.cos(angle))
        factor = np.divide(angle, sine, out=np.zeros_like(angle), where=np.abs(sine)>1e-5)
        omega = dq[:, :3]*factor[:, None]*self.fps
        self.omega = smooth(np.concatenate((omega, omega[-1:])))

    def frame(self, t):
        # Upstream loops at duration and advances x/y by the endpoint displacement.
        loops = np.floor(t/self.duration)
        phase = (t-loops*self.duration)/self.duration*(len(self.pos)-1)
        i = int(np.floor(phase))
        j = min(i+1, len(self.pos)-1)
        blend = phase-i
        pos = (1-blend)*self.pos[i]+blend*self.pos[j]
        pos[:2] += loops*(self.pos[-1, :2]-self.pos[0, :2])
        rot = slerp(self.rot[i], self.rot[j], blend)
        joints = np.zeros(25)
        joints[BODY] = (1-blend)*self.joints[i]+blend*self.joints[j]
        reference = np.concatenate(([pos[2]], euler(rot[[3, 0, 1, 2]]),
                                    inverse_rotate(rot, self.vel[i]),
                                    inverse_rotate(rot, self.omega[i])[2:], joints))
        qpos = np.concatenate((pos, rot[[3, 0, 1, 2]], joints))
        return reference, qpos
