"""TWIST sim2sim adapter, derived from Yanjie Ze's MIT-licensed deployment.

See third_party/twist/LICENSE and docs/controller_baseline.md for provenance.
No training, Redis, Isaac Gym, or badminton environment is imported here.
"""
from collections import deque
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BODY = np.array(list(range(19)) + list(range(20, 24)))
WRISTS = np.array([19, 24])
DEFAULT = np.array([-0.2, 0, 0, 0.4, -0.2, 0] * 2 +
                   [0, 0, 0, 0, 0.4, 0, 1.2, 0, -0.4, 0, 1.2])
STAND_JOINTS = np.array([-0.2, 0, 0, 0.4, -0.2, 0] * 2 +
                        [0, 0, 0, 0, 0.2, 0, 1.2, 0, 0, -0.2, 0, 1.2, 0])
STAND = np.concatenate(([0.793, 0, 0, 0, 0, 0, 0, 0], STAND_JOINTS))
KP = np.array([100, 100, 100, 150, 40, 40] * 2 + [150] * 3 +
              [40, 40, 40, 40, 20] * 2)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [4] * 3 + [5, 5, 5, 5, 1] * 2)
LIMITS = np.array([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25] * 10)
JOINTS = [f"{side}_{part}_joint" for side in ("left", "right")
          for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
JOINTS += [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
JOINTS += [f"{side}_{part}_joint" for side in ("left", "right")
           for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]


def euler(q):
    """MuJoCo wxyz quaternion -> roll, pitch, yaw, radians."""
    w, x, y, z = q
    return np.array([np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                     np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))])


class Controller:
    def __init__(self, checkpoint=ROOT / "assets/twist_general_motion_tracker.pt"):
        expected = "0ec24c54c1e1502f5c7bd27efb39ecc0630c06b5c01dc640a6d493d672fc515c"
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != expected:
            raise ValueError("Checkpoint differs from the pinned pretrained TWIST artifact")
        torch.set_num_threads(1)
        self.policy = torch.jit.load(str(checkpoint), map_location="cpu").eval()
        for parameter in self.policy.parameters():
            parameter.requires_grad_(False)
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1/g1_sim2sim_with_wrist_roll.xml"))
        self.model.opt.timestep = 0.001
        self.data = mujoco.MjData(self.model)
        actual = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        if actual != JOINTS or (self.model.nq, self.model.nv, self.model.nu) != (32, 31, 25):
            raise ValueError("G1 XML joint layout differs from the audited controller contract")
        for i, name in enumerate(JOINTS):
            if self.model.actuator(i).name != name or self.model.actuator_trnid[i, 0] != i+1:
                raise ValueError("Actuator/joint mapping changed")
        self.reset()

    def reset(self, qpos=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = (np.concatenate(([0, 0, 0.793, 1, 0, 0, 0], STAND_JOINTS))
                             if qpos is None else qpos)
        mujoco.mj_forward(self.model, self.data)
        self.history = deque([np.zeros(105) for _ in range(10)], maxlen=10)
        self.last_action = np.zeros(23, dtype=np.float32)

    def observation(self, reference):
        reference = np.asarray(reference, dtype=np.float32)
        if reference.shape != (33,) or not np.isfinite(reference).all():
            raise ValueError("Reference must contain 33 finite values")
        q = self.data.qpos.astype(np.float32)[7:][BODY]
        dq = self.data.qvel.astype(np.float32)[6:][BODY]
        dq[[4, 5, 10, 11]] = 0
        rpy = euler(self.data.sensor("orientation").data.astype(np.float32))
        current = np.concatenate((np.delete(reference, [27, 32]),
                                  self.data.sensor("angular-velocity").data.astype(np.float32) * 0.25,
                                  rpy[:2], q-DEFAULT, dq*0.05, self.last_action))
        obs = np.concatenate((current, np.asarray(self.history).ravel())).astype(np.float32)
        self.history.append(current)
        return obs

    def step(self, reference):
        obs = self.observation(reference)
        with torch.inference_mode():
            action = self.policy(torch.from_numpy(obs).unsqueeze(0)).numpy().reshape(-1)
        if action.shape != (23,) or not np.isfinite(action).all():
            raise RuntimeError("Checkpoint returned an invalid action")
        self.last_action = action.copy()  # upstream history stores UNCLIPPED output
        target = np.empty(25)
        target[BODY] = DEFAULT + 0.5 * np.clip(action, -10, 10)
        target[WRISTS] = np.asarray(reference)[[27, 32]]
        saturated = 0
        for _ in range(20):
            # Match upstream's float32 state extraction; PD and clipping at 1 kHz.
            q = self.data.qpos.astype(np.float32)[7:]
            dq = self.data.qvel.astype(np.float32)[6:]
            torque = KP*(target-q) - KD*dq
            saturated += int(np.count_nonzero(np.abs(torque) > LIMITS))
            self.data.ctrl[:] = np.clip(torque, -LIMITS, LIMITS)
            mujoco.mj_step(self.model, self.data)
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("Nonfinite simulation state")
        return saturated
