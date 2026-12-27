"""TWIST sim2sim adapter, derived from Yanjie Ze's MIT-licensed deployment.

See third_party/twist/LICENSE and docs/controller_contract.md for provenance.
No training, Redis, Isaac Gym, or badminton environment is imported here.
"""
from collections import deque
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOLVERS = {"PGS": mujoco.mjtSolver.mjSOL_PGS, "Newton": mujoco.mjtSolver.mjSOL_NEWTON}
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


CHECKPOINT = ROOT / "assets/twist_general_motion_tracker.pt"
CHECKPOINT_SHA256 = "0ec24c54c1e1502f5c7bd27efb39ecc0630c06b5c01dc640a6d493d672fc515c"


class FrozenPolicy:
    """Share one verified evaluation module across independent tracker instances."""

    def __init__(self, checkpoint=CHECKPOINT, device="cpu"):
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Checkpoint differs from the pinned pretrained TWIST artifact")
        torch.set_num_threads(1)
        self.device = torch.device(device)
        self.module = torch.jit.load(str(checkpoint), map_location=self.device).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def infer(self, observation):
        """Evaluate one float32 observation and return 23 unclipped CPU actions."""
        tensor = torch.from_numpy(observation).unsqueeze(0).to(self.device)
        result = self.module(tensor).cpu().numpy()
        if result.shape != (1, 23) or not np.isfinite(result).all():
            raise RuntimeError("Checkpoint returned an invalid action")
        return result[0]


def _reference(values):
    reference = np.asarray(values, dtype=np.float32)
    if reference.shape != (33,) or not np.isfinite(reference).all():
        raise ValueError("Reference must contain 33 finite values")
    return reference


class Tracker:
    """Per-environment policy state. Reads a contract-compatible MjData without stepping it."""

    def __init__(self, weights):
        self.weights = weights
        self.reset()

    def reset(self):
        self.history = deque([np.zeros(105) for _ in range(10)], maxlen=10)
        self.last_action = np.zeros(23, dtype=np.float32)

    def observation(self, data, reference):
        """Preview the next observation without advancing history."""
        reference = _reference(reference)
        q = data.qpos[7:][BODY].astype(np.float32)
        dq = data.qvel[6:][BODY].astype(np.float32)
        dq[[4, 5, 10, 11]] = 0
        rpy = euler(data.sensor("orientation").data.astype(np.float32))
        current = np.concatenate((np.delete(reference, [27, 32]),
                                  data.sensor("angular-velocity").data.astype(np.float32) * 0.25,
                                  rpy[:2], q-DEFAULT, dq*0.05, self.last_action))
        obs = np.concatenate((current, np.asarray(self.history).ravel())).astype(np.float32)
        if not np.isfinite(obs).all():
            raise ValueError("Nonfinite controller observation")
        return obs

    def targets(self, data, reference):
        """Consume one 50 Hz frame, returning 25 actuator-order position targets."""
        reference = _reference(reference)
        obs = self.observation(data, reference)
        action = self.weights.infer(obs)
        target = np.empty(25)
        target[BODY] = DEFAULT + 0.5 * np.clip(action, -10, 10)
        target[WRISTS] = reference[[27, 32]]
        self.history.append(obs[:105].copy())
        self.last_action = action
        return target


def pd_control(target, data):
    """Return clipped torque and count of saturated actuators for one physics tick."""
    q = data.qpos[7:].astype(np.float32)
    dq = data.qvel[6:].astype(np.float32)
    torque = KP*(target-q) - KD*dq
    return np.clip(torque, -LIMITS, LIMITS), int(np.count_nonzero(np.abs(torque) > LIMITS))


class Controller:
    """Headless simulator used by the demo. Each instance owns its physics and history."""

    def __init__(self, checkpoint=CHECKPOINT, *, weights=None, model=None, solver=None):
        if solver is not None and solver not in SOLVERS:
            raise ValueError("Expected solver 'PGS' or 'Newton'")
        if weights is None:
            weights = FrozenPolicy(checkpoint)
        elif checkpoint != CHECKPOINT:
            raise ValueError("Supply a checkpoint or preloaded weights")
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1/g1_sim2sim_with_wrist_roll.xml"))
        self.model = model
        if solver is not None:
            self.model.opt.solver = SOLVERS[solver]
        self.model.opt.timestep = 0.001
        self.data = mujoco.MjData(self.model)
        actual = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        if actual != JOINTS or (self.model.nq, self.model.nv, self.model.nu) != (32, 31, 25):
            raise ValueError("G1 XML joint layout differs from the audited controller contract")
        for i, name in enumerate(JOINTS):
            if self.model.actuator(i).name != name or self.model.actuator_trnid[i, 0] != i+1:
                raise ValueError("Actuator/joint mapping changed")
        self.tracker = Tracker(weights)
        self.reset()


    @property
    def policy(self):
        return self.tracker.weights.module

    @property
    def history(self):
        return self.tracker.history

    @property
    def last_action(self):
        return self.tracker.last_action

    def reset(self, qpos=None):
        if qpos is not None:
            qpos = np.array(qpos, dtype=float, copy=True)
            if qpos.shape != (32,) or not np.isfinite(qpos).all() or not np.isclose(np.linalg.norm(qpos[3:7]), 1):
                raise ValueError("Expected 32 finite qpos values with a unit root quaternion")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = (np.concatenate(([0, 0, 0.793, 1, 0, 0, 0], STAND_JOINTS))
                             if qpos is None else qpos)
        mujoco.mj_forward(self.model, self.data)
        self.tracker.reset()

    def observation(self, reference):
        """Legacy consuming observation API. Tracker.observation is a pure preview."""
        obs = self.tracker.observation(self.data, reference)
        self.history.append(obs[:105].copy())
        return obs

    def step(self, reference):
        target = self.tracker.targets(self.data, reference)
        saturated = 0
        for _ in range(20):
            # Match upstream's float32 state extraction; PD and clipping at 1 kHz.
            self.data.ctrl[:], count = pd_control(target, self.data)
            saturated += count
            mujoco.mj_step(self.model, self.data)
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("Nonfinite simulation state")
        return saturated
