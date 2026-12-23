"""Parity against pinned upstream code, without installing its service stack."""
import ast
from collections import deque
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from twist_baseline.controller import BODY, Controller, DEFAULT, KD, KP, LIMITS, ROOT, STAND, euler
from twist_baseline.motion import Motion

UPSTREAM = ROOT / "third_party/twist"


def definitions(path, namespace, names=None):
    """Execute exact upstream definitions; omit imports to isolate dependencies."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and (names is None or n.name in names)]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    exec(compile(tree, str(path), "exec"), namespace)


class ContractTests(unittest.TestCase):
    def test_upstream_dynamic_control_parity(self):
        local = Controller()
        namespace = dict(np=np, mujoco=mujoco, torch=torch, json=json, quatToEuler=euler,
                         time=SimpleNamespace(time=lambda: 0, sleep=lambda _: None),
                         tqdm=lambda sequence, **_: sequence)
        definitions(UPSTREAM / "deploy_real/server_low_level_g1_sim.py", namespace)
        namespace["draw_root_velocity"] = lambda *args: 0
        upstream = namespace["RealTimePolicyController"].__new__(namespace["RealTimePolicyController"])
        upstream.model, upstream.data = local.model, mujoco.MjData(local.model)
        upstream.policy = local.policy
        upstream.device = "cpu"
        upstream.mujoco_default_dof_pos = local.data.qpos.copy()
        upstream.sim_dt, upstream.sim_decimation, upstream.sim_duration = 0.001, 20, 0.5
        upstream.default_dof_pos = DEFAULT.copy()
        upstream.stiffness, upstream.damping, upstream.torque_limits = KP, KD, LIMITS
        upstream.action_scale, upstream.ankle_idx = 0.5, [4, 5, 10, 11]
        upstream.last_action = np.zeros(23, dtype=np.float32)
        upstream.proprio_history_buf = deque([np.zeros(105) for _ in range(10)], maxlen=10)
        upstream.record_video = False
        upstream.redis_client = SimpleNamespace(set=lambda *args: None,
                                               get=lambda *args: json.dumps(STAND.tolist()))
        upstream.viewer = SimpleNamespace(user_scn=SimpleNamespace(ngeom=0),
                                          cam=SimpleNamespace(), sync=lambda: None, close=lambda: None)
        upstream.run()
        for _ in range(25):
            local.step(STAND)
        self.assertAlmostEqual(upstream.data.time, 0.5)
        np.testing.assert_allclose(local.data.qpos, upstream.data.qpos, atol=1e-10, rtol=0)
        np.testing.assert_allclose(local.last_action, upstream.last_action, atol=1e-7, rtol=0)
        np.testing.assert_allclose(local.history, upstream.proprio_history_buf, atol=1e-7, rtol=0)

    def test_history_and_wrist_exclusion(self):
        controller = Controller()
        reference = STAND.copy()
        reference[[27, 32]] = [0.9, -0.8]
        first = controller.observation(reference)
        self.assertEqual(first.shape, (1155,))
        np.testing.assert_array_equal(first[:31], np.delete(reference, [27, 32]).astype(np.float32))
        np.testing.assert_array_equal(first[105:], np.zeros(1050))
        second = controller.observation(STAND)
        np.testing.assert_array_equal(second[-105:], first[:105])
        np.testing.assert_array_equal(second[105:-105], np.zeros(945))
        with self.assertRaises(ValueError):
            controller.observation(np.zeros(31))

    def test_motion_against_upstream_motionlib(self):
        import os
        import pickle
        # Torch-native quaternion product independent of the NumPy adapter.
        def quat_mul(a, b):
            x, y, z, w = a.unbind(-1)
            X, Y, Z, W = b.unbind(-1)
            return torch.stack((w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
                                w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z), -1)

        helpers = dict(torch=torch, Tensor=torch.Tensor, Tuple=tuple,
                       quat_mul=quat_mul,
                       quat_conjugate=lambda q: torch.cat((-q[..., :3], q[..., 3:]), -1),
                       normalize_angle=lambda a: torch.atan2(torch.sin(a), torch.cos(a)))
        definitions(UPSTREAM / "pose/pose/utils/torch_utils.py", helpers,
                    ["quat_to_angle_axis", "angle_axis_to_exp_map", "quat_to_exp_map", "quat_diff", "slerp"])
        namespace = dict(helpers, os=os, pickle=pickle, logger=logging.getLogger(__name__),
                         tqdm=lambda sequence, **_: sequence)
        definitions(UPSTREAM / "pose/pose/utils/motion_lib_pkl.py", namespace)
        upstream = namespace["MotionLib"](str(ROOT / "assets/motions/mocap_0.pkl"), "cpu")
        rot = dict(torch=torch, np=np)
        definitions(UPSTREAM / "deploy_real/data_utils/rot_utils.py", rot)
        source = ast.parse((UPSTREAM / "deploy_real/server_high_level_motion_lib.py").read_text())
        function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "build_mimic_obs")
        # Only adaptation: the high-level function hardcodes CUDA. Test on CPU.
        for node in ast.walk(function):
            if isinstance(node, ast.Constant) and node.value == "cuda":
                node.value = "cpu"
        high = dict(rot, MotionLib=namespace["MotionLib"])
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<upstream CPU reference>", "exec"), high)
        local = Motion()
        max_error = 0.0
        for step in [0, 1, 2, 49, 100, 345, 500, 1000, 1127]:
            ref = high["build_mimic_obs"](upstream, step, 0.02, torch.tensor([1]))[0]
            got = local.frame((step+1)*0.02)[0]
            max_error = max(max_error, float(np.max(np.abs(ref-got))))
        self.assertLess(max_error, 2e-4, f"Motion reference maximum error: {max_error}")


if __name__ == "__main__":
    unittest.main()
