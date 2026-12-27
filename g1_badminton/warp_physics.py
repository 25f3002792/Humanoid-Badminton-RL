"""Optional CUDA G1 physics. No policy or shuttle dynamics."""
from contextlib import contextmanager

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from twist_baseline.controller import JOINTS, ROOT, STAND_JOINTS

CAPACITIES = dict(njmax=512, nconmax=128, nccdmax=128)


def newton_model(*, court=False):
    if court:
        from .scene import Grip, make_model
        model = make_model(Grip.rolled(96))
    else:
        model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1/g1_sim2sim_with_wrist_roll.xml"))
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    if (model.nq, model.nv, model.nu) != (32, 31, 25) or model.opt.timestep != .001:
        raise ValueError("Unexpected G1 layout or timestep")
    for i, name in enumerate(JOINTS):
        if (model.joint(i+1).name != name or model.actuator(i).name != name
                or model.actuator_trnid[i, 0] != i+1):
            raise ValueError("Unexpected G1 joint or actuator order")
    return model


class WarpPhysics:
    """Live float32 Torch views, one row per world. Use the current Torch stream."""

    def __init__(self, nworld=1, *, court=False):
        if not isinstance(nworld, int) or nworld < 1:
            raise ValueError("Expected a positive world count")
        self.nworld = nworld
        self.cpu_model = newton_model(court=court)
        self.has_racket = court
        self.device = torch.device("cuda", torch.cuda.current_device())
        wp.init()
        with self._stream():
            self.model = mjw.put_model(self.cpu_model)
            self.data = mjw.make_data(self.cpu_model, nworld=nworld, **CAPACITIES)
            self.qpos = wp.to_torch(self.data.qpos)
            self.qvel = wp.to_torch(self.data.qvel)
            self.ctrl = wp.to_torch(self.data.ctrl)
            self.sensors = wp.to_torch(self.data.sensordata)
            self.overflow = wp.to_torch(self.data.overflow)
            if court:
                site = self.cpu_model.site("face").id
                body = self.cpu_model.site_bodyid[site]
                root = self.cpu_model.body_rootid[body]
                self._face_pos = wp.to_torch(self.data.site_xpos)[:, site]
                self._face_quat = wp.to_torch(self.data.site_xquat)[:, site]
                self._face_twist = wp.to_torch(self.data.cvel)[:, body]
                self._root_com = wp.to_torch(self.data.subtree_com)[:, root]
            self._stand = torch.tensor([0, 0, .793, 1, 0, 0, 0, *STAND_JOINTS],
                                       dtype=torch.float32, device=self.device)
        self.reset()

    def _stream(self):
        return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)))

    def _batch(self, values, target):
        values = torch.as_tensor(values, device=self.device, dtype=target.dtype)
        if values.shape not in (target.shape, target.shape[1:]):
            raise ValueError(f"Expected {target.shape} or {target.shape[1:]}")
        return values

    @torch.no_grad()
    def reset(self, qpos=None, qvel=None, *, mask=None):
        """Reset selected worlds from a shared vector or full batch of rows."""
        if mask is not None:
            if (mask.shape != (self.nworld,) or mask.dtype != torch.bool
                    or mask.device != self.device):
                raise ValueError("Expected a CUDA bool mask with one entry per world")
            mask = mask.contiguous()
        pos = self._stand if qpos is None else self._batch(qpos, self.qpos).clone()
        vel = None if qvel is None else self._batch(qvel, self.qvel).clone()
        with self._stream():
            if mask is None:
                mjw.reset_data(self.model, self.data)
                self.qpos.copy_(pos)
                if vel is not None:
                    self.qvel.copy_(vel)
            else:
                # forward runs on all worlds. Continuing rows must retain their
                # pre-integration IMU samples and solver state from the last step.
                keep = (self.sensors, self.overflow, wp.to_torch(self.data.qacc),
                        wp.to_torch(self.data.qacc_warmstart))
                saved = [view.clone() for view in keep]
                mjw.reset_data(self.model, self.data, wp.from_torch(mask))
                torch.where(mask[:, None], pos, self.qpos, out=self.qpos)
                if vel is not None:
                    torch.where(mask[:, None], vel, self.qvel, out=self.qvel)
            mjw.forward(self.model, self.data)
            if mask is not None:
                for view, old in zip(keep, saved):
                    torch.where(mask if view.ndim == 1 else mask[:, None], view, old, out=view)

    @torch.no_grad()
    def step(self, torques=None, *, refresh_racket=False):
        """Advance 1 ms using supplied torques or the current ctrl view."""
        with self._stream():
            self._step_on_stream(torques, refresh_racket=refresh_racket)

    def _step_on_stream(self, torques, *, refresh_racket=False):
        if torques is not None:
            self.ctrl.copy_(self._batch(torques, self.ctrl))
        mjw.step(self.model, self.data)
        if refresh_racket:
            # Capture owns the Warp stream for all 20 ticks. Rebinding it here
            # invalidates Warp's external capture before the next allocation.
            self._refresh_racket_on_stream()

    @contextmanager
    def capture(self, graph):
        """Bind Warp once, before Torch starts capture on a non-default stream."""
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(stream), self._stream():
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                with wp.ScopedCapture(external=True):
                    yield self._step_on_stream

    def integration_state(self):
        """Live per-world fields read before the next solve, including the swept face."""
        state = (self.qpos, self.qvel, self.ctrl, self.sensors, self.overflow,
                 wp.to_torch(self.data.time), wp.to_torch(self.data.qacc),
                 wp.to_torch(self.data.qacc_warmstart))
        if self.has_racket:
            state += (self._face_pos, self._face_quat, self._face_twist, self._root_com)
        return state

    def loaded_slip(self):
        """Max horizontal speed per foot at final-tick contacts above 1 N."""
        d, model = self.data, self.cpu_model
        if not hasattr(self, "_contact_ids"):
            self._contact_ids = torch.arange(d.naconmax, device=self.device, dtype=torch.int32)
            self._contact_forces = torch.empty((d.naconmax, 6), device=self.device)
            self._geom_bodies = torch.tensor(model.geom_bodyid, device=self.device)
        ids, forces = self._contact_ids, self._contact_forces
        with self._stream():
            mjw.contact_force(self.model, d, wp.from_torch(ids), False,
                              wp.from_torch(forces, dtype=wp.spatial_vector))
        # Fixed capacity keeps indexing asynchronous even when contact counts vary.
        loaded = (ids < wp.to_torch(d.nacon)) & (forces[:, 0] > 1)
        world = wp.to_torch(d.contact.worldid).long().clamp(0, self.nworld-1)
        a, b = wp.to_torch(d.contact.geom).long().unbind(-1)
        floor = model.geom("floor").id
        body = self._geom_bodies[torch.where(a == floor, b, a).clamp(0, model.ngeom-1)]
        pos = wp.to_torch(d.contact.pos)
        slip = self.qpos.new_zeros((self.nworld, 2))
        for i, side in enumerate(("left", "right")):
            foot = model.body(f"{side}_ankle_roll_link").id
            valid = loaded & ((a == floor) | (b == floor)) & (body == foot)
            velocity = self.point_velocity(foot, pos, world)
            speed = velocity[:, :2].norm(dim=-1).masked_fill_(~valid, 0)
            slip[:, i].scatter_reduce_(0, world, speed, "amax")
        return slip

    def point_velocity(self, body, pos, worlds):
        root = self.cpu_model.body_rootid[body]
        offset = pos - wp.to_torch(self.data.subtree_com)[worlds, root]
        twist = wp.to_torch(self.data.cvel)[worlds, body]
        return twist[:, 3:] + torch.linalg.cross(twist[:, :3], offset)

    def _refresh_racket_on_stream(self):
        """Refresh post-integration kinematics without advancing IMU or solver."""
        mjw.kinematics(self.model, self.data)
        mjw.com_pos(self.model, self.data)
        mjw.com_vel(self.model, self.data)

    def racket_state(self, *, refresh=False):
        """Snapshot the face after forward/reset or refresh after integration."""
        from .warp_shuttle import RacketState

        if refresh:
            with self._stream():
                self._refresh_racket_on_stream()
        # Copy the live views before the next mjw.step overwrites them.
        center = self._face_pos.double()
        quat = self._face_quat.double()
        w, x, y, z = torch.nn.functional.normalize(quat).unbind(-1)
        normal = torch.stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)), dim=1)
        twist = self._face_twist.double()
        offset = center - self._root_com
        omega = twist[:, :3]
        velocity = twist[:, 3:] + torch.linalg.cross(omega, offset)
        return RacketState(center, normal, velocity, omega)

    def racket(self):
        """Return post-integration face pose and center velocity for diagnostics."""
        site = self.cpu_model.site("face").id
        with self._stream():
            self._refresh_racket_on_stream()
        pos = wp.to_torch(self.data.site_xpos)[:, site]
        quat = wp.to_torch(self.data.site_xquat)[:, site]
        w, x, y, z = torch.nn.functional.normalize(quat).unbind(-1)
        rotation = torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                                2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                                2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=1)
        velocity = self.point_velocity(self.cpu_model.site_bodyid[site], pos, slice(None))
        return torch.cat((pos, rotation, velocity), dim=1)
