"""Batched G1 TWIST tracking on the current Torch stream."""
import torch

from twist_baseline.controller import BODY, DEFAULT, KD, KP, LIMITS, STAND, WRISTS


class TensorTracker:
    """One shared policy. Omit nworld for the original unbatched tensor API."""

    def __init__(self, weights, nworld=None):
        self.weights = weights
        device = weights.device
        self.body = torch.as_tensor(BODY, device=device)
        self.wrists = torch.as_tensor(WRISTS, device=device)
        self.default, self.kp, self.kd, self.limits = [
            torch.as_tensor(a, device=device, dtype=torch.float64)
            for a in (DEFAULT, KP, KD, LIMITS)
        ]
        batch = () if nworld is None else (nworld,)
        self.stand = torch.tensor(STAND, device=device, dtype=torch.float32)
        self.reference = self.stand.expand(*batch, 33).clone()
        self.history = self.reference.new_zeros((*batch, 10, 105))
        self.last_action = self.reference.new_zeros((*batch, 23))
        self.target = self.default.new_zeros((*batch, 25))

    def reset(self, mask=None):
        if mask is None:
            self.reference.copy_(self.stand)
            self.history.zero_()
            self.last_action.zero_()
            self.target.zero_()
        else:
            torch.where(mask[..., None], self.stand, self.reference, out=self.reference)
            self.history.masked_fill_(mask[..., None, None], 0)
            self.last_action.masked_fill_(mask[..., None], 0)
            self.target.masked_fill_(mask[..., None], 0)

    def observation(self, qpos, qvel, orientation, gyro):
        w, x, y, z = orientation.unbind(-1)
        roll = torch.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
        pitch = torch.asin((2*(w*y-z*x)).clamp(-1, 1))
        dq = qvel[..., 6:].index_select(-1, self.body)
        dq[..., 4:6] = 0
        dq[..., 10:12] = 0
        ref = self.reference
        joints = qpos[..., 7:].index_select(-1, self.body)
        current = torch.cat((ref[..., :27], ref[..., 28:32], gyro*.25,
                             torch.stack((roll, pitch), -1), (joints-self.default).float(),
                             dq*.05, self.last_action), -1)
        return torch.cat((current, self.history.flatten(-2)), -1)

    @torch.inference_mode()
    def targets(self, obs, profile=None):
        action = self.weights.module(obs.reshape(-1, 1155))
        if profile is not None:
            profile.mark("twist_inference")
        if action.shape != (self.last_action.numel() // 23, 23):
            raise RuntimeError("Expected 23 TWIST outputs per world")
        self.last_action.copy_(action.view_as(self.last_action))
        self.history.copy_(self.history.roll(-1, -2))
        self.history[..., -1, :].copy_(obs[..., :105])
        self.target[..., self.body] = self.default + .5*self.last_action.clamp(-10, 10)
        self.target[..., self.wrists] = self.reference[..., self.wrists+8].double()
        return self.target

    def pd_control(self, target, qpos, qvel):
        raw = self.kp*(target-qpos[..., 7:]) - self.kd*qvel[..., 6:]
        return raw.clamp(-self.limits, self.limits).float(), (raw.abs() > self.limits).sum(-1)


class WarpController:
    def __init__(self, sim, weights, *, shuttle=None):
        if weights.device != sim.device:
            raise ValueError("Expected matching CUDA weights")
        if shuttle is not None and (shuttle.device != sim.device or shuttle.nworld != sim.nworld):
            raise ValueError("Expected matching shuttle device and world count")
        self.shuttle = shuttle
        self._sweep = shuttle is not None and sim.has_racket
        self.sim = sim
        self.tracker = TensorTracker(weights, sim.nworld)
        self._graph = None
        self.qpos, self.qvel = sim.qpos, sim.qvel
        self.orientation, self.gyro = [
            sim.sensors.narrow(-1, int(sim.cpu_model.sensor(name).adr[0]), size)
            for name, size in (("orientation", 4), ("angular-velocity", 3))
        ]

    @torch.no_grad()
    def reset(self, mask=None):
        """Restore selected physics, tracker and optional shuttle rows."""
        self.sim.reset(mask=mask)
        self.tracker.reset(mask)
        if self.shuttle is not None:
            self.shuttle.reset(mask=mask)

    @torch.no_grad()
    def capture_physics(self):
        """Call after an eager warmup frame. Capture records work without advancing time."""
        if self._graph is not None:
            raise RuntimeError("Physics graph already captured")
        try:
            graph = torch.cuda.CUDAGraph()
            with self.sim.capture(graph) as advance:
                outputs = self._substeps(self.tracker.target, advance)
        except Exception as exc:
            raise RuntimeError(f"TWIST CUDA graph capture failed: {exc}") from exc
        self._outputs = outputs
        self._graph = graph

    @torch.no_grad()
    def step(self, profile=None):
        obs = self.tracker.observation(self.qpos, self.qvel, self.orientation, self.gyro)
        if profile is not None:
            profile.mark("observation")
        target = self.tracker.targets(obs, profile)
        if profile is not None:
            profile.mark("target_mapping")
        finite = (torch.isfinite(obs).all(-1) & torch.isfinite(self.tracker.last_action).all(-1)
                  & torch.isfinite(target).all(-1))
        if self._graph is None:
            return self._substeps(target, self.sim.step, profile, finite)

        if profile is not None:
            profile.mark("diagnostics")
        self._graph.replay()
        if profile is not None:
            profile.mark("physics_graph")
        # Return frame-owned diagnostics. Replay overwrites the graph's buffers.
        saturated, ticks_finite, flags = self._outputs
        return saturated.clone(), finite & ticks_finite, flags.clone()

    def _substeps(self, target, advance, profile=None, finite=None):
        if finite is None:
            finite = self.qpos.new_ones((self.sim.nworld,), dtype=torch.bool)
        flags = self.sim.overflow.clone()
        saturated = self.qpos.new_zeros((self.sim.nworld,), dtype=torch.long)
        before = self.sim.racket_state() if self._sweep else None
        for _ in range(20):
            if profile is not None:
                profile.mark("diagnostics")
            torque, count = self.tracker.pd_control(target, self.qpos, self.qvel)
            saturated += count
            if profile is not None:
                profile.mark("pd_control")
            advance(torque, refresh_racket=self._sweep)
            if self._sweep:
                after = self.sim.racket_state()
                self.shuttle.step(before, after)
                before = after
            elif self.shuttle is not None:
                self.shuttle.step()
            if profile is not None:
                profile.mark("physics")
            flags |= self.sim.overflow
            finite &= (torch.isfinite(self.qpos).all(-1) & torch.isfinite(self.qvel).all(-1)
                       & torch.isfinite(torque).all(-1))
        # The benchmark closes the final diagnostics interval after saving the pose.
        return saturated, finite, flags
