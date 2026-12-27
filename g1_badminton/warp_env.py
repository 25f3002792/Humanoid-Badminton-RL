"""One release-time decision per world on the current CUDA stream."""
import gymnasium as gym
import numpy as np
import torch

from twist_baseline.controller import FrozenPolicy, STAND
from .cloning import LOW, HIGH
from .demo import contact_feed
from .env import EventReward, ForehandEnv
from .planner import BRANCHES, LEAD, Motion
from .reachability import X_PLANE
from .reference import Forehand, INDICES, KEYS, TIMES, WRIST_WEIGHT, place
from .rewards import ShapedReward, SparseReward
from .shuttle import Feed, Shuttle
from .spatial import JOINTS, LIMITS, mapping
from .warp_controller import WarpController
from .warp_shuttle import BatchedShuttle, OPPONENT, OUT


def _smooth(u):
    u = u.clamp(0, 1)
    return u**3*(10-15*u+6*u*u)


def branch_times(release):
    # The launch contract uses integer milliseconds, including the boundary at 2.35.
    early = (release*1000).round() <= round((BRANCHES[0]-LEAD)*1000)
    return torch.where(early,
                       torch.full_like(release, BRANCHES[0]), BRANCHES[1])


class BatchedMotion:
    """Build all 50 Hz references once per decision, including the causal blend."""

    def __init__(self, device, frames=300):
        def tensor(values):
            return torch.tensor(values, device=device, dtype=torch.float64)

        self.low, self.high, self.limits = map(tensor, (LOW, HIGH, LIMITS))
        times = np.arange(1, frames+1)*.02
        self.t = tensor(times)
        self.knots = tensor(TIMES)
        self.keys = tensor(KEYS)
        self.wrist = tensor(WRIST_WEIGHT)
        self.gains = tensor(mapping())
        self.indices = torch.tensor(INDICES, device=device) + 8
        self.joints = torch.tensor(JOINTS, device=device) + 8
        self.stand = tensor(STAND)
        swing = Forehand()
        self.nominal = tensor(np.stack([swing(t)[0] for t in times]))
        self.withdrawals = None

    def withdrawal(self, branch):
        """Reuse the scalar planner's two scripted withdrawal trajectories."""
        if self.withdrawals is None:
            times = np.arange(1, len(self.t)+1)*.02
            motions = [Motion(b, None) for b in BRANCHES]
            values = np.stack([[motion(t)[0] for t in times] for motion in motions])
            self.withdrawals = torch.as_tensor(values, device=self.t.device, dtype=torch.float32)
        return self.withdrawals[(branch == BRANCHES[1]).long()]

    def decode(self, actions):
        if (actions.ndim != 2 or actions.shape[1] != 6 or actions.device != self.low.device
                or actions.dtype == torch.bool or actions.is_complex()
                or not ((actions >= -1) & (actions <= 1)).all()):
            raise ValueError("Expected six finite actions per world in [-1, 1]")
        a = actions.double()
        base = (self.low + (a[:, :4]+1)*.5*(self.high-self.low)).clamp(self.low, self.high)
        offsets = a[:, 4:]
        spatial = self.limits*offsets/offsets.abs().sum(1, keepdim=True).clamp_min(1)
        return torch.cat((base, spatial), 1)

    def references(self, params, branch):
        delay, duration, amplitude, wrist, lateral, vertical = params.split(1, dim=1)
        # Undo the affine knot transformation about nominal impact.
        t = (self.t - 2.60 - delay/1000)/duration + 2.60
        i = torch.searchsorted(self.knots[1:-1], t)
        w = _smooth((t-self.knots[i])/(self.knots[i+1]-self.knots[i]))
        offsets = torch.lerp(self.keys[i], self.keys[i+1], w[..., None])
        ref = self.stand.expand(*t.shape, -1).clone()
        ref[..., self.indices] += amplitude[..., None]*offsets
        ref[..., 32] += torch.lerp(self.wrist[i], self.wrist[i+1], w)*wrist.deg2rad()
        start, top, end, fade = TIMES[2:6]
        weight = _smooth(torch.minimum((t-start)/(top-start), (fade-t)/(fade-end)))
        delta = torch.cat((lateral, vertical), 1) @ self.gains.T
        ref[..., self.joints] += weight[..., None]*delta[:, None, :]
        blend = _smooth((self.t-branch[:, None])/.16)
        return torch.lerp(self.nominal, ref, blend[..., None]).float()


def reward_components(reward, info):
    """Vectorized reward terms for completed swing decisions."""
    if isinstance(reward, SparseReward):
        return {"legal_return": (info["legal_return"] & ~info["abstained"]).double()}
    if isinstance(reward, EventReward):
        return {name: weight*(info[name] if name == "fall" else info[name] & ~info["abstained"]).double()
                for name, weight in vars(reward).items()}
    if not isinstance(reward, ShapedReward):
        raise TypeError("Expected EventReward, SparseReward or ShapedReward")
    hit = ~info["abstained"] & info["contact"] & (info["contact_x_m"] < 0)
    crossed = hit & info["net_s"].isfinite() & (info["net_s"] > info["contact_s"])
    clear = crossed & info["net_clear"]
    fault = (crossed & ~clear) | (hit & (info["landing_region"] == OUT))
    complete = ~info["fall"] & ~info["truncated"]
    gap = info["min_miss_m"]
    miss = ~info["abstained"] & ~info["contact"] & complete & (gap >= 0) & (gap < reward.near_radius_m)
    return dict(contact=2*hit.double(), clearance=3*clear.double(),
                landing=10*(clear & info["legal_return"]).double(),
                near_miss=torch.where(miss, .5*(1-gap/reward.near_radius_m), 0.),
                recovery=(hit & info["recovered"] & complete).double(),
                fault=-fault.double(), fall=-20*info["fall"].double(),
                slip=-reward.slip_cap*(info["stroke_slip_m_s"]/.35).clamp(0, 1),
                saturation=-reward.saturation_cap*(info["saturation_fraction"]/.05).clamp(0, 1))


class WarpForehandEnv:
    """Synchronous decisions. A masked reset makes just those rows eligible to act."""

    # Every feed is still hidden at the end of this frame.
    prefix_frames = 111

    def __init__(self, nworld=256, *, arrival_ranges=None, reward=EventReward(), max_seconds=6.,
                 curriculum=None, weights=None, cuda_graph=True):
        from .warp_physics import WarpPhysics

        self.config = ForehandEnv(arrival_ranges=arrival_ranges, reward=reward,
                                  max_seconds=max_seconds, curriculum=curriculum)
        if not isinstance(self.config.reward, (EventReward, SparseReward, ShapedReward)):
            raise TypeError("Expected event, sparse or shaped reward")
        self.frames = round(max_seconds*50)
        self.sim = WarpPhysics(nworld, court=True)
        self.device, self.nworld = self.sim.device, nworld
        self.shuttle = BatchedShuttle([contact_feed("nominal")]*nworld, self.device)
        if weights is None:
            weights = FrozenPolicy(device=self.device)
        self.controller = WarpController(self.sim, weights, shuttle=self.shuttle)
        self.motion = BatchedMotion(self.device, self.frames)
        self.action_space = self.config.action_space
        self.observation_space = self.config.observation_space
        self.curriculum = curriculum
        self.reward = self.config.reward
        self.cuda_graph = cuda_graph
        self.ready = torch.zeros_like(self.shuttle.active)
        self._rng = [np.random.default_rng() for _ in range(nworld)]
        self._prefix = None
        self._closed = False

    def _robot_state(self):
        tracker = self.controller.tracker
        return self.sim.integration_state() + (tracker.history, tracker.last_action,
                                               tracker.reference, tracker.target)

    @staticmethod
    def _restore(fields, saved, mask):
        for dest, source in zip(fields, saved, strict=True):
            selected = mask.view(-1, *([1]*(dest.ndim-1)))
            torch.where(selected, source, dest, out=dest)

    def _prepare(self):
        frame = Forehand()(0)
        initial = place(frame, (-2., 0.), 0., frame[1][:2])[1]
        self.sim.reset(initial)
        tracker = self.controller.tracker
        tracker.reset()
        self.shuttle.reset()
        self.shuttle.active.zero_()
        nominal = self.motion.nominal.float()
        saturated = torch.zeros_like(self.shuttle.tick)
        flags = self.sim.overflow.clone()
        healthy = torch.ones_like(self.ready)
        for k in range(self.prefix_frames):
            tracker.reference.copy_(nominal[k])
            count, finite, overflow = self.controller.step()
            saturated += count
            flags |= overflow
            healthy &= finite & ~fallen(self.sim.qpos)
            if k == 0 and self.cuda_graph:
                self.controller.capture_physics()
        if not healthy.all():
            raise RuntimeError("Fall or nonfinite state during common preparation")
        self._prefix = tuple(field.clone() for field in self._robot_state())
        self._saturated, self._flags = saturated, flags

    def _feeds(self, indices, seed, options):
        if options.keys() - {"feed"}:
            raise ValueError("Only feed may be supplied at reset")
        if "feed" in options and self.curriculum is not None:
            raise ValueError("Use a separate fixed evaluation environment for replay feeds")
        if seed is not None:
            for i in indices:
                self._rng[i] = np.random.default_rng([seed, i])
        if "feed" in options:
            feeds = options["feed"]
            if isinstance(feeds, Feed):
                feeds = [feeds]*self.nworld
            if len(feeds) != self.nworld:
                raise ValueError("Expected one feed per world")
            selected = [feeds[i] for i in indices]
        elif self.curriculum is not None:
            # Keep the exact host split hash and rejection sampler for staged feeds.
            selected = [self.curriculum.sample(self._rng[i]) for i in indices]
        else:
            # Independent streams reproduce the scalar seed in row zero. Only
            # the six random variates per reset row cross the device boundary.
            draws = np.asarray([self._rng[i].random(6) for i in indices]).reshape(-1, 6)
            arrivals = self.config._lo + draws*(self.config._hi-self.config._lo)
            return self.shuttle.from_arrivals(self.shuttle.gravity.new_tensor(arrivals), X_PLANE)
        rows = []
        for feed in selected:
            if not isinstance(feed, Feed):
                raise TypeError("Expected a Feed")
            launch = Shuttle(feed)
            row = np.r_[feed.release, launch.p, launch.v]
            if (not 2.23 <= feed.release <= 2.47
                    or abs(feed.release*1000-round(feed.release*1000)) > 1e-9
                    or not self.observation_space.contains(row)):
                raise ValueError("Expected an in-range feed on a 1 ms release tick")
            rows.append(row)
        return self.shuttle.gravity.new_tensor(np.asarray(rows).reshape(-1, 7))

    @torch.no_grad()
    def reset(self, *, seed=None, mask=None, options=None):
        if self._closed:
            raise RuntimeError("Environment is closed")
        if mask is None:
            mask = torch.ones_like(self.ready)
            indices = range(self.nworld)
        else:
            mask = torch.as_tensor(mask, device=self.device)
            if mask.dtype != torch.bool or mask.shape != self.ready.shape:
                raise ValueError("Expected one boolean per world")
            indices = np.flatnonzero(mask.cpu().numpy()).tolist()
        rows = self._feeds(indices, seed, options or {})
        if self._prefix is None:
            self._prepare()
        else:
            self._restore(self._robot_state(), self._prefix, mask)
        s = self.shuttle
        index = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        s.reset_launches(rows, index, mask)
        s.tick.masked_fill_(mask, self.prefix_frames*20)
        self.ready.logical_or_(mask)
        time = torch.where(self.ready, s.release, s.sample_time)
        return torch.cat((time[:, None], s.p, s.v), 1), {}

    @torch.no_grad()
    def step(self, actions, *, abstain=None):
        if self._closed or not self.ready.any():
            raise gym.error.ResetNeeded("Call reset before each decision")
        actions = torch.as_tensor(actions, device=self.device)
        if actions.shape != (self.nworld, 6):
            raise ValueError("Expected one six-component action per world")
        params = self.motion.decode(actions)
        branch = branch_times(self.shuttle.release)
        refs = self.motion.references(params, branch)
        if abstain is not None:
            abstain = torch.as_tensor(abstain, device=self.device)
            if abstain.dtype != torch.bool or abstain.shape != self.ready.shape:
                raise ValueError("Expected one abstention flag per world")
            refs = torch.where(abstain[:, None, None], self.motion.withdrawal(branch), refs)
        valid = self.ready.clone()
        self.ready.zero_()
        s = self.shuttle
        # Inactive rows have no pending decisions. Retain their final state.
        fields = self._robot_state() + (s.tick, s.active)
        previous = tuple(field.clone() for field in fields)
        s.active.copy_(valid)
        info = self._rollout(refs, valid)
        self._restore(fields, previous, ~valid)
        info.update(action=params, branch_s=branch, valid=valid)
        if abstain is not None:
            info["abstained"] = abstain & valid
        components = reward_components(self.reward, info)
        for term in components.values():
            term.masked_fill_(~valid, 0)
        info["reward_components"] = components
        obs = torch.cat((s.sample_time[:, None], s.p, s.v), 1)
        return obs, sum(components.values()), valid & ~info["truncated"], info["truncated"], info

    def close(self):
        self.config.close()
        self._closed = True
        self._prefix = self.controller = self.sim = self.shuttle = None
        self.motion = None

    def _rollout(self, refs, valid):
        s, sim = self.shuttle, self.sim
        saturated = self._saturated.clone()
        flags = self._flags.clone()
        finite = torch.ones_like(valid)
        fall = torch.zeros_like(valid)
        slip = torch.zeros_like(s.release)
        height = torch.full_like(s.release, torch.inf)
        tilt = torch.zeros_like(height)
        excursion = torch.zeros_like(height)
        elapsed = torch.full_like(s.tick, self.prefix_frames)
        for k in range(self.prefix_frames, self.frames):
            self.controller.tracker.reference.copy_(refs[:, k])
            count, healthy, overflow = self.controller.step()
            active = s.active
            elapsed += active
            saturated += count*active
            flags |= overflow*active
            finite &= healthy | ~active
            # The scalar stroke window includes both 2.30 and 2.90 seconds.
            if 115 <= k+1 <= 145:
                speed = sim.loaded_slip().amax(1)
                torch.maximum(slip, speed.masked_fill(~active, 0), out=slip)
            if k+1 >= 250:
                xy = sim.qpos[:, :2].double()
                if k+1 == 250:
                    anchor = xy.clone()
                height = torch.minimum(height, sim.qpos[:, 2].masked_fill(~active, torch.inf))
                tilt = torch.maximum(tilt, tilt_deg(sim.qpos).masked_fill(~active, 0))
                excursion = torch.maximum(excursion, (xy-anchor).norm(dim=1).masked_fill(~active, 0))
            # Stop scoring this row after the complete control interval containing
            # its first fall. Other worlds can still be flying or recovering.
            fall |= active & fallen(sim.qpos)
            s.active.logical_and_(~fall)

        seconds = elapsed.double()*.02
        truncated = valid & ~fall & (elapsed < 300)
        recovered = (valid & ~fall & finite & (flags == 0) & (elapsed >= 300)
                     & (height >= .77) & (tilt <= 5) & (excursion <= .005))
        x, y = s.landing_point[:, :2].unbind(1)
        nx, ny, nz = s.hit_normal.unbind(1)
        return dict(seconds=seconds, fall=fall, truncated=truncated, recovered=recovered,
                    finite=finite, warnings=flags, abstained=torch.zeros_like(fall),
                    saturation_fraction=saturated.double()/(500*elapsed),
                    recovery_min_height_m=height, recovery_max_tilt_deg=tilt,
                    recovery_xy_excursion_m=excursion, stroke_slip_m_s=slip,
                    contact=s.hit.clone(), contact_s=s.hit_time.clone(),
                    contact_x_m=s.hit_point[:, 0].clone(), min_miss_m=s.min_miss_m.clone(),
                    racket_speed_m_s=s.center_speed.clone(), surface_speed_m_s=s.surface.norm(dim=1),
                    normal_x=nx.clone(), normal_y=ny.clone(), normal_z=nz.clone(),
                    net_s=s.net_time.clone(), net_clear=s.net_clear.clone(),
                    clearance_m=s.net_clearance_m.clone(), legal_landing=s.landing_region == OPPONENT,
                    legal_return=s.legal_return.clone(), landing_region=s.landing_region.clone(),
                    landing_x_m=x.clone(), landing_y_m=y.clone(), landing_s=s.landing_time.clone(),
                    landing_error_m=torch.hypot(x-2, y).masked_fill(~s.landing, torch.inf))


def tilt_deg(qpos):
    return (1-2*qpos[:, 4:6].double().square().sum(1)).clamp(-1, 1).acos().rad2deg()


def fallen(qpos):
    return (qpos[:, 2] < .4) | (tilt_deg(qpos) > 75)

