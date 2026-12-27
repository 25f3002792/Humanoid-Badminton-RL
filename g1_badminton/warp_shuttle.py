"""Batched shuttle flight and swept disk impacts on the current Torch stream."""
from typing import NamedTuple

import torch

from badminton_humanoid.physics import GRAVITY, HALF_LENGTH, HALF_WIDTH, NET_HEIGHT
from .scene import DOUBLES, RADIUS
from .shuttle import RESTITUTION, Shuttle

DT = .001
NO_LANDING, OWN, OPPONENT, OUT = range(4)


class RacketState(NamedTuple):
    """World-space face samples, each field [worlds, 3] with unit normals."""
    center: torch.Tensor
    normal: torch.Tensor
    velocity: torch.Tensor
    omega: torch.Tensor


def _dot(a, b):
    return (a * b).sum(dim=1, keepdim=True)


def _disk_distance(point, center, normal):
    delta = point - center
    depth = _dot(delta, normal)
    outside = ((delta - depth*normal).norm(dim=1) - RADIUS).clamp_min(0)
    return torch.hypot(depth[:, 0], outside)


def _crossing(start, end, *, include_start=False):
    """Only the racket accepts a crossing at the start of the segment."""
    delta = start - end
    parallel = delta.abs() < 1e-12
    f = start / delta.masked_fill(parallel, 1)
    lower = f >= 0 if include_start else f > 0
    valid = (start * end <= 0) & ~parallel & lower & (f <= 1)
    return f.masked_fill(~valid, torch.inf)


def _sweep(start, end, before, after):
    d0 = _dot(start - before.center, before.normal)
    d1 = _dot(end - after.center, after.normal)
    fraction = _crossing(d0, d1, include_start=True)
    f = fraction.clamp_max(1)
    center, normal, linear, omega = (
        (1-f)*a + f*b for a, b in zip(before, after)
    )
    length = normal.norm(dim=1, keepdim=True)
    normal = normal / length.clamp_min(1e-9)
    point = (1-f)*start + f*end
    offset = point - center
    tangent = offset - _dot(offset, normal)*normal
    valid = (length >= 1e-9) & (tangent.norm(dim=1, keepdim=True) <= RADIUS)
    surface = linear + torch.linalg.cross(omega, offset)
    return fraction.masked_fill(~valid, torch.inf), point, normal, surface


class _Crossings(NamedTuple):
    ground: torch.Tensor
    net: torch.Tensor
    point: torch.Tensor
    margin: torch.Tensor
    clear: torch.Tensor
    terminal: torch.Tensor


def _crossings(start, end):
    ground = _crossing(start[:, 2], end[:, 2])
    net = _crossing(start[:, 0], end[:, 0])
    net_point = start + net.clamp_max(1)[:, None] * (end - start)
    lateral = net_point[:, 1].abs()
    height = NET_HEIGHT + (1.55 - NET_HEIGHT) * (lateral / DOUBLES).clamp_max(1)
    margin = net_point[:, 2] - height
    clear = (lateral <= DOUBLES) & (margin > 0)
    terminal = torch.minimum(ground, net.masked_fill(clear, torch.inf))
    return _Crossings(ground, net, net_point, margin, clear, terminal)


class BatchedShuttle:
    """Keep feed, clock and state addresses stable across graph replays.

    Set active in place to enable individual worlds. Episode clocks run even
    while disabled. A stopped shuttle requires reset before it can fly again.
    Missing events have infinite times. landing_region uses NO_LANDING, OWN,
    OPPONENT or OUT. The latest crossing replaces the inbound net record.
    """

    def __init__(self, feeds, device="cuda"):
        self.nworld = len(feeds)
        if not self.nworld:
            raise ValueError("Expected at least one feed")
        self.gravity = torch.tensor(GRAVITY, device=device, dtype=torch.float64)
        self.device = self.gravity.device
        self.p = self.gravity.new_empty((self.nworld, 3))
        self.v = torch.empty_like(self.p)
        self.release = self.gravity.new_empty(self.nworld)
        self.tick = torch.zeros(self.nworld, device=device, dtype=torch.long)
        self.active = torch.ones_like(self.tick, dtype=torch.bool)
        self.stopped = torch.zeros_like(self.active)
        self.hit = torch.zeros_like(self.active)
        self.hit_time = torch.empty_like(self.release)
        self.min_miss_m = torch.empty_like(self.release)
        self.sample_time = torch.empty_like(self.release)
        self.center_speed = torch.empty_like(self.release)
        self.hit_point = torch.empty_like(self.p)
        self.hit_normal = torch.empty_like(self.p)
        self.incoming = torch.empty_like(self.p)
        self.outgoing = torch.empty_like(self.p)
        self.surface = torch.empty_like(self.p)
        self.net = torch.empty_like(self.active)
        self.net_time = torch.empty_like(self.release)
        self.net_point = torch.empty_like(self.p)
        self.net_clearance_m = torch.empty_like(self.release)
        self.net_clear = torch.empty_like(self.active)
        self.blocked_net = torch.empty_like(self.active)
        self.landing = torch.empty_like(self.active)
        self.landing_time = torch.empty_like(self.release)
        self.landing_point = torch.empty_like(self.p)
        self.landing_region = torch.empty_like(self.tick)
        self.legal_return = torch.empty_like(self.active)
        self.reset(feeds)

    def reset(self, feeds=None, *, mask=None):
        """Optionally replace feeds using a full batch in world order, outside capture."""
        if mask is not None and (mask.shape != self.tick.shape or mask.dtype != torch.bool
                                 or mask.device != self.device):
            raise ValueError("Expected a device bool mask with one entry per world")
        if feeds is not None:
            if len(feeds) != self.nworld:
                raise ValueError("Expected one feed per world")
            # Validate host inputs with the CPU contract before changing any row.
            rows = []
            for feed in feeds:
                launch = Shuttle(feed)
                rows.append([*launch.p, *launch.v, feed.release])
            incoming = self.gravity.new_tensor(rows)
            if mask is None:
                self._launch = incoming
            else:
                torch.where(mask[:, None], incoming, self._launch, out=self._launch)
        if mask is None:
            mask = torch.ones_like(self.active)
        torch.where(mask[:, None], self._launch[:, :3], self.p, out=self.p)
        torch.where(mask[:, None], self._launch[:, 3:6], self.v, out=self.v)
        torch.where(mask, self._launch[:, 6], self.release, out=self.release)
        self.tick.masked_fill_(mask, 0)
        self.active.masked_fill_(mask, True)
        for field in (self.stopped, self.hit, self.net, self.net_clear, self.blocked_net,
                      self.landing, self.legal_return):
            field.masked_fill_(mask, False)
        for field in (self.hit_time, self.net_time, self.landing_time, self.min_miss_m):
            field.masked_fill_(mask, torch.inf)
        self.sample_time.masked_fill_(mask, 0)
        self.center_speed.masked_fill_(mask, 0)
        self.net_clearance_m.masked_fill_(mask, 0)
        self.landing_region.masked_fill_(mask, NO_LANDING)
        for field in (self.hit_point, self.hit_normal, self.incoming, self.outgoing,
                      self.surface, self.net_point, self.landing_point):
            field.masked_fill_(mask[:, None], 0)

    def reset_launches(self, rows, indices, mask):
        """Install selected [release, xyz, velocity] rows without rebinding graph inputs."""
        self._launch.index_copy_(0, indices, rows.roll(-1, 1))
        self.reset(mask=mask)

    def from_arrivals(self, arrivals, plane):
        """Invert the 250 ms flight in reachability.launch for a batch of arrivals."""
        p = torch.cat((torch.full_like(arrivals[:, :1], plane), arrivals[:, :2]), 1)
        v = arrivals[:, 2:5]
        for _ in range(250):
            p, v = self._rk4(p, v, -.001)
        release = (arrivals[:, 5:6]*1000).round().sub(250)/1000
        return torch.cat((release, p, v), 1)

    def _acceleration(self, v):
        return self.gravity - .22 * torch.linalg.vector_norm(v, dim=1, keepdim=True) * v

    def _rk4(self, p, v1, dt):
        a1 = self._acceleration(v1)
        v2 = v1 + dt * a1 / 2
        a2 = self._acceleration(v2)
        v3 = v1 + dt * a2 / 2
        a3 = self._acceleration(v3)
        v4 = v1 + dt * a3
        a4 = self._acceleration(v4)
        return (p + dt * (v1 + 2*v2 + 2*v3 + v4) / 6,
                v1 + dt * (a1 + 2*a2 + 2*a3 + a4) / 6)

    def _record_net(self, events, enabled, time, dt):
        # A net crossing wins a tie with either ground or face.
        crossed = enabled & events.net.isfinite() & (events.net <= events.ground)
        self.net.logical_or_(crossed)
        self.blocked_net.logical_or_(crossed & ~events.clear)
        torch.where(crossed, events.clear, self.net_clear, out=self.net_clear)
        torch.where(crossed, time + dt*events.net, self.net_time, out=self.net_time)
        torch.where(crossed, events.margin, self.net_clearance_m, out=self.net_clearance_m)
        torch.where(crossed[:, None], events.point, self.net_point, out=self.net_point)

    def _record_landing(self, landed, time, point):
        x, y = point[:, 0], point[:, 1]
        inside = (x.abs() <= HALF_LENGTH) & (y.abs() <= HALF_WIDTH)
        region = torch.where(inside, torch.where(x > 0, OPPONENT, OWN), OUT)
        self.landing.logical_or_(landed)
        torch.where(landed, time, self.landing_time, out=self.landing_time)
        torch.where(landed[:, None], point, self.landing_point, out=self.landing_point)
        torch.where(landed, region, self.landing_region, out=self.landing_region)
        self.legal_return.logical_or_(landed & (region == OPPONENT) & self.hit
                                      & (self.hit_point[:, 0] < 0) & self.net_clear
                                      & (self.net_time > self.hit_time))

    def _finish(self, start, v, dt, end, velocity, terminal):
        # CPU interpolates position but integrates velocity over the shorter interval.
        f = terminal.clamp_max(1)
        _, partial = self._rk4(start, v, dt*f)
        point = start + f*(end-start)
        return (torch.where(terminal.isfinite(), point, end),
                torch.where(terminal.isfinite(), partial, velocity))

    @torch.no_grad()
    def step(self, before=None, after=None):
        """Advance one millisecond with optional simulated face endpoints."""
        if (before is None) != (after is None):
            raise ValueError("Expected both racket endpoints")
        time = self.tick.double() * DT
        moving = self.active & ~self.stopped & (time + 1e-10 >= self.release)
        end, velocity = self._rk4(self.p, self.v, DT)
        events = _crossings(self.p, end)
        start, v = self.p, self.v
        remaining = torch.full_like(time, DT)
        if before is not None:
            tracking = moving & ~self.hit
            gap = _disk_distance(self.p, before.center, before.normal)
            torch.minimum(self.min_miss_m, gap.masked_fill(~tracking, torch.inf),
                          out=self.min_miss_m)
            face, point, normal, surface = _sweep(self.p, end, before, after)
            # Net and ground win ties. A clear net permits the later face event.
            contact = (moving & ~self.hit)[:, None] & (face < events.terminal[:, None])
            self._record_net(events, contact[:, 0] & (events.net <= face[:, 0]), time, DT)
            f = face.masked_fill(~contact, 0)
            _, incoming = self._rk4(self.p, self.v, DT*f)
            outgoing = incoming - (1+RESTITUTION)*_dot(incoming-surface, normal)*normal
            speed = ((1-f)*before.velocity + f*after.velocity).norm(dim=1)
            torch.where(contact[:, 0], speed, self.center_speed, out=self.center_speed)
            self.min_miss_m.masked_fill_(contact[:, 0], 0)
            torch.where(contact[:, 0], time + DT*f[:, 0], self.hit_time, out=self.hit_time)
            for dest, value in ((self.hit_point, point), (self.hit_normal, normal),
                                (self.incoming, incoming), (self.outgoing, outgoing),
                                (self.surface, surface)):
                torch.where(contact, value, dest, out=dest)
            self.hit.logical_or_(contact[:, 0])

            # Start a new flight segment at impact, discarding later inbound crossings.
            remaining = DT*(1-f[:, 0])
            time = time + DT*f[:, 0]
            start = torch.where(contact, point, self.p)
            v = torch.where(contact, outgoing, self.v)
            end, velocity = self._rk4(start, v, remaining[:, None])
            events = _crossings(start, end)
        self._record_net(events, moving, time, remaining)
        stopped = moving & events.terminal.isfinite()
        landed = stopped & (events.ground < events.net)
        final_p, final_v = self._finish(start, v, remaining[:, None], end, velocity,
                                        events.terminal[:, None])
        fraction = events.terminal.clamp_max(1)
        torch.where(moving, time + remaining*fraction, self.sample_time, out=self.sample_time)
        if before is not None:
            f = fraction[:, None]
            center = (1-f)*before.center + f*after.center
            normal = torch.nn.functional.normalize((1-f)*before.normal + f*after.normal)
            gap = _disk_distance(final_p, center, normal)
            torch.minimum(self.min_miss_m, gap.masked_fill(~stopped | self.hit, torch.inf),
                          out=self.min_miss_m)
        self._record_landing(landed, time + remaining*events.ground, final_p)
        torch.where(moving[:, None], final_p, self.p, out=self.p)
        torch.where(moving[:, None], final_v, self.v, out=self.v)
        self.stopped.logical_or_(stopped)
        self.tick.add_(1)
