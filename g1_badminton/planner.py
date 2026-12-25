"""Causal stationary interception using dry robot measurements and incoming state only."""
from dataclasses import dataclass

import numpy as np

from badminton_humanoid.physics import flight_step, impact_velocity, swept_disk_contact
from .reference import Forehand, standing
from .scene import RADIUS
from .shuttle import Feed, RESTITUTION, Shuttle

NOMINAL = Forehand()
BRANCHES = (2.40, 2.52)
LEAD = .050
PLANE = -1.894


@dataclass(frozen=True)
class Motion:
    """Shared scripted prefix, then a smooth transition to an action or withdrawal."""
    branch: float
    swing: Forehand | None

    def __call__(self, t):
        dt = t - self.branch
        if dt <= 0 or self.swing == NOMINAL:
            return NOMINAL(t)
        if self.swing is None:
            # Smoothly stop advancing through the stroke and return to stand.
            source = NOMINAL(self.branch + .04*np.tanh(dt/.04))
            target = standing()
            u = min(dt/1.2, 1.)
        else:
            source, target = NOMINAL(t), self.swing(t)
            u = min(dt/.16, 1.)
        w = u**3*(10-15*u+6*u*u)
        return tuple(a + w*(b-a) for a, b in zip(source, target))


def branch_time(now):
    return next((b for b in BRANCHES if b >= now+LEAD-1e-10), None)


def forecast(observation, horizon=.55, step=.005):
    """Rows of time, world position and velocity through the first ground crossing."""
    shuttle = Shuttle(observation)
    rows = [[observation.release, *shuttle.p, *shuttle.v]]
    p, v = shuttle.p, shuttle.v
    for i in range(1, int(np.ceil(horizon/step))+1):
        p, v = flight_step(p, v, step)
        rows.append([observation.release+i*step, *p, *v])
        if p[2] <= 0:
            break
    return np.array(rows)


@dataclass(frozen=True)
class Envelope:
    earliest: float
    latest: float
    min_speed: float
    max_speed: float
    max_saturation: float

    @classmethod
    def fit(cls, rows):
        safe = [r for r in rows if r["split"] == "exploration" and r["recovered"]
                and not r["fall"] and not r["warnings"]]
        hits = [r for r in safe if r["contact"]]
        if not hits:
            raise ValueError("No recovered exploration contacts for calibration")
        times = [r["contact_s"] for r in hits]
        speeds = [r["racket_speed_m_s"] for r in hits]
        return cls(min(times), max(times), min(speeds), max(speeds),
                   max(r["saturation_fraction"] for r in safe))


def crossing_time(times, centers):
    x = centers[:, 0]
    indices = np.flatnonzero((x[:-1] < PLANE) & (x[1:] >= PLANE) & (times[:-1] > 2.2))
    if not len(indices):
        raise ValueError("Dry swing never crossed the interception plane")
    i = indices[0]
    return float(np.interp(PLANE, x[i:i+2], times[i:i+2]))


@dataclass(frozen=True)
class Trace:
    motion: Motion
    times: np.ndarray
    centers: np.ndarray
    normals: np.ndarray
    twists: np.ndarray
    lag: float
    saturation: float
    tilt: float
    recovered: bool

    @classmethod
    def measured(cls, motion, reference, actual, metrics):
        t = actual["time"]
        lag = crossing_time(t, actual["face_center"]) - crossing_time(t, reference["face_center"])
        return cls(motion, t, actual["face_center"], actual["face_rotation"][:, :, 2],
                   actual["face_twist"], lag, metrics["saturation_fraction"],
                   metrics["recovery_max_tilt_deg"], metrics["recovered"])


@dataclass(frozen=True)
class Candidate:
    trace: Trace
    time: float
    point: np.ndarray
    speed: float
    radius: float
    outgoing: np.ndarray


def intercept(path, trace):
    """First swept disk hit against the delayed, measured face trajectory."""
    t = path[:, 0]
    p = path[:, 1:4]
    def sample(values):
        return np.column_stack([np.interp(t, trace.times, col) for col in values.T])

    centers, normals = sample(trace.centers), sample(trace.normals)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    depth = np.sum((p-centers)*normals, axis=1)
    for i in np.flatnonzero(depth[:-1]*depth[1:] <= 0):
        hit = swept_disk_contact(p[i], p[i+1], centers[i], centers[i+1],
                                 normals[i], normals[i+1], RADIUS)
        if not hit:
            continue
        f, point, normal = hit
        at = t[i]+f*(t[i+1]-t[i])
        if point[2] <= 0 or point[0] >= 0 or not trace.times[0] <= at <= trace.times[-1]:
            return None
        offset = point - ((1-f)*centers[i]+f*centers[i+1])
        twist = np.array([np.interp(at, trace.times, col) for col in trace.twists.T])
        surface = twist[:3] + np.cross(twist[3:], offset)
        incoming = (1-f)*path[i, 4:] + f*path[i+1, 4:]
        outgoing = impact_velocity(incoming, surface, normal, RESTITUTION)
        return Candidate(trace, float(at), point, float(np.linalg.norm(twist[:3])),
                         float(np.linalg.norm(offset)), outgoing)
    return None


def feasible(c, limits):
    # Actual face paths already include tracking lag. Reserve it once for the
    # action to affect the robot, without shifting the measured path again.
    ready = c.trace.motion.branch + max(0., c.trace.lag)
    return (c.trace.recovered and c.trace.saturation <= limits.max_saturation
            and max(ready, limits.earliest) <= c.time <= limits.latest
            and limits.min_speed <= c.speed <= limits.max_speed)


def return_quality(c):
    shuttle = Shuttle(Feed(0., tuple(c.point), tuple(c.outgoing)))
    for i in range(125):
        shuttle.advance(i*.02, .02)
        if shuttle.stopped:
            break
    legal = bool(shuttle.net and shuttle.net["clear"] and shuttle.landing
                 and shuttle.landing["region"] == "opponent")
    clearance = np.clip(shuttle.net["clearance_m"]/.3, 0., 1.) if legal else 0.
    return legal, float(clearance)


def score(c, limits):
    legal, clearance = return_quality(c)
    center = max(0., 1-c.radius/RADIUS)
    stability = 1-.5*(c.trace.tilt/5 + c.trace.saturation/limits.max_saturation)
    return 4*legal + 2*center + .5*clearance + stability


@dataclass(frozen=True)
class Plan:
    status: str
    motion: Motion
    candidate: Candidate | None
    feasible_count: int


def plan(observation, traces, limits, method="scored"):
    if method not in ("earliest", "scored"):
        raise ValueError("Expected earliest or scored")
    branch = branch_time(observation.release)
    path = forecast(observation)
    options = []
    for trace in traces:
        if trace.motion.branch == branch:
            c = intercept(path, trace)
            if c is not None and feasible(c, limits):
                options.append(c)
    if not options:
        withdrawal = Motion(branch if branch is not None else np.ceil(observation.release*50)/50, None)
        return Plan("no_feasible_interception", withdrawal, None, 0)
    best = (min(options, key=lambda c: c.time) if method == "earliest"
            else max(options, key=lambda c: score(c, limits)))
    return Plan("intercept", best.trace.motion, best, len(options))
