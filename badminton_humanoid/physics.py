"""Point-shuttle flight and approximate swept contact, in metres and seconds.

Drag is acceleration -k*|v-w|*(v-w); k is Cd*rho*A/(2*m), units 1/metre.
The default coefficient and restitution are hypotheses, not calibrated data.
"""
import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])
HALF_LENGTH = 6.70
HALF_WIDTH = 2.59  # Singles court; configurable rules require their own model.
NET_HEIGHT = 1.524  # Simplified constant height; no sag or raised side posts.


def flight_step(position, velocity, dt, drag=0.22, wind=None):
    """RK4 integration, also used backward for short, reachable training feeds."""
    wind = np.zeros(3) if wind is None else np.asarray(wind)
    state = np.concatenate([position, velocity]).astype(float)

    def derivative(s):
        relative = s[3:] - wind
        return np.concatenate([s[3:], GRAVITY - drag * np.linalg.norm(relative) * relative])

    k1 = derivative(state)
    k2 = derivative(state + dt * k1 / 2)
    k3 = derivative(state + dt * k2 / 2)
    k4 = derivative(state + dt * k3)
    result = state + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
    return result[:3], result[3:]


def swept_disk_contact(p0, p1, c0, c1, n0, n1, radius):
    """Find an approximate crossing of a moving racket disk by a point shuttle.

    Linear endpoint signed-distance interpolation prevents straight-line
    tunnelling. Fast rotation remains approximate: use a small physics dt.
    Returns (fraction, point, normal), or None. No proximity-only hits.
    """
    d0, d1 = float(np.dot(p0-c0, n0)), float(np.dot(p1-c1, n1))
    if d0 * d1 > 0 or abs(d0-d1) < 1e-12:
        return None
    t = d0 / (d0-d1)
    if not 0 <= t <= 1:
        return None
    normal = (1-t)*n0 + t*n1
    length = np.linalg.norm(normal)
    if length < 1e-9:
        return None
    normal /= length
    point = (1-t)*p0 + t*p1
    center = (1-t)*c0 + t*c1
    offset = point-center
    tangent = offset - np.dot(offset, normal)*normal
    if np.linalg.norm(tangent) > radius:
        return None
    return t, point, normal


def impact_velocity(velocity, racket_velocity, normal, restitution):
    relative_normal = float(np.dot(velocity-racket_velocity, normal))
    return velocity - (1+restitution)*relative_normal*normal


def plane_crossing(p0, p1, axis, value=0.0):
    a, b = p0[axis]-value, p1[axis]-value
    if a*b > 0 or abs(a-b) < 1e-12:
        return None
    fraction = a/(a-b)
    if not 0 < fraction <= 1:
        return None
    return fraction, p0 + fraction*(p1-p0)


def inside_opponent_court(point):
    return bool(0 < point[0] <= HALF_LENGTH and abs(point[1]) <= HALF_WIDTH)
