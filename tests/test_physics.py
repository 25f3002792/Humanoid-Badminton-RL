import numpy as np
from numpy.testing import assert_allclose
from badminton_humanoid.physics import (
    flight_step, swept_disk_contact, impact_velocity, plane_crossing, inside_opponent_court)


def test_ballistic_limit_matches_closed_form():
    p, v = np.array([0., 0., 10.]), np.array([3., 1., 2.])
    out_p, out_v = flight_step(p, v, .1, drag=0)
    assert_allclose(out_p, p+v*.1+np.array([0, 0, -.5*9.81*.1**2]))
    assert_allclose(out_v, v+np.array([0, 0, -.981]))


def test_drag_reduces_horizontal_speed():
    _, v = flight_step(np.array([0., 0., 10.]), np.array([30., 0., 0.]), .002)
    assert 0 < v[0] < 30


def test_reverse_feed_reaches_target():
    target, incoming = np.array([-2., -.2, 1.8]), np.array([-4., 0., -1.])
    p, v = target.copy(), incoming.copy()
    for _ in range(160):
        p, v = flight_step(p, v, -.002)
    for _ in range(160):
        p, v = flight_step(p, v, .002)
    assert_allclose(p, target, atol=1e-8)
    assert_allclose(v, incoming, atol=1e-8)


def test_fast_shuttle_does_not_tunnel_and_off_disk_does_not_hit():
    center, normal = np.zeros(3), np.array([1., 0., 0.])
    hit = swept_disk_contact(np.array([1., 0, 0]), np.array([-1., 0, 0]), center, center, normal, normal, .13)
    assert hit is not None
    assert hit[0] == .5
    assert swept_disk_contact(np.array([1., .3, 0]), np.array([-1., .3, 0]), center, center, normal, normal, .13) is None


def test_moving_racket_and_restitution_in_surface_frame():
    normal = np.array([1., 0., 0.])
    assert swept_disk_contact(np.zeros(3), np.zeros(3), np.array([-1., 0, 0]), np.array([1., 0, 0]), normal, normal, .13) is not None
    incoming, surface = np.array([-4., 2., 0.]), np.array([3., 0., 0.])
    out = impact_velocity(incoming, surface, normal, .8)
    assert_allclose(out, [8.6, 2, 0])
    assert_allclose(np.dot(out-surface, normal), -.8*np.dot(incoming-surface, normal))


def test_crossing_and_singles_bounds():
    t, point = plane_crossing(np.array([-1., 0., 2.]), np.array([1., 0., 1.]), 0)
    assert t == .5
    assert_allclose(point, [0, 0, 1.5])
    assert inside_opponent_court(np.array([6.7, 2.59, 0]))
    assert not inside_opponent_court(np.array([6.71, 0, 0]))
    assert not inside_opponent_court(np.array([-1, 0, 0]))
