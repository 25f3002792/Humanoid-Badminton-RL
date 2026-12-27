"""Compare batched free flight and swept impacts with the scalar simulation."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from g1_badminton.shuttle import Feed, Shuttle
from g1_badminton.scene import Face, RADIUS
from badminton_humanoid.physics import HALF_LENGTH, HALF_WIDTH
from g1_badminton.warp_shuttle import (NO_LANDING, OPPONENT, OUT, OWN, BatchedShuttle,
                                       RacketState)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))]


def captured_step(batch, *args):
    if batch.device.type == "cpu":
        return lambda: batch.step(*args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        batch.step(*args)
        batch.reset()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        batch.step(*args)
    return graph.replay


def check_events(batch, refs):
    regions = {"own": OWN, "opponent": OPPONENT, "out": OUT}
    np.testing.assert_allclose(batch.sample_time.cpu(),
                               [r.samples[-1][0] if r.samples else 0. for r in refs],
                               atol=1e-11, rtol=0)
    np.testing.assert_allclose(batch.min_miss_m.cpu(),
                               [r.min_miss_m if r.min_miss_m is not None else np.inf for r in refs],
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(batch.center_speed.cpu(),
                               [r.hit["center_speed_m_s"] if r.hit else 0. for r in refs],
                               atol=1e-11, rtol=0)
    assert batch.stopped.tolist() == [r.stopped for r in refs]
    for name in ("hit", "net", "landing"):
        records = [getattr(r, name) for r in refs]
        assert getattr(batch, name).tolist() == [e is not None for e in records]
        np.testing.assert_allclose(getattr(batch, name+"_time").cpu(),
                                   [e["time"] if e else np.inf for e in records],
                                   atol=1e-11, rtol=0)
        np.testing.assert_allclose(getattr(batch, name+"_point").cpu(),
                                   [e["point"] if e else [0.]*3 for e in records],
                                   atol=1e-10, rtol=0)
    assert batch.net_clear.tolist() == [bool(r.net and r.net["clear"]) for r in refs]
    assert batch.blocked_net.tolist() == [bool(r.net and not r.net["clear"]) for r in refs]
    np.testing.assert_allclose(batch.net_clearance_m.cpu(),
                               [r.net["clearance_m"] if r.net else 0 for r in refs],
                               atol=1e-10, rtol=0)
    assert batch.landing_region.tolist() == [
        regions[r.landing["region"]] if r.landing else NO_LANDING for r in refs]
    assert batch.legal_return.tolist() == [
        bool(r.hit and r.net and r.net["clear"] and r.hit["point"][0] < 0
             and r.net["time"] > r.hit["time"] and r.landing
             and r.landing["region"] == "opponent") for r in refs]


def compare(feeds, steps, device, reset_at):
    batch = BatchedShuttle(feeds, device)
    reference = [Shuttle(feed) for feed in feeds]
    clocks = np.zeros(len(feeds), dtype=int)
    selected = np.arange(len(feeds)) % 3 == 0
    mask = torch.tensor(selected, device=device)
    replacements = feeds[::-1]
    enabled = np.ones(len(feeds), dtype=bool)
    enabled[-1] = False
    active = torch.tensor(enabled, device=device)
    actual = torch.empty((steps, len(feeds), 7), device=device, dtype=torch.float64)
    expected = np.empty(actual.shape)

    advance = captured_step(batch)

    batch.active.copy_(active)
    for tick in range(steps):
        if tick == reset_at:
            batch.reset(replacements, mask=mask)
            clocks[selected] = 0
            for i in np.flatnonzero(selected):
                reference[i] = Shuttle(replacements[i])
        if tick == reset_at + 1:
            batch.active.fill_(True)
            enabled.fill(True)
        advance()
        actual[tick, :, :3].copy_(batch.p)
        actual[tick, :, 3:6].copy_(batch.v)
        actual[tick, :, 6].copy_(batch.stopped)
        for i, shuttle in enumerate(reference):
            if enabled[i]:
                shuttle.advance(clocks[i] * .001, .001)
            expected[tick, i, :3] = shuttle.p
            expected[tick, i, 3:6] = shuttle.v
            expected[tick, i, 6] = shuttle.stopped
        clocks += 1
        if steps >= 500 and (tick + 1) % 500 == 0:
            print(f"{device} {len(feeds)} worlds {tick+1}/{steps} ticks queued", flush=True)

    error = actual.cpu().numpy() - expected
    check_events(batch, reference)
    np.testing.assert_array_equal(batch.tick.cpu().numpy(), clocks)
    np.testing.assert_array_equal(error[..., 6], 0)
    for label, delta in (("position_m", error[..., :3]), ("velocity_m_s", error[..., 3:6])):
        norms = np.linalg.norm(delta, axis=-1)
        p50, p95, p99, maximum = np.percentile(norms, [50, 95, 99, 100])
        print(f"{device} {label} {p50=:.4g} {p95=:.4g} {p99=:.4g} {maximum=:.4g}", flush=True)
        assert maximum < 1e-10


@pytest.mark.parametrize("device", DEVICES)
def test_flight_smoke(device):
    compare([
        Feed(0., (-.012, 0., 1.), (5., 0., 1.)),  # blocked net
        Feed(.003, (.01, -.5, 2.), (-4., 1., 3.)),  # clear
        Feed(.002, (-1., 0., .005), (0., 0., -2.)),
        Feed(.018, (-2., 1., 1.), (-2., 0., 1.)),
        Feed(.009, (-2., 0., 1.), (0., 0., 0.)),
        Feed(0., (-.005, 3.1, 3.), (10., 0., 0.)),
    ], 40, device, 10)


@pytest.mark.parametrize("device", DEVICES)
def test_full_flight(device):
    rng = np.random.default_rng(47)
    feeds = [Feed(i * .013, tuple(rng.uniform([-4, -3, .5], [4, 3, 3])),
                  tuple(rng.uniform([-20, -5, -3], [20, 5, 12]))) for i in range(32)]
    feeds[1] = Feed(2.35, (-1.41834, -.77396, .80759), (-2.01330, 0., 1.48186))
    compare(feeds, 3000, device, 600)


def disk(x=-1., z=1., angle=0., speed=0., spin=0.):
    c, s = np.cos(angle), np.sin(angle)
    return Face(np.array([x, 0., z]), np.array([[-s, 0., c], [c, 0., s], [0., 1., 0.]]),
                np.array([speed, 0., 0.]), np.array([0., 0., spin]))


def endpoints(faces, device):
    return RacketState(*(torch.as_tensor(np.stack([getattr(face, name) for face in faces]),
                                         device=device) for name in RacketState._fields))


@pytest.mark.parametrize("device", DEVICES)
def test_swept_smoke(device):
    fixed = disk()
    direct = Feed(0., (-1.005, 0., 1.), (12., 0., 0.))
    low = Feed(0., (-.004, 0., 1.), (15., 0., 0.))
    cases = [
        (direct, fixed, fixed, True),
        (Feed(0., (-1., RADIUS, 1.), (12., 0., 0.)), fixed, fixed, True),
        (Feed(0., (-1.005, RADIUS+.0001, 1.), (12., 0., 0.)), fixed, fixed, False),
        (Feed(0., (-1.2, 0., 1.), (500., 0., 0.)), fixed, fixed, True),
        (Feed(0., (-1., .06, 1.), (0., 0., 0.)),
         disk(-1.012, angle=-.01, speed=22., spin=12.),
         disk(-.988, angle=.016, speed=26., spin=40.), True),
        (low, disk(.003), disk(.003), False),  # blocked net first
        (low, disk(0.), disk(0.), False),  # coincident net
        (low, disk(-.002), disk(-.002), True),  # rebound avoids net
        (Feed(0., (-.004, 0., 2.), (15., 0., 0.)), disk(.003, 2.), disk(.003, 2.), True),
        (Feed(0., (-1.005, 0., .001), (12., 0., -10.)), disk(z=0.), disk(z=0.), False),
        (Feed(0., (-1.005, 0., .006), (12., 0., -10.)), disk(z=0.), disk(z=0.), True),
        (Feed(0., (-1., 0., 1.), (10., 0., 0.)), fixed, fixed, True),
        (Feed(.001, direct.position, direct.velocity), fixed, fixed, False),
        (Feed(0., (-1., 0., 1.), (0., 1., 0.)), fixed, fixed, False),  # coplanar
        (Feed(0., (-1., 0., 1.), (0., 0., 0.)),
         disk(-1.01), disk(-1.01, angle=np.pi), False),  # degenerate normal
        (direct, fixed, fixed, False),  # disabled
    ]
    feeds, before, after, hits = zip(*cases)
    batch = BatchedShuttle(feeds, device)
    a, b = endpoints(before, device), endpoints(after, device)
    refs = [Shuttle(feed) for feed in feeds]
    advance = captured_step(batch, a, b)
    batch.active[-1] = False

    for tick in range(3):
        if tick == 1:
            # Sweep across outgoing shuttles again. Only reset rows may hit twice.
            a.center[:, 0].fill_(-1.05)
            b.center[:, 0].fill_(-.95)
            before = [replace(face, center=c) for face, c in zip(before, a.center.cpu().numpy())]
            after = [replace(face, center=c) for face, c in zip(after, b.center.cpu().numpy())]
        if tick == 2:
            mask = torch.arange(len(feeds), device=device) % 2 == 0
            batch.reset(mask=mask)
            assert batch.hit_time[mask].isinf().all()
            assert not batch.hit[mask].any()
        advance()
        if tick == 0:
            assert batch.hit.tolist() == list(hits)
        for i, (left, right) in enumerate(zip(before, after)):
            if i == len(feeds)-1:
                continue
            if tick == 2 and i % 2 == 0:
                refs[i] = Shuttle(feeds[i])
            refs[i].advance((0 if tick == 2 and i % 2 == 0 else tick)*.001, .001, left, right)
        check_events(batch, refs)
        np.testing.assert_allclose(batch.p.cpu(), [r.p for r in refs], atol=1e-11, rtol=0)
        np.testing.assert_allclose(batch.v.cpu(), [r.v for r in refs], atol=1e-10, rtol=0)
        for key, field in (("time", batch.hit_time), ("point", batch.hit_point),
                           ("normal", batch.hit_normal), ("surface", batch.surface),
                           ("incoming", batch.incoming), ("outgoing", batch.outgoing)):
            expected = [r.hit[key] for r in refs if r.hit]
            np.testing.assert_allclose(field[batch.hit].cpu(), expected, atol=1e-11, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_scoring(device):
    # A moving face reverses the inbound shot and crosses again in the same tick.
    strike = disk(-.002, 2., speed=8.)
    miss = disk(-3.)
    cases = [
        (Feed(0., (.001, 0., 2.), (-12., 0., -30.)), strike),
        (Feed(.002, (-.001, 0., 2.), (12., 0., -30.)), miss),  # no contact
        (Feed(0., (-.001, 0., 2.), (12., 0., -30.)), disk(.002, 2., speed=14.)),
        (Feed(0., (-.001, 0., 1.54), (12., 0., -30.)), miss),
        (Feed(0., (-.001, 3., 1.54), (12., 0., -30.)), miss),  # raised net
        (Feed(0., (-.001, 3.06, 2.), (12., 0., -3.)), miss),  # outside posts
        (Feed(0., (-.001, 0., .001), (1., 0., -10.)), miss),  # ground first
        (Feed(0., (-.001, 0., .01), (12., 0., -20.)), miss),  # net first
        (Feed(0., (-.003, 0., 1.), (-12., 0., -30.)), disk(-.005, 1.)),
        (Feed(0., (-.003, 2.58, 2.), (-12., 2., -30.)),
         replace(strike, center=np.array([-.005, 2.58, 2.]))),
        (Feed(0., (-1.003, 0., .01), (12., 0., -20.)), disk(z=0.)),
        (Feed(0., (-.003, 0., 2.), (12., 0., -30.)), strike),  # same tick return
    ]
    for x, y in [(HALF_LENGTH, -HALF_WIDTH), (-HALF_LENGTH, HALF_WIDTH),
                 (HALF_LENGTH+1e-8, 0.), (1., HALF_WIDTH+1e-8), (0., 0.)]:
        cases.append((Feed(0., (x, y, .003), (0., 0., -5.)), miss))
    feeds, faces = zip(*cases)
    batch = BatchedShuttle(feeds, device)
    state = endpoints(faces, device)
    advance = captured_step(batch, state, state)
    refs = [Shuttle(feed) for feed in feeds]
    for tick in range(100):
        advance()
        for ref, face in zip(refs, faces):
            ref.advance(tick*.001, .001, face, face)
        if tick == 0:
            check_events(batch, refs)
    check_events(batch, refs)
    assert batch.legal_return.nonzero().flatten().tolist() == [0, 11]
    assert batch.landing_region[9].item() == OUT
    assert batch.landing_region[-5:].tolist() == [OPPONENT, OWN, OUT, OUT, OWN]
    assert batch.stopped.all()
    mask = torch.arange(len(feeds), device=device) % 2 == 0
    batch.reset(mask=mask)
    for i in range(0, len(feeds), 2):
        refs[i] = Shuttle(feeds[i])
    check_events(batch, refs)
    advance()
    for i in range(0, len(feeds), 2):
        refs[i].advance(0., .001, faces[i], faces[i])
    check_events(batch, refs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_controller_replay_and_partial_reset():
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("warp")
    from twist_baseline.controller import FrozenPolicy
    from g1_badminton.warp_controller import WarpController
    from g1_badminton.warp_physics import WarpPhysics

    sim = WarpPhysics(2, court=True)
    feeds = [Feed(.015, (-1., 0., 1.), (3., 0., 2.)), Feed(0., (-2., 1., 2.), (0., 1., 0.))]
    batch = BatchedShuttle(feeds, sim.device)
    controller = WarpController(sim, FrozenPolicy(device=sim.device), shuttle=batch)
    controller.step()
    controller.capture_physics()
    controller.reset()
    controller.step()
    controller.reset(torch.tensor([True, False], device=sim.device))
    controller.step()
    assert batch.tick.tolist() == [20, 40]
    for i, ticks in enumerate([20, 40]):
        reference = Shuttle(feeds[i])
        for tick in range(ticks):
            reference.advance(tick * .001, .001)
        np.testing.assert_allclose(batch.p[i].cpu().numpy(), reference.p, atol=1e-10, rtol=0)
        np.testing.assert_allclose(batch.v[i].cpu().numpy(), reference.v, atol=1e-10, rtol=0)

    controller.reset()
    face = sim.racket_state()
    start = (face.center + .005*face.normal).cpu().numpy()
    velocity = (-15*face.normal).cpu().numpy()
    batch.reset([Feed(0., p, v) for p, v in zip(start, velocity)])
    controller.step()
    assert batch.hit.tolist() == [True, True]
    assert (batch.hit_time < .001).all()
    torch.testing.assert_close(batch.hit_normal, face.normal, atol=.02, rtol=0)
    outgoing = batch.outgoing.clone()
    controller.reset(torch.tensor([True, False], device=sim.device))
    assert batch.hit.tolist() == [False, True]
    controller.step()
    assert batch.hit.tolist() == [True, True]
    torch.testing.assert_close(batch.outgoing[1], outgoing[1])
