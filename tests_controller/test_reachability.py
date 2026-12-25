"""Design, physical diagnostics and interruption tests without additional robot trials."""
import csv
import json

import numpy as np
import pytest

from badminton_humanoid.physics import flight_step
from g1_badminton import reachability as reach
from g1_badminton.scene import Face
from g1_badminton.shuttle import Feed, Shuttle, disk_distance


def test_design_and_launch():
    jobs = list(reach.design(42, 32))
    assert len({feed for _, feed, *_ in jobs}) == len(jobs) == 8
    assert [j[:4] for j in jobs] == [j[:4] for j in reach.design(42, 32)]
    assert jobs[0][1] != next(reach.design(43, 32))[1]
    for split, n in zip(reach.SPLITS, (4, 2, 2)):
        group = [j for j in jobs if j[0]["split"] == split]
        assert len(group) == n
        for key, (lo, hi) in reach.BOUNDS.items():
            strata = [int(n*(vars(j[3])[key]-lo)/(hi-lo)) for j in group]
            assert sorted(strata) == list(range(n))
    for state, feed, *_ in jobs:
        p, v = feed.position, feed.velocity
        for _ in range(250):
            p, v = flight_step(p, v, .001)
        np.testing.assert_allclose([*p, *v, feed.release+.25],
                                   [reach.X_PLANE, *(state[k] for k in reach.ARRIVAL)], atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        list(reach.design(1, 31))


def test_disk_miss_and_swept_contact():
    face = Face(np.array([0., 0., 1.]), np.eye(3), np.array([0., 0., 2.]), np.zeros(3))
    assert disk_distance(np.array([.13, 0, 1.04]), face.center, face.normal) == pytest.approx(.05)
    for x, expected in ((.08, True), (.12, False)):
        shuttle = Shuttle(Feed(0., (x, 0., 1.001), (0., 0., -2.)))
        shuttle.advance(0., .001, face, face)
        assert bool(shuttle.hit) == expected
        if expected:
            assert shuttle.min_miss_m == 0 and shuttle.hit["center_speed_m_s"] == 2.
            np.testing.assert_array_equal(shuttle.hit["normal"], face.normal)
        else:
            assert shuttle.min_miss_m == pytest.approx(np.hypot(.02, .001))


def test_refinement_and_holdout_isolation():
    jobs = list(reach.design(42, 32))
    state, _, random, action, jitter = jobs[0]
    history = [dict(**state, **vars(swing), contact=success, legal_return=success,
                    min_miss_m=0 if success else .05, landing_error_m=1., recovered=True)
               for swing, success in ((random, False), (action, True))]
    assert reach.focused(state, history, np.zeros(4)) == action
    test = jobs[-1][0]
    for split in ("validation", "test"):
        history.append(dict(history[0], **dict(test, split=split), legal_return=True, contact=True))
    assert reach.focused(test, history, jitter) == action


def test_resume_and_compact_export(tmp_path, monkeypatch):
    out = tmp_path/"mock"
    monkeypatch.setattr(reach, "FrozenPolicy", object)
    calls = []

    def stub(output, mode, **kwargs):
        assert output is None and mode == "contact"
        if len(calls) == 3:
            calls.append("interrupted")
            raise InterruptedError
        calls.append(kwargs["feed"])
        return dict(hit=None, net=None, landing=None, fall=False, warnings=[], seconds=6.,
                    recovery_min_height_m=.78, recovery_max_tilt_deg=4., recovery_xy_excursion_m=.001,
                    min_miss_m=.1, legal_return=False, saturation_fraction=.03)

    monkeypatch.setattr(reach, "run", stub)
    with pytest.raises(InterruptedError):
        reach.execute(out, 12, 42)
    with (out/"progress.jsonl").open("ab") as journal:
        journal.write(b'{"trial":3')
    with pytest.raises(ValueError, match="Resume"):
        reach.execute(out, 12, 43, resume=True)
    summary = reach.execute(out, 12, 42, resume=True)
    assert len(calls) == 13 and summary["recovered"] == 12
    calls.remove("interrupted")
    for i in range(0, 12, 4):
        assert len(set(calls[i:i+4])) == 1
    assert summary == json.loads((out/"summary.json").read_text())
    with (out/"trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    with np.load(out/"trials.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["trial"], np.arange(12))
        assert np.isnan(data["clearance_m"]).all()
        assert data["method"].tolist() == list(reach.METHODS)*3
        for i in range(0, 12, 4):
            assert len(set(data["launch_y"][i:i+4])) == 1
    for plot in ("arrival.png", "position.png"):
        assert (out/plot).stat().st_size > 0
