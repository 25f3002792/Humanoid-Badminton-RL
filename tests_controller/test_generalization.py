"""Fresh scenario isolation, observational diagnostics and paired inference."""
import numpy as np
import pytest

from g1_badminton.generalization import fresh_feeds
from g1_badminton.generalization_report import analyze, paired, wilson
from g1_badminton.scene import Face
from g1_badminton.shuttle import Feed, Shuttle


def test_independent_design():
    feeds, states = fresh_feeds(3, 46, set())
    assert fresh_feeds(3, 46, set()) == (feeds, states)
    assert fresh_feeds(3, 47, set(feeds.values()))[0] != feeds
    with pytest.raises(ValueError, match="Repeated"):
        fresh_feeds(3, 46, set(feeds.values()))


def test_closest_is_incoming_and_uses_swept_event():
    face = Face(np.array([0., 0., 1.]), np.eye(3), np.zeros(3), np.zeros(3))
    for x in (.05, .12):
        shuttle = Shuttle(Feed(0., (x, 0., 1.003), (0., 0., -2.)))
        for i in range(8):
            shuttle.advance(i*.001, .001, face, face)
        np.testing.assert_array_equal(shuttle.closest["normal"], face.normal)
        if x < .1:
            assert shuttle.closest["time"] == shuttle.hit["time"]
            assert shuttle.min_miss_m == 0.
        else:
            assert shuttle.hit is None and shuttle.closest["time"] in (.001, .002)
            assert .02 <= shuttle.min_miss_m < .021


def test_statistics_and_pairing():
    np.testing.assert_allclose(wilson(5,10), [.23659,.76341], atol=1e-5)
    assert paired(set(range(6)),set(),6)["exact_mcnemar_p"] == .03125
    assert paired({1},{1},1)["exact_mcnemar_p"] == 1
    rows = [dict(feed_id=i, method=m, difficulty="outer", beyond_demo_p90=True,
                 abstain=False, fall=False, recovered=True, contact=ok, legal_return=ok)
            for m, wins in (("fixed",{1,2}),("cpu",{2,3})) for i in range(4) for ok in [i in wins]]
    s = analyze(rows)
    assert s["all_solved"] == [2] and s["none_solved"] == [0]
    assert s["methods"]["cpu"]["exclusive"] == [3]
    assert s["methods"]["cpu"]["conversion"] == 1
    with pytest.raises(ValueError, match="pairs"):
        analyze(rows[:-1])
