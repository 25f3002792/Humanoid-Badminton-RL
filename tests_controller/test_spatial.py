"""Physical constraints, causal prefix and matched search inputs."""
from itertools import product

import numpy as np
import pytest

from g1_badminton.planner import BRANCHES, Motion
from g1_badminton.reference import BOUNDS, Forehand, standing
from g1_badminton.scene import Grip, make_model
from g1_badminton.spatial import JOINTS, SpatialForehand, mapping
from g1_badminton.spatial_search import design


def test_zero_and_shared_prefix():
    for base in (Forehand(), Forehand(120, .85, 1.15, -10)):
        for branch in BRANCHES:
            original = Motion(branch, base)
            same = Motion(branch, SpatialForehand(base))
            changed = Motion(branch, SpatialForehand(base, .025, -.03))
            for t in np.arange(301)*.02:
                for x, y in zip(original(t), same(t)):
                    np.testing.assert_array_equal(x, y)
                if t <= branch:
                    np.testing.assert_array_equal(original(t)[0], changed(t)[0])
            np.testing.assert_array_equal(changed(5)[0], standing()[0])


@pytest.mark.parametrize("dy,dz", [(.051,0), (0,-.061), (.05,.06), (np.nan,0), (0,np.inf), (False,0)])
def test_invalid_adjustment(dy, dz):
    with pytest.raises(ValueError):
        SpatialForehand(Forehand(), dy, dz)


def test_joint_limits_and_continuity():
    limits = make_model(Grip.rolled(96)).jnt_range[1:]
    for values in product(*BOUNDS.values()):
        base = Forehand(*values)
        for dy, dz in ((.05,0), (-.05,0), (0,.06), (0,-.06)):
            swing = SpatialForehand(base, dy, dz)
            # Segment endpoints bound all quintic blends and the causal crossfade.
            for t in base.times[1:-1]:
                ref, pose = swing(t)
                assert ref.shape == (33,)
                np.testing.assert_array_equal(ref[8:], pose[7:])
                np.testing.assert_array_equal(ref[:20], standing()[0][:20])
                assert ((limits[:,0] < pose[7:]) & (pose[7:] < limits[:,1])).all()
                for h in (-1e-5,1e-5):
                    np.testing.assert_allclose((swing(t+h)[0]-ref)/h, 0, atol=5e-8)
            delta = swing(2.6)[0]-base(2.6)[0]
            np.testing.assert_allclose(delta[8+JOINTS], mapping()@[dy,dz], atol=1e-12)
    assert mapping(False)[0,0] == 0 and abs(mapping()[0,0]) > 1


def test_equal_budgets_and_fresh_feeds():
    jobs = list(design(48, 3, 3))
    assert len(jobs) == 18 and len({feed for _,(feed, _) in jobs}) == 3
    for (a,(fa,ma)), (b,(fb,mb)) in zip(jobs[::2], jobs[1::2]):
        assert fa == fb and ma.branch == mb.branch
        assert a["method"] == "original" and b["method"] == "expanded"
        assert ma.swing == mb.swing.base
        assert a["attempt"] == b["attempt"]
        if not a["attempt"]:
            np.testing.assert_array_equal(ma(2.6)[0], mb(2.6)[0])
