"""Phase 5B event gates, split membership and progression."""
from dataclasses import replace

import numpy as np
import pytest

from g1_badminton.curriculum import Advancement, Curriculum, STAGES, split_of
from g1_badminton.demo import contact_feed
from g1_badminton.env import ForehandEnv
from g1_badminton.rewards import ShapedReward, SparseReward
from twist_baseline.controller import FrozenPolicy


HIT = dict(contact=True, contact_s=2.6, contact_x_m=-1.9, net_s=3.1, net_clear=True,
           legal_return=True, landing_region="opponent", min_miss_m=0., recovered=True,
           truncated=False, fall=False, abstained=False, stroke_slip_m_s=0., saturation_fraction=0.)
MISS = dict(HIT, contact=False, contact_s=None, contact_x_m=None, net_s=None, net_clear=False,
            legal_return=False, landing_region="own", min_miss_m=.02)


def test_event_order_and_caps():
    score = ShapedReward()
    out = dict(HIT, legal_return=False, landing_region="out")
    fault = dict(out, net_clear=False)
    assert score(HIT) == 16
    assert score(dict(HIT, recovered=False)) == 15
    assert score(out) == 5
    assert score(fault) == 2  # one fault even with both flags
    assert score(dict(HIT, fall=True, recovered=False)) == -5
    assert score(MISS) == pytest.approx(.4)
    assert score(dict(MISS, min_miss_m=None)) == 0
    assert score(dict(MISS, min_miss_m=0.)) == .5
    assert score(dict(MISS, min_miss_m=50.)) == 0
    assert score(dict(MISS, truncated=True)) == 0
    assert score(dict(MISS, fall=True)) == -20
    assert score(dict(HIT, abstained=True)) == 0
    assert score(dict(MISS, abstained=True)) == 0
    assert score(dict(HIT, net_s=2.4)) == 3
    assert score(dict(HIT, contact_x_m=.1)) == 0
    assert score(dict(HIT, stroke_slip_m_s=1e6, saturation_fraction=1.)) == pytest.approx(15.8)
    assert score.components(HIT)["near_miss"] == 0
    assert score.components(dict(MISS, net_clear=True, net_s=3.))["clearance"] == 0
    sparse = SparseReward()
    assert sparse(HIT) == 1 and sparse(out) == 0
    assert sparse(dict(HIT, abstained=True)) == 0
    with pytest.raises(ValueError):
        ShapedReward(slip_cap=2.)


@pytest.mark.parametrize("stage", STAGES)
def test_split_streams_and_fixed_validation(stage):
    c = Curriculum(start=stage)
    feed = c.sample(np.random.default_rng(10))
    assert feed == c.sample(np.random.default_rng(10))
    assert split_of(feed) == "train"
    if stage == "nominal":
        assert feed == contact_feed("nominal")
    validation = c.validation_feed(stage, 0)
    assert split_of(validation) == "validation" and validation != feed
    altered = Curriculum(ranges={"central":{"y_m":(-.75, -.74)}})
    assert validation == altered.validation_feed(stage, 0)
    with pytest.raises(ValueError):
        c.record_validation(stage, 0, feed, HIT)


def test_window_advances_once_on_distinct_complete_validation():
    rule = Advancement(window=2, minimum=2, legal_rates=(1.,)*4, min_recovery=1., max_fall=0.)
    c = Curriculum(rule=rule)
    def record(i, info):
        return c.record_validation("nominal", i, c.validation_feed("nominal", i), info)
    with pytest.raises(ValueError):
        record(0, dict(HIT, truncated=True))
    assert not record(0, HIT) and not record(0, HIT) and c.rates["n"] == 1
    assert not record(1, dict(HIT, recovered=False))
    assert not record(2, dict(HIT, fall=True))
    assert not record(3, dict(HIT, abstained=True))
    assert not record(4, HIT)
    assert record(5, HIT)
    assert c.stage == "central" and c.rates["n"] == 0
    with pytest.raises(ValueError):
        record(6, HIT)
    with pytest.raises(ValueError):
        replace(rule, minimum=3)
    full = Curriculum(start="full", rule=replace(rule, minimum=1))
    assert not full.record_validation("full", 0, full.validation_feed("full", 0), HIT)


def test_live_modes_preserve_physics_and_termination():
    weights = FrozenPolicy()
    results = []
    for mode in ("sparse", "shaped"):
        c = Curriculum()
        with ForehandEnv(reward=mode, curriculum=c, weights=weights) as env:
            obs, reset_info = env.reset(seed=11)
            assert obs.shape == (7,) and not reset_info
            _, reward, done, truncated, info = env.step(np.zeros(6))
            assert done and not truncated and info["legal_return"] and info["recovered"]
            assert reward == sum(info.pop("reward_components").values())
            assert reward == 1 if mode == "sparse" else 15.8 <= reward <= 16
            results.append(info)
            assert c.rates["n"] == 0
            with pytest.raises(ValueError):
                env.reset(options={"feed":contact_feed("nominal")})
    assert results[0] == results[1]
    with ForehandEnv(reward="shaped", weights=weights, max_seconds=2.5) as env:
        env.reset(options={"feed":contact_feed("nominal")})
        _, reward, done, truncated, info = env.step(np.zeros(6))
        assert truncated and not done and reward <= 0
        assert info["reward_components"]["near_miss"] == info["reward_components"]["recovery"] == 0
