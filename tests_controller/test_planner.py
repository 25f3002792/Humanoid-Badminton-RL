"""Causality, calibration and interception against independent Phase 3 traces."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from g1_badminton.demo import contact_feed
from g1_badminton.planner import (Envelope, Motion, NOMINAL, Trace, branch_time, feasible,
                                  forecast, intercept, plan, return_quality, score)
from g1_badminton.reference import Forehand, standing
from g1_badminton.shuttle import Shuttle

LIMITS = Envelope(2.48, 2.72, 2., 5.1, .032)


@pytest.fixture
def trace():
    archive = Path(__file__).resolve().parents[1]/"docs/validation/phase3"
    with np.load(archive/"reference.npz") as ref, np.load(archive/"actual.npz") as actual:
        return Trace.measured(Motion(2.4, NOMINAL), ref, actual,
                              dict(saturation_fraction=.0304, recovery_max_tilt_deg=4.29, recovered=True))


def test_flight_forecast_against_independent_ticks():
    observation = contact_feed("nominal")
    truth = Shuttle(observation)
    for i in range(250):
        truth.advance(observation.release+i*.001, .001)
    prediction = forecast(observation, .25)
    np.testing.assert_allclose(prediction[-1], [2.6, *truth.p, *truth.v], rtol=0, atol=1e-8)


def test_no_feed_specific_prefix():
    for now in (2.23, 2.35, 2.351, 2.47):
        branch = branch_time(now)
        assert branch >= now+.05-1e-10
        for action in (None, Forehand(80, .9, 1.1, 5)):
            motion = Motion(branch, action)
            for t in (0, now, branch):
                np.testing.assert_array_equal(motion(t)[0], NOMINAL(t)[0])
            for t in np.arange(branch, 5., .02):
                ref, pose = motion(t)
                np.testing.assert_array_equal(ref[8:], pose[7:])
            np.testing.assert_allclose(motion(5)[0], standing()[0], atol=1e-12)
    assert branch_time(2.471) is None


def test_holdout_results_cannot_change_limits():
    base = dict(split="exploration", fall=False, recovered=True, warnings="", contact=True,
                contact_s=2.6, racket_speed_m_s=4., saturation_fraction=.03)
    rows = [base, dict(base, recovered=False, contact_s=1.1), {"split":"validation"}, {"split":"test"}]
    assert Envelope.fit(rows) == Envelope.fit([base])
    with pytest.raises(ValueError):
        Envelope.fit(rows[1:])


def test_nominal_measured_delay_and_contact(trace):
    assert .020 < trace.lag < .026
    c = intercept(forecast(contact_feed("nominal")), trace)
    assert abs(c.time-2.599996) < .001
    assert return_quality(c)[0]
    assert feasible(c, LIMITS)
    assert not feasible(replace(c, speed=6.), LIMITS)
    for change in (dict(lag=.25), dict(recovered=False), dict(saturation=.04)):
        assert not feasible(replace(c, trace=replace(trace, **change)), LIMITS)
    assert score(c, LIMITS) > score(replace(c, radius=.09), LIMITS)
    assert score(c, LIMITS) > score(replace(c, outgoing=np.array([1., 0., -2.])), LIMITS)


def test_no_feasible_action_is_explicit(trace):
    for observation in (contact_feed("wide"), replace(contact_feed("nominal"), release=2.7)):
        result = plan(observation, [trace], LIMITS)
        assert result.status == "no_feasible_interception"
        assert result.candidate is None and result.motion.swing is None


def test_earliest_does_not_optimize_legal_return(trace, monkeypatch):
    obs = contact_feed("nominal")
    good = intercept(forecast(obs), trace)
    bad = replace(good, time=2.56, outgoing=np.array([1., 0., -2.]),
                  trace=replace(trace, motion=Motion(2.4, Forehand(-40))))
    monkeypatch.setattr("g1_badminton.planner.intercept", lambda _, t: good if t is trace else bad)
    assert plan(obs, [trace, bad.trace], LIMITS, "earliest").candidate is bad
    assert plan(obs, [trace, bad.trace], LIMITS, "scored").candidate is good


def test_loader_excludes_outcomes_and_rejects_overlap(tmp_path):
    from g1_badminton.interception import load_data

    (tmp_path/"config.json").write_text('{"grip_deg":96}')
    base = ("split,feed_id,launch_x,launch_y,launch_z,launch_vx,launch_vy,launch_vz,release_s,"
            "contact_s,racket_speed_m_s,saturation_fraction,fall,warnings,contact,recovered\n"
            "exploration,e,-1.4,-.8,.8,-2,0,1,2.35,2.6,4,.03,False,,True,True\n"
            "validation,v,-1.4,-.7,.8,-2,0,1,2.35,invalid,invalid,invalid,False,,True,True\n")
    table = tmp_path/"trials.csv"
    table.write_text(base)
    limits, feeds = load_data(tmp_path, "validation")
    assert limits == Envelope(2.6, 2.6, 4, 4, .03)
    assert list(feeds) == ["v"]
    table.write_text(base.replace("-.7", "-.8"))
    with pytest.raises(ValueError, match="overlapping"):
        load_data(tmp_path, "validation")
