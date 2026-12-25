"""Dataset partitioning and restart checks without additional robot episodes."""
import json

import numpy as np
import pytest

from g1_badminton import demonstrations as demo
from g1_badminton.reference import Forehand


def test_feed_design():
    jobs = demo.scenarios(43, 5)
    assert jobs == demo.scenarios(43, 5)
    assert jobs != demo.scenarios(44, 5)
    assert {split for split, _, _ in jobs} == {"train", "validation"}
    assert len({feed for _, _, feed in jobs}) == 5
    with pytest.raises(ValueError):
        demo.scenarios(0, 1)


def test_prefix_observation():
    feed = demo.scenarios(43, 2)[0][2]
    poses = np.array([[1]*32, [2]*32])
    times = np.array([feed.release-.01, feed.release+.01])
    bank = ([], None, times, poses, "")
    observation, prior = demo.observe(feed, bank)
    poses[-1] = 99
    assert (observation, prior) == demo.observe(feed, bank)
    assert observation["qpos"] == [1]*32
    assert prior == Forehand()
    assert "outcome" not in observation


def test_resume_is_identical_and_failures_are_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "FrozenPolicy", object)
    monkeypatch.setattr(demo, "calibration", lambda _: ([], None, [2.], np.zeros((1,32)), "mock"))
    calls = []

    def simulate(feed, motion, weights):
        calls.append(feed)
        if len(calls) == 3:
            raise InterruptedError
        success = motion.swing == Forehand()
        return dict(recovered=True, legal_return=success, contact=success,
                    min_miss_m=0 if success else .1, landing_error_m=1.)

    monkeypatch.setattr(demo, "rollout", simulate)
    out = tmp_path/"partial"
    with pytest.raises(InterruptedError):
        demo.generate(out, None, 43, 2, 3)
    with pytest.raises(ValueError, match="Resume"):
        demo.generate(out, None, 44, 2, 3, resume=True)
    summary = demo.generate(out, None, 43, 2, 3, resume=True)
    assert len(calls) == 13
    assert summary["train"]["adaptive"]["successes"] == 1
    assert summary["validation"]["random"]["successes"] == 0
    other = tmp_path/"full"
    demo.generate(other, None, 43, 2, 3)
    assert (out/"checksums.json").read_bytes() == (other/"checksums.json").read_bytes()
    rows = [json.loads(line) for line in (out/"train_failure.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and all(not row["success"] for row in rows)
    (out/"train_failure.jsonl").write_text("")
    with pytest.raises(ValueError, match="checksum"):
        demo.verify(out)
    journal = out/"progress.jsonl"
    journal.write_text(journal.read_text().replace('"success":true', '"success":false', 1))
    with pytest.raises(ValueError, match="checkpoint"):
        demo.generate(out, None, 43, 2, 3, resume=True)
