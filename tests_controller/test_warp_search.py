"""Exercise batched search scheduling without advancing robot physics."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from g1_badminton import warp_search as search


def score(row, first, kind="miss"):
    success = row["attempt"]+1 == first
    outcome = dict(recovered=True, contact=success or kind == "contact", legal_return=success,
                   min_miss_m=.02 if kind == "near" else .3, landing_error_m=None)
    row.update(outcome=outcome, success=success, reward=float(success))


def rollout(first=None, limit=256, kind="miss", seed=18):
    _, feed = search.panel(18, 2)[0]
    obs = [feed.release, *feed.position, *feed.velocity]
    stream = search.adaptive(feed, obs, seed, 0, limit, None, None)
    rows = []
    batch = next(stream)
    while True:
        for row in batch:
            score(row, first, kind)
        rows.extend(batch)
        try:
            batch = stream.send(batch)
        except StopIteration:
            return rows


@pytest.mark.parametrize("first,limit,count", [
    (1, 256, 32), (16, 256, 32), (17, 256, 48), (64, 256, 80),
    (65, 256, 96), (81, 90, 90), (None, 71, 71), (None, 256, 256)])
def test_budgets(first, limit, count):
    rows = rollout(first, limit)
    assert len(rows) == count
    assert [r["attempt"] for r in rows] == list(range(count))
    metrics = search.feed_metrics({}, "adaptive", rows, limit)
    assert metrics["budget"] == count and metrics["first_success"] == first
    if first and count % 16 == 0:
        assert all(r["source"] == "cem" for r in rows[-16:])


@pytest.mark.parametrize("kind,source", [
    ("near", "timing_spatial"), ("contact", "amplitude_wrist"), ("miss", "uniform")])
def test_proposals(kind, source):
    rows = rollout(limit=80, kind=kind)
    assert rows == rollout(limit=80, kind=kind)
    assert rows != rollout(limit=80, kind=kind, seed=19)
    assert rows[64]["source"] == source
    assert any("forecast" in r["source"] for r in rows[:16])
    actions = np.array([r["action"] for r in rows])
    assert actions.shape == (80, 6) and np.all(np.abs(actions) <= 1)


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(search, "WarpForehandEnv", lambda n, **kw: SimpleNamespace(nworld=n, close=lambda: None))
    monkeypatch.setattr(search.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(search.torch.cuda, "mem_get_info", lambda: (1, 2))
    monkeypatch.setattr(search.torch.cuda, "max_memory_allocated", lambda: 0)


def test_resume_paired(tmp_path, monkeypatch, fake_cuda):
    args = SimpleNamespace(mode="paired", max_budget=67, feeds=3, batch=16, stages=[4, 2, 2],
                           seed=20, output=tmp_path/"paired", resume=False, calibration=None, policy=None)
    jobs = search.panel(args.seed, args.feeds)
    seen = []

    def evaluate(env, tasks):
        for feed, row in tasks:
            seen.append(feed)
            score(row, 1 if feed == jobs[0][1] else None)

    monkeypatch.setattr(search, "evaluate", evaluate)
    result = search.run(args)
    assert result["candidates"] == 32+67*2+8*3 == len(seen)
    original = (args.output/"candidates.jsonl").read_bytes()
    paired = [json.loads(line) for line in (args.output/"feeds.jsonl").read_text().splitlines()]
    for a, b in zip(paired[::2], paired[1::2], strict=True):
        assert a["observation"] == b["observation"] and a["split"] == b["split"]
    journal = args.output/"progress.jsonl"
    journal.write_bytes(journal.read_bytes().splitlines()[0]+b"\n{")
    seen.clear()
    args.resume = True
    search.run(args)
    assert set(seen) == {jobs[-1][1]} and len(seen) == 75
    assert (args.output/"candidates.jsonl").read_bytes() == original
    args.max_budget += 1
    with pytest.raises(ValueError, match="Resume"):
        search.run(args)


def test_hybrid_only(tmp_path, monkeypatch, fake_cuda):
    output = tmp_path/"hybrid"
    args = SimpleNamespace(mode="hybrid", max_budget=256, feeds=3, batch=128, stages=[64, 32, 32],
                           seed=33, output=output, resume=False, calibration=None, policy=None)
    jobs = search.panel(args.seed, args.feeds)
    seen = []

    def evaluate(env, tasks):
        for feed, row in tasks:
            seen.append(feed)
            score(row, 2 if feed == jobs[0][1] else None)

    monkeypatch.setattr(search, "evaluate", evaluate)
    summary = search.run(args)
    assert list(summary["methods"]) == ["hybrid"]
    stats = summary["methods"]["hybrid"]
    assert stats["solved"] == 1 and stats["coverage"] == 1/3
    assert stats["mean_expert_reward"] == 1
    assert summary["candidates"] == len(seen) == 3*128
    assert summary["batches"] == 6
    assert json.loads((output/"config.json").read_text())["methods"] == ["hybrid"]
    for name, count in (("successes", 1), ("experts", 1), ("feeds", 3)):
        assert len((output/f"{name}.jsonl").read_text().splitlines()) == count
    candidates = (output/"candidates.jsonl").read_bytes()
    rows = [json.loads(line) for line in candidates.splitlines()]
    assert all(r["method"] == "hybrid" for r in rows)
    for i in range(3):
        assert [r["stage"] for r in rows[i*128:(i+1)*128]] == [0]*64+[1]*32+[2]*32

    journal = output/"progress.jsonl"
    journal.write_bytes(journal.read_bytes().splitlines()[0]+b"\n{")
    seen.clear()
    args.resume = True
    for changes in (dict(mode="paired"), dict(stages=[32, 64, 32]), dict(seed=34), dict(batch=64)):
        with pytest.raises(ValueError, match="Resume"):
            search.run(SimpleNamespace(**(vars(args) | changes)))
    assert not seen
    search.run(args)
    assert seen == [jobs[-1][1]]*128
    assert (output/"candidates.jsonl").read_bytes() == candidates

    args.mode = "original"
    args.resume = False
    args.output = tmp_path/"original"
    search.run(args)
    original = [json.loads(line) for line in (args.output/"candidates.jsonl").read_text().splitlines()]
    assert rows == [r for r in original if r["method"] == "hybrid"]
