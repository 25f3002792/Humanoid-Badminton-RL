"""CPU checks of development isolation, frozen policy loading and paired evaluation."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from g1_badminton import warp_clone_benchmark as bc
from g1_badminton import warp_generalization as fresh
from g1_badminton.cloning import features


def test_manifest_replay_and_exclusions():
    manifest = fresh.generate(3, 30, set())
    assert manifest == fresh.generate(3, 30, set())
    feeds = fresh.load_manifest(json.loads(fresh.encode(manifest)), set())
    assert all(fresh.split_of(f) == "validation" for f in feeds.values())
    blocked = {tuple(features(next(iter(feeds.values()))))}
    with pytest.raises(ValueError, match="overlapping"):
        fresh.load_manifest(manifest, blocked)
    new = fresh.load_manifest(fresh.generate(3, 30, blocked), blocked)
    assert not blocked.intersection(tuple(features(f)) for f in new.values())
    manifest["feeds"].append(manifest["feeds"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        fresh.load_manifest(manifest, set())
    with pytest.raises(ValueError, match="development"):
        fresh.load_manifest(dict(manifest, split="reserved"), set())


def test_normalization_and_split_metadata(tmp_path):
    x = np.arange(21, dtype=np.float32).reshape(3, 7)
    labels = {"train": {"a": []}, "validation": {"b": []}}
    settings = dict(hidden=[5], panel="dev", features=list(fresh.FEATURES), train_ids=["a"], validation_ids=["b"])
    meta = dict(settings=settings, search=dict(checkpoint=fresh.CHECKPOINT_SHA256))
    state = dict(settings=settings, best=fresh.network([5]).state_dict(), mean=torch.tensor(x.mean(0)),
                 scale=torch.tensor(x.std(0)))
    path = tmp_path/"best.pt"
    torch.save(state, path)
    model, _, _ = fresh.load_bc6(path, meta, "cpu", settings, labels, x)
    assert not model.training
    with pytest.raises(ValueError, match="normalization"):
        fresh.load_bc6(path, meta, "cpu", settings, labels, x+1)
    with pytest.raises(ValueError, match="split"):
        fresh.load_bc6(path, meta, "cpu", settings, dict(labels, validation={}), x)


def test_one_attempt_and_paired_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "planner_action", lambda obs, bank: None)
    monkeypatch.setattr(bc, "bc_action", lambda obs, previous: np.zeros(6))
    manifest = fresh.generate(2, 33, set())
    feeds = fresh.load_manifest(manifest, set())
    regions = {r["feed_id"]: r["region"] for r in manifest["feeds"]}
    policy = fresh.network(), np.zeros(7, np.float32), np.ones(7, np.float32)
    training = np.zeros((2, 7)), np.ones((2, 6))
    jobs = list(fresh.check_actions(bc.decisions(feeds, training, {"cpu": policy}, None, None,
                                                 33, fresh=True), regions))
    assert len(jobs) == 14
    for _, row in jobs:
        if row["method"] == "random4":
            assert row["action"][4:] == [0., 0.]
        if row["method"] == "random6":
            assert row["action"][4:] != [0., 0.]
    jobs[0][1]["action"][0] = 1.01
    calls = []

    def step(actions, **kwargs):
        calls.append(len(actions))
        assert np.max(abs(actions)) <= 1
        flags = torch.ones(4, dtype=torch.bool)
        info = dict(finite=flags, valid=flags, truncated=~flags, warnings=torch.zeros(4),
                    recovered=flags, contact=~flags, legal_return=~flags, min_miss_m=torch.full((4,), .25))
        reward = torch.ones(4)
        if len(calls) == 1:
            reward[0] = torch.nan
        return None, reward, None, None, info

    env = SimpleNamespace(nworld=4, reset=lambda options: None, step=step)
    grouped = bc.compare(env, fresh.check_actions(jobs, regions), tmp_path, fresh=True)
    summary = fresh.report(grouped, regions)
    assert summary["attempts"] == len(list(fresh.records(tmp_path/"rollouts.jsonl"))) == 14
    assert summary["methods"]["fixed"]["action_violations"] == 1
    assert sum(s["numerical_failures"] for s in summary["methods"].values()) == 1
    assert summary["bc6_vs"]["fixed"]["complete_pairs"] == 1
    assert summary["methods"]["bc6"]["miss_distance_m"]["p50"] == .25
    assert len(calls) == 4
    fresh.encode(summary)
    grouped["bc4"].pop()
    with pytest.raises(ValueError, match="attempts"):
        fresh.report(grouped, regions)
