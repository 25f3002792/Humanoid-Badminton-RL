"""Small synthetic panels and CPU-only checks of Phase 5D.2A."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from g1_badminton import warp_clone_benchmark as benchmark
from g1_badminton import warp_cloning as bc
from g1_badminton.cloning import predict
from g1_badminton.shuttle import Feed


def write(path, rows):
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def test_streaming_experts(tmp_path):
    launches = {"train-0": Feed(2., (1., 2., 3.), (4., 5., 6.)),
                "validation-1": Feed(2., (7., 8., 9.), (4., 5., 6.))}
    feeds, candidates = [], []
    for key, feed in launches.items():
        metadata = dict(feed_id=key, split=key.split("-")[0],
                        observation=[feed.release, *feed.position, *feed.velocity])
        feeds.append(dict(**metadata, budget=2))
        hit = key == "train-0"
        for attempt in (0, 1):
            outcome = dict(valid=True, finite=True, truncated=False, contact=hit, fall=False,
                           legal_return=hit, recovered=True, landing_error_m=.6-attempt*.2 if hit else None)
            candidates.append(dict(**metadata, method="hybrid", attempt=attempt, action=[attempt]*6,
                                   success=hit, reward=12., outcome=outcome))
    write(tmp_path/"feeds.jsonl", feeds)
    write(tmp_path/"candidates.jsonl", candidates)
    write(tmp_path/"experts.jsonl", [candidates[1]])

    def read():
        return bc.read_panel(tmp_path, launches, 2, {"train": (1, 1, 2), "validation": (1, 0, 0)})

    panel, labels = read()
    assert labels == {"train": {"train-0": [1]*6}, "validation": {}}
    assert list(panel["validation"]) == ["validation-1"]
    write(tmp_path/"experts.jsonl", [candidates[0]])
    with pytest.raises(ValueError, match="expert"):
        read()
    for change in [dict(action=[1.01]*6), dict(reward=float("nan")), dict(split="validation"),
                   dict(attempt=0), dict(success=False)]:
        write(tmp_path/"candidates.jsonl", [candidates[0], dict(candidates[1], **change), *candidates[2:]])
        with pytest.raises(ValueError):
            read()
    write(tmp_path/"candidates.jsonl", candidates[:-1])
    with pytest.raises(ValueError, match="Missing candidates"):
        read()


def test_seed_normalization_and_best_checkpoint(tmp_path):
    rng = np.random.default_rng(31)
    x = rng.normal(size=(9, 7)).astype(np.float32)
    y = rng.uniform(-1, 1, (9, 6)).astype(np.float32)
    data = x, y, x[:2]+10, y[:2]
    settings = dict(hidden=[8, 5], seed=42, batch=4, lr=.001, weight_decay=.0001, epochs=2, patience=1)
    first, metrics = bc.train(tmp_path/"first", "cpu", data, settings)
    second, _ = bc.train(tmp_path/"second", "cpu", data, settings)
    state = torch.load(tmp_path/"first/best.pt", weights_only=True)
    np.testing.assert_array_equal(state["mean"].numpy(), x.mean(0))
    np.testing.assert_array_equal(state["scale"].numpy(), x.std(0))
    assert metrics["best_loss"] == min(r["validation_mse"] for r in
        json.loads((tmp_path/"first/metrics.json").read_text())["history"])
    model = bc.network(settings["hidden"])
    model.load_state_dict(state["best"])
    expected = predict(model, "cpu", x, *first[1:])
    assert expected.shape == (9, 6) and np.max(abs(expected)) <= 1
    for trained, mean, scale in (first, second):
        np.testing.assert_array_equal(predict(trained, "cpu", x, mean, scale), expected)


def test_paired_validation_and_padding(tmp_path, monkeypatch):
    feeds = {f"validation-{i}": Feed(2., (i, 0., 0.), (0., 0., 0.)) for i in range(2)}
    monkeypatch.setattr(benchmark, "planner_action", lambda obs, bank: None)
    monkeypatch.setattr(benchmark, "bc_action", lambda obs, policy: np.zeros(6))
    calls = []

    def step(actions, *, abstain=None):
        assert actions.shape == (5, 6)
        if abstain is not None:
            assert np.flatnonzero(abstain).tolist() == [3 if len(calls) == 1 else 4]
        info = dict(valid=torch.ones(5, dtype=torch.bool), truncated=torch.zeros(5, dtype=torch.bool),
                    legal_return=torch.zeros(5, dtype=torch.bool), contact=torch.ones(5, dtype=torch.bool),
                    recovered=torch.ones(5, dtype=torch.bool), landing_error_m=torch.full((5,), torch.inf))
        return None, torch.ones(5), None, None, info

    env = SimpleNamespace(nworld=5, reset=lambda options: calls.append(options["feed"]), step=step)
    model = bc.network(), np.zeros(7, np.float32), np.ones(7, np.float32)
    training = np.zeros((1, 7)), np.ones((1, 6))
    jobs = benchmark.decisions(feeds, training, {"cpu": model}, None, None, 5)
    report = benchmark.compare(env, jobs, tmp_path)
    assert len(calls) == 3
    assert set(report) == {"fixed", "random", "nearest", "planner", "bc4", "bc6_cpu"}
    assert report["planner"]["withdrawals"] == 2
    for stats in report.values():
        assert stats["feeds"] == stats["contact"] == stats["recovered"] == 2
        assert stats["mean_landing_error_m"] is None
        assert stats["legal_return"] == 0
