"""Supervised labels, bounded decoding, train-only statistics and deterministic restart."""
import numpy as np
import pytest
import torch

from g1_badminton import cloning as bc
from g1_badminton.reference import Forehand


def test_feed_selection_never_averages_or_labels_failures():
    obs = dict(time_s=2.35, position=[-1, -.7, .9], velocity=[-2, 0, 1])
    def row(key, roll, error, ok):
        return dict(feed_id=key, observation=obs, action=vars(Forehand(wrist_roll_deg=roll)),
                    success=ok, method="adaptive", attempt=0,
                    outcome=dict(landing_error_m=error, clearance_m=.1, saturation_fraction=.03,
                                 recovery_xy_excursion_m=.002))
    rows = [row("a", -10, 1., True), row("a", 10, .5, True), row("b", 2, .1, False)]
    feeds, targets = bc.select(rows)
    assert len(feeds) == 2 and targets == {"a": Forehand(wrist_roll_deg=10)}
    assert bc.select(reversed(rows)) == (feeds, targets)
    assert bc.features(feeds["a"]).shape == (7,)
    rows.append(dict(rows[0], observation=dict(obs, time_s=2.4)))
    with pytest.raises(ValueError):
        bc.select(rows)


def test_bounded_output_and_nearest():
    assert bc.decode([-2, 2, -2, 2]) == Forehand(-120, 1.15, .85, 10)
    assert bc.decode(bc.encode(Forehand())) == Forehand()
    x = np.array([[0., 1.], [3., 0.]])
    assert bc.nearest(np.zeros(2), x, ["a", "b"], np.array([10., 1.])) == "b"
    assert [m.out_features for m in bc.network() if isinstance(m, torch.nn.Linear)] == [32, 32, 4]


def test_train_only_normalization_and_resume(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    x = rng.random((7, 7), dtype=np.float32)
    y = rng.random((7, 4), dtype=np.float32)
    data = x, y, x+20, y
    settings = dict(seed=2, epochs=10, patience=10, lr=.003)
    full, mean, std = bc.train(tmp_path/"full", "cpu", data, settings)
    np.testing.assert_array_equal(mean, x.mean(0))
    np.testing.assert_array_equal(std, x.std(0))
    save = bc.save
    def interrupt(path, state):
        save(path, state)
        raise InterruptedError
    monkeypatch.setattr(bc, "save", interrupt)
    with pytest.raises(InterruptedError):
        bc.train(tmp_path/"partial", "cpu", data, settings)
    monkeypatch.setattr(bc, "save", save)
    resumed, _, _ = bc.train(tmp_path/"partial", "cpu", data, settings, resume=True)
    for a, b in zip(full.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        bc.train(tmp_path/"partial", "cpu", data, dict(settings, seed=3), resume=True)
