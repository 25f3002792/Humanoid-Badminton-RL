"""Small replay and aggregation checks for the optional Warp environment."""
import numpy as np
import pytest
import torch

pytest.importorskip("mujoco_warp")

from g1_badminton.warp_diagnostics import diagnose, progression, statistics


def test_peak_per_world_and_crossing():
    values = np.zeros((3, 4, 31))
    values[0, 0, 0] = 1
    values[1, 2, -1] = 4
    values[2, 1, 1] = 2
    stats = statistics(values)
    assert stats["per_world"] == [1, 2, 4, 0]
    assert stats["worst_world"] == 2
    assert stats["median"] == 1.5
    assert stats["p95"] == pytest.approx(3.7)
    assert stats["p99"] == pytest.approx(3.94)
    rows = [dict(contacts=[0, 1, i, 0]) for i in range(3)]
    detail = progression(dict(qvel=values), rows, rows, 2, dict(qvel=1))
    assert detail["first_significant_step"] == 2
    assert detail["qvel"]["affected"] == ["right_wrist_roll_joint"]
    assert detail["warp_contacts"] == [0, 1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_matched_replay():
    with torch.cuda.stream(torch.cuda.Stream()):
        report = diagnose(2, 3, 0, dict(qpos=1e-4, qvel=1e-3))
    assert report["same_initial_state"]
    assert report["replay"]["source_world"] == report["randomized"]["worst_world"]
    assert not any(report["batch_effect_above_threshold"].values())
    for case in [report["randomized"], *report["matched"].values()]:
        assert all(case["checks"].values())
    for case in [report["replay"], report["matched"]["2"]]:
        for backend in ("cpu", "gpu"):
            delta = case["batch_minus_single_abs"][backend]
            assert delta["contact_mismatches"] == 0
            assert delta["qvel"] == delta["qpos"] == [0.] * 3
