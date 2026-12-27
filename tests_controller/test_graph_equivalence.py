"""CPU checks for the paired decision rules, independent of the CUDA rollout."""
import numpy as np
import pytest

pytest.importorskip("mujoco_warp")

from g1_badminton.graph_equivalence import MARGINS, comparison


def test_uncertainty_and_safety_gates():
    blocks = np.zeros((60, 4, 2, len(MARGINS)+2))
    assert comparison(blocks[:1], False)["status"] == "inconclusive"
    assert comparison(blocks[:58], False)["status"] == "inconclusive"
    assert comparison(blocks, True)["status"] == "inconclusive"
    assert comparison(blocks, False)["status"] == "equivalent"
    blocks[0, 3, 1, -1] = 1
    result = comparison(blocks, False)
    assert result["status"] == "failed"
    assert result["events"]["recovery_failures"]["treatment_repeat"] == 1


def test_paired_effect_and_reset_excess():
    blocks = np.zeros((60, 4, 2, len(MARGINS)+2))
    key, margin = next(iter(MARGINS.items()))
    blocks[:, 1, :, 0] = -2*margin
    blocks[:, 2, :, 0] = 2*margin
    assert comparison(blocks, False)["status"] == "failed"
    result = comparison(blocks, False, reset=True)
    assert result["status"] == "equivalent"
    assert result["metrics"][key][2:5] == [0., [0., 0.], pytest.approx(2*margin)]
    blocks[::2, 2, :, 0] = 0.
    assert comparison(blocks, False)["status"] == "inconclusive"
