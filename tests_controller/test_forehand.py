"""Phase 4A reference invariants and loaded recovery."""
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from g1_badminton.experiment import run
from g1_badminton.reference import Forehand, forehand, standing
from g1_badminton.scene import Grip, make_model


def test_phase3_reference():
    archive = Path(__file__).resolve().parents[1]/"docs/validation/phase3/reference.npz"
    with np.load(archive) as saved:
        np.testing.assert_array_equal([forehand(t)[0] for t in saved["time"]], saved["reference"])


@pytest.mark.parametrize("field,limit", [
    ("timing_offset_ms", (-120, 120)), ("duration_multiplier", (.85, 1.15)),
    ("amplitude", (.85, 1.15)), ("wrist_roll_deg", (-10, 10)),
])
def test_invalid(field, limit):
    for value in (limit[0]-.001, limit[1]+.001, np.nan, np.inf, None, True, "1"):
        with pytest.raises(ValueError, match=field):
            Forehand(**{field: value})


def test_corners():
    limits = make_model(Grip.rolled(96)).jnt_range[1:]
    stand = standing()[0]
    for offset, duration, amp, wrist in product((-120, 120), (.85, 1.15), (.85, 1.15), (-10, 10)):
        swing = Forehand(offset, duration, amp, wrist)
        np.testing.assert_array_equal(swing(0)[0], stand)
        np.testing.assert_array_equal(swing(5)[0], stand)
        for t in swing.times[1:-1]:
            ref, pose = swing(t)
            np.testing.assert_array_equal(ref[:20], stand[:20])
            np.testing.assert_array_equal(ref[8:], pose[7:])
            # Each segment is a convex blend of these endpoints.
            assert np.all((limits[:,0] < pose[7:]) & (pose[7:] < limits[:,1]))
            for h in (-1e-5, 1e-5):
                velocity = (swing(t+h)[0]-ref)/h
                np.testing.assert_allclose(velocity, 0, atol=3e-8)
        for t in (2.4, 2.60, 2.8):
            shifted = 2.60 + offset/1000 + (t-2.60)*duration
            expected = stand + amp*(forehand(t)[0]-stand)
            expected[32] += np.deg2rad(wrist)
            np.testing.assert_allclose(swing(shifted)[0], expected, atol=1e-14)


def test_fast_loaded_recovery(tmp_path):
    result = run(tmp_path/"fast", "swing", timing_offset_ms=120, duration_multiplier=.85,
                 amplitude=1.15, wrist_roll_deg=10)
    np.testing.assert_array_equal(result["grip"]["quat"], Grip.rolled(96).quat)
    assert not result["fall"] and not result["warnings"]
    assert result["peak_face_speed_m_s"] > 4.5
    assert result["max_tilt_deg"] < 8
    assert result["recovery_max_tilt_deg"] < 5
    assert result["recovery_min_height_m"] > .77
    assert result["recovery_xy_excursion_m"] < .005
