import numpy as np
import pytest
import torch

from g1_badminton.warp_motion import compare, samples, sources, summarize
from g1_badminton.reference import Forehand
from twist_baseline.controller import BODY


def test_motion_reset_and_first_command():
    source, = sources("motion", 1)
    initial, refs, poses = samples(source, True, 2)
    np.testing.assert_array_equal(initial[:2], [-3, 0])
    np.testing.assert_array_equal(initial[2:], source(0)[1][2:].astype(np.float32))
    for i, t in enumerate((.02, .04)):
        np.testing.assert_array_equal(refs[i], source(t)[0].astype(np.float32))
        np.testing.assert_array_equal(poses[i, 2:], source(t)[1][2:])


def test_distinct_coherent_swings():
    programs = sources("heterogeneous", 4)
    commands = []
    for source in programs:
        initial, refs, poses = samples(source, False, 130)
        np.testing.assert_array_equal(initial[:2], [-2, 0])
        np.testing.assert_array_equal(refs[:, 8:], poses[:, 7:].astype(np.float32))
        assert not np.allclose(refs[-1, 8:][BODY], source.base(2.6)[0][8:][BODY])
        commands.append(refs[-1])
    assert len(np.unique(commands, axis=0)) == 4
    assert len(set(row[32] for row in commands)) == 4
    with pytest.raises(ValueError):
        sources("heterogeneous", 1)


def test_rotation_slip_and_recovery_window():
    _, refs, poses = samples(Forehand(), False, 300)
    actual = np.zeros((300, 15))
    actual[:, 3:12] = np.eye(3).ravel()
    desired = actual.copy()
    actual[:, 3:12] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    actual[:, 0] = .1
    actual[:, 12:] = [3, 4, 0]

    def measure(n):
        return summarize(poses[:n], refs[:n], actual[:n], desired[:n],
                         np.tile([.2, .3], (n, 1)), np.ones(n), [], True)

    assert measure(299)["recovered"] is None
    result = measure(300)
    assert result["recovered"] and not result["fall"]
    assert result["face_orientation_rmse_deg"] == pytest.approx(90)
    assert result["face_center_rmse_m"] == pytest.approx(.1)
    assert result["peak_face_speed_m_s"] == 5
    assert result["max_loaded_contact_slip_m_s"] == [.2, .3]
    assert result["saturation_fraction"] == .002
    poses[249, 0] += .006
    assert not measure(300)["recovered"]
    poses[0, 2] = .39
    assert measure(300)["fall"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_warp_dry_pair():
    pytest.importorskip("mujoco_warp")
    report = compare("heterogeneous", worlds=2)
    assert report["checks_passed"] and report["reference_probe"]["distinct"] == 2
    for row in report["results"]:
        for key in ("joint_rmse_rad", "face_center_rmse_m", "peak_face_speed_m_s",
                    "max_loaded_contact_slip_m_s"):
            np.testing.assert_allclose(row["warp"][key], row["cpu"][key], atol=1e-4)
