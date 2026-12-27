"""Runtime solver selection on the pinned G1 model."""
from copy import copy

import mujoco
import numpy as np
import pytest

from twist_baseline.controller import Controller, FrozenPolicy, STAND


def test_default_matches_explicit_pgs():
    default = Controller()
    assert default.model.opt.solver == mujoco.mjtSolver.mjSOL_PGS
    explicit = Controller(weights=default.tracker.weights, solver="PGS")
    for _ in range(2):
        assert default.step(STAND) == explicit.step(STAND)
        np.testing.assert_array_equal(default.data.qpos, explicit.data.qpos)
        np.testing.assert_array_equal(default.data.qvel, explicit.data.qvel)


def test_newton_persists_across_reset_and_respects_supplied_model():
    sim = Controller(weights=FrozenPolicy(), solver="Newton")
    assert sim.model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    sim.step(STAND)
    sim.reset()
    assert sim.model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    supplied = copy(sim.model)
    Controller(weights=sim.tracker.weights, model=supplied)
    assert supplied.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    Controller(weights=sim.tracker.weights, model=supplied, solver="PGS")
    assert supplied.opt.solver == mujoco.mjtSolver.mjSOL_PGS


def test_reject_unknown_solver():
    with pytest.raises(ValueError, match="solver"):
        Controller(solver="CG")
