"""The simulator gives the stresses which the course returned for the original design."""

import numpy as np
import pandas as pd
import pytest

from sunsail_uq.config import PROJECT_ROOT
from sunsail_uq.simulator import ConvergenceError, SimulatorConfig, SunSailSimulator, simulate_many

pytest.importorskip("KratosMultiphysics.ConstitutiveLawsApplication", reason="needs all parts of Kratos")

ORIGINAL = pd.read_csv(PROJECT_ROOT / "archive" / "design_out.csv")
TOLERANCE = 0.5   # kPa; the stresses are between 4000 and 7000


@pytest.fixture(scope="module")
def simulator():
    return SunSailSimulator()


def test_original_stresses(simulator):
    points = ORIGINAL.iloc[::10]
    stresses = [simulator.simulate(point).max_stress for _, point in points.iterrows()]
    np.testing.assert_allclose(stresses, points["sigma_mem_max"], rtol=0, atol=TOLERANCE)


@pytest.mark.slow
def test_all_original_stresses():
    np.testing.assert_allclose(simulate_many(ORIGINAL), ORIGINAL["sigma_mem_max"], rtol=0, atol=TOLERANCE)


def test_wrinkling_raises_the_stress_when_the_membrane_loses_tension(simulator):
    """The original data cannot show this: there, the whole membrane stays in tension."""
    points = pd.read_csv(PROJECT_ROOT / "archive" / "sample_points.csv")
    extreme = points.loc[(points["f_mem"] / points["sigma_mem"]).idxmax()]   # high load, low pre-stress
    linear = SunSailSimulator(SimulatorConfig.from_yaml(wrinkling=False)).simulate(extreme)
    assert linear.principal_stresses.min() < 0   # compression, which a membrane cannot take
    assert linear.max_stress == pytest.approx(7198.5, abs=1)
    assert simulator.simulate(extreme).max_stress == pytest.approx(7379.1, abs=1)


def test_same_numbers_with_any_number_of_workers():
    points = ORIGINAL.head(6)
    np.testing.assert_array_equal(simulate_many(points, workers=1), simulate_many(points, workers=2))


def test_solution_fits_the_supports(simulator):
    solution = simulator.simulate(ORIGINAL.iloc[0])
    assert solution.principal_stresses.shape == (616, 2)
    assert np.all(solution.displacements[list(simulator.cfg.fixed_nodes)] == 0)
    membrane = np.unique(simulator.mesh.membrane)
    assert solution.displacements[membrane, 2].mean() > 0   # the snow pushes the sail down


def test_no_equilibrium_is_an_error():
    impatient = SunSailSimulator(SimulatorConfig.from_yaml(max_iterations=1))
    with pytest.raises(ConvergenceError, match="no equilibrium after 1 iterations"):
        impatient.simulate(ORIGINAL.iloc[0])


def test_missing_input_is_an_error(simulator):
    with pytest.raises(KeyError, match="nu_mem"):
        simulator.simulate(ORIGINAL.iloc[0].drop("nu_mem"))
