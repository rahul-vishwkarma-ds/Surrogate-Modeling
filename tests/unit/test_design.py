import numpy as np
import pytest

from sunsail_uq.design import DesignConfig, force_criterion, optimized_lhs, random_points

SHORT = DesignConfig.from_yaml(max_generations=60)


def is_latin_hypercube(points):
    """One point in each of n equal intervals, in every column."""
    n = len(points)
    return all(np.array_equal(np.sort(np.floor(column * n)), np.arange(n)) for column in points.T)


def test_force_criterion():
    # distances 1, 1 and sqrt(2): 1/1 + 1/1 + 1/2
    assert force_criterion([[0, 0], [1, 0], [0, 1]]) == pytest.approx(2.5)


def test_optimized_design_is_a_better_latin_hypercube():
    points, history = optimized_lhs(30, 3, seed=1, cfg=SHORT)
    assert points.shape == (30, 3)
    assert is_latin_hypercube(points)
    assert np.all(np.diff(history) <= 0)
    assert history[-1] < 0.95 * history[0]
    assert force_criterion(points) == history[-1]


def test_same_seed_same_design():
    one, two, other = (optimized_lhs(20, 3, seed=seed, cfg=SHORT)[0] for seed in (1, 1, 2))
    np.testing.assert_array_equal(one, two)
    assert not np.array_equal(one, other)
    np.testing.assert_array_equal(random_points(5, 2, seed=3), random_points(5, 2, seed=3))


def test_stops_when_nothing_improves():
    cfg = DesignConfig.from_yaml(max_generations=5000, tolerance=0.5, check_every=5)
    assert len(optimized_lhs(10, 2, seed=1, cfg=cfg)[1]) < 200


def test_config_errors():
    with pytest.raises(ValueError, match="population must be even"):
        DesignConfig.from_yaml(population=5)
