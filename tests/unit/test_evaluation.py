import numpy as np
import pandas as pd
import pytest

from sunsail_uq.evaluation import (
    EvaluationConfig,
    error_metrics,
    inside_range,
    interval_coverage,
    mse_difference,
)
from sunsail_uq.inputs import INPUT_NAMES


def test_error_metrics_by_hand():
    metrics = error_metrics([1, 2, 3, 6], [1, 2, 4, 4])
    assert metrics == pytest.approx(
        {"n": 4, "mse": 1.25, "rmse": 1.25**0.5, "r2": 1 - 5 / 14, "max_error": 2, "bias": 0.25})


def test_inside_range_needs_every_input():
    training = pd.DataFrame({name: [0.0, 1.0] for name in INPUT_NAMES})
    points = pd.DataFrame({name: [0.5, 1.0, 0.5] for name in INPUT_NAMES})
    points.loc[2, "nu_mem"] = 1.1
    assert inside_range(points, training).tolist() == [True, True, False]


def test_coverage_of_correct_and_of_too_small_sds():
    draws = np.random.default_rng(0).normal(10, 2, 20_000)
    assert interval_coverage(draws, 10, 2, 0.95) == pytest.approx(0.95, abs=0.005)
    assert interval_coverage(draws, 10, 1, 0.95) == pytest.approx(0.673, abs=0.01)   # P(|z| < 0.98)


def test_mse_difference_separates_only_different_models():
    rng = np.random.default_rng(1)
    simulated = rng.normal(size=1000)
    good, equally_good, bad = (simulated + rng.normal(0, sd, 1000) for sd in (1, 1, 2))
    same = mse_difference(simulated, good, equally_good, seed=0)
    assert same["low"] < 0 < same["high"]
    worse = mse_difference(simulated, bad, good, seed=0)
    assert worse["low"] > 0
    mse_bad, mse_good = np.mean((simulated - bad)**2), np.mean((simulated - good)**2)
    assert worse["difference"] == pytest.approx(mse_bad - mse_good)


def test_interval_level_is_checked():
    with pytest.raises(ValueError, match="between 0 and 1"):
        EvaluationConfig.from_yaml(interval_level=95)
