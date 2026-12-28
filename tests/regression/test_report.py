"""The original analysis in archive/: this package gives the numbers of the report, and shows its errors."""

import pandas as pd
import pytest

from sunsail_uq.config import PROJECT_ROOT
from sunsail_uq.datasets import OUTPUT, split
from sunsail_uq.design import random_points
from sunsail_uq.evaluation import error_metrics, inside_range
from sunsail_uq.inputs import load_inputs, to_physical
from sunsail_uq.surrogates import ModelConfig, fit_surrogate, predict
from sunsail_uq.uncertainty import fit_distributions, summarize

ARCHIVE = PROJECT_ROOT / "archive"


@pytest.fixture(scope="module")
def original():
    """The 200 simulated points of the original analysis."""
    return pd.read_csv(ARCHIVE / "design_out.csv")


@pytest.fixture(scope="module")
def monte_carlo():
    """The 10,000 Monte Carlo points of the original analysis."""
    return pd.read_csv(ARCHIVE / "sample_points.csv")


def fit(original, surrogate):
    cfg = ModelConfig.from_yaml(surrogate=surrogate)
    training, test = split(original, cfg.test_size, cfg.split_seed)
    model, tuning = fit_surrogate(training, cfg, seed=1)
    errors = [error_metrics(part[OUTPUT], predict(model, part))["mse"] for part in (training, test)]
    return model, tuning, errors


def test_svr(original):
    _, tuning, errors = fit(original, "svr")
    assert tuning["chosen"] == {"C": 1000, "epsilon": 0.001, "gamma": 0.01}
    assert errors == pytest.approx([693.72, 1080.81], abs=0.1)


def test_polynomial(original):
    _, tuning, errors = fit(original, "polynomial")
    assert tuning["chosen"] == {"degree": 2}
    assert errors == pytest.approx([110.25, 137.58], abs=0.01)


def test_gpr_and_the_stress_distribution(original, monte_carlo):
    model, _, errors = fit(original, "gpr")
    assert errors == pytest.approx([67.64, 80.28], abs=0.01)
    stresses = predict(model, monte_carlo)
    summary = summarize(stresses, ())
    assert (summary["mean"], summary["sd"]) == pytest.approx((5312.27, 610.02), abs=0.1)

    # Error 2 of the report: with the mean only, the AIC of lognormal and gamma differed by the penalty, 2.
    aic = fit_distributions(stresses)["aic"]
    assert aic["gamma"] - aic["lognormal"] == pytest.approx(89.9, abs=1)


def test_the_original_design_is_too_narrow(original, monte_carlo):
    """Error 1 of the report: the SDs of the lognormal inputs in the design are about 30 % too small."""
    ours = to_physical(load_inputs(), random_points(100_000, 6, seed=0))
    assert original["sigma_mem"].std() == pytest.approx(563, abs=5)
    assert monte_carlo["sigma_mem"].std() == pytest.approx(800, rel=0.03)
    assert ours["sigma_mem"].std() == pytest.approx(800, rel=0.02)
    assert (~inside_range(monte_carlo, original)).mean() == pytest.approx(0.217, abs=0.001)
