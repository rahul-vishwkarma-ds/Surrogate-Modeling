import numpy as np
import pytest
from scipy import stats

from sunsail_uq.uncertainty import fit_distributions, summarize


def test_summary():
    summary = summarize(np.arange(1, 102), (0.025, 0.5))
    assert summary["mean"] == summary["q0.5"] == 51
    assert summary["sd"] == pytest.approx(np.arange(1, 102).std(ddof=1))
    assert (summary["min"], summary["max"], summary["q0.025"]) == (1, 101, 3.5)


@pytest.mark.parametrize("name, distribution", [("lognormal", stats.lognorm(0.4, scale=100)),
                                                ("gamma", stats.gamma(3, scale=50))])
def test_the_true_distribution_wins(name, distribution):
    table = fit_distributions(distribution.rvs(5000, random_state=1))
    other = {"lognormal": "gamma", "gamma": "lognormal"}[name]
    assert table.loc[name, "aic"] < table.loc[other, "aic"] - 10
    assert table.index[0] in (name, f"{name}_shifted")
    shape, shift, scale = table.loc[name, "parameters"]
    assert (shape, scale) == pytest.approx((distribution.args[0], distribution.kwds["scale"]), rel=0.05)
    assert shift == 0


def test_aic_uses_the_likelihood_of_the_whole_distribution():
    """The original formula used only the mean: both fits had the same score, apart from the penalty."""
    values = stats.lognorm(0.4, scale=100).rvs(1000, random_state=2)
    row = fit_distributions(values).loc["lognormal"]
    log_likelihood = stats.lognorm.logpdf(values, *row["parameters"]).sum()
    assert row["aic"] == pytest.approx(2 * 2 - 2 * log_likelihood)


def test_a_shift_cannot_make_the_likelihood_smaller():
    table = fit_distributions(stats.gamma(3, scale=50).rvs(2000, random_state=3))
    for name in ("lognormal", "gamma"):
        assert table.loc[f"{name}_shifted", "log_likelihood"] >= table.loc[name, "log_likelihood"] - 1e-6


def test_stresses_must_be_positive():
    with pytest.raises(ValueError, match="must be positive"):
        fit_distributions([1.0, -1.0, 2.0])
