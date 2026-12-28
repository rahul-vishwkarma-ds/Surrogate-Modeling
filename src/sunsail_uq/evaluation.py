"""
evaluation.py
=============
How well does a surrogate replace the simulator?

    error_metrics(simulated, predicted)       # mse, rmse, r2, max_error, bias
    inside = inside_range(points, training)   # where does the model interpolate?
    interval_coverage(simulated, mean, sd, 0.95)
    mse_difference(simulated, predicted_a, predicted_b, seed=0)   # is one model really better?
    compute_metrics(model, training, test, check, monte_carlo, EvaluationConfig.from_yaml())   # all of it
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy.stats import norm

from sunsail_uq.config import CONFIG_DIR, YamlConfig
from sunsail_uq.datasets import OUTPUT
from sunsail_uq.inputs import INPUT_NAMES
from sunsail_uq.surrogates import gives_sd, predict
from sunsail_uq.uncertainty import fit_distributions, summarize


@dataclass(frozen=True)
class EvaluationConfig(YamlConfig):
    """Settings of scripts/evaluate.py (configs/evaluation.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "evaluation.yaml"

    quantiles: tuple[float, ...]
    interval_level: float

    def __post_init__(self):
        if not 0 < self.interval_level < 1:
            raise ValueError(f"interval_level must be between 0 and 1, got {self.interval_level}")


def error_metrics(simulated, predicted):
    """MSE in kPa^2; RMSE, the largest error and the bias (mean of simulated - predicted) in kPa.
    r2 is None if all simulated values are equal."""
    simulated, predicted = np.asarray(simulated), np.asarray(predicted)
    residuals = simulated - predicted
    mse, variance = np.mean(residuals**2), np.var(simulated)
    return {"n": len(residuals), "mse": float(mse), "rmse": float(np.sqrt(mse)),
            "r2": float(1 - mse / variance) if variance > 0 else None,
            "max_error": float(np.max(np.abs(residuals))), "bias": float(np.mean(residuals))}


def inside_range(points, training):
    """True where every input lies between its smallest and largest value in the training data."""
    points, training = points[list(INPUT_NAMES)], training[list(INPUT_NAMES)]
    return ((points >= training.min()) & (points <= training.max())).all(axis=1).to_numpy()


def interval_coverage(simulated, mean, sd, level):
    """Share of the simulated stresses inside the central prediction interval mean ± z * sd.
    A model that knows its own errors reaches the level."""
    half_width = norm.ppf((1 + level) / 2) * np.asarray(sd)
    return float(np.mean(np.abs(np.asarray(simulated) - np.asarray(mean)) <= half_width))


def mse_difference(simulated, predicted_a, predicted_b, seed, level=0.95, resamples=10_000):
    """MSE of model a minus MSE of model b on the same points, with a bootstrap interval over the points.
    If the interval contains 0, these points do not show which model is better."""
    simulated = np.asarray(simulated)
    difference = (simulated - np.asarray(predicted_a))**2 - (simulated - np.asarray(predicted_b))**2
    rng = np.random.default_rng(seed)
    means = [rng.choice(difference, len(difference)).mean() for _ in range(resamples)]
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return {"difference": float(difference.mean()), "low": float(low), "high": float(high)}


def compute_metrics(model, training, test, check, monte_carlo, cfg):
    """Everything in <run>/evaluation/metrics.json, as plain values.

    training, test: the parts of the design; check: simulated points from the real distribution of the
    inputs; monte_carlo: a large sample from this distribution, without simulations."""
    inside = inside_range(check, training)
    parts = {"training": training, "test": test, "check": check,
             "check_inside_training_range": check[inside], "check_outside_training_range": check[~inside]}
    metrics = {name: error_metrics(part[OUTPUT], predict(model, part)) if len(part) else None
               for name, part in parts.items()}

    metrics["interval_coverage"] = None
    if gives_sd(model):
        metrics["interval_coverage"] = {"level": cfg.interval_level, **{
            name: interval_coverage(part[OUTPUT], *predict(model, part, return_std=True), cfg.interval_level)
            if len(part) else None for name, part in parts.items()}}

    stresses = predict(model, monte_carlo)
    metrics["stress_distribution"] = {
        "monte_carlo_predicted": summarize(stresses, cfg.quantiles),
        "check_predicted": summarize(predict(model, check), cfg.quantiles),
        "check_simulated": summarize(check[OUTPUT], cfg.quantiles)}
    metrics["distribution_fits"] = fit_distributions(stresses).to_dict(orient="index")
    return metrics
