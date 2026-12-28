"""
evaluation.py
=============
How well does a surrogate replace the simulator?

    error_metrics(simulated, predicted)       # mse, rmse, r2, max_error, bias
    inside = inside_range(points, training)   # where does the model interpolate?
    interval_coverage(simulated, mean, sd, 0.95)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy.stats import norm

from sunsail_uq.config import CONFIG_DIR, YamlConfig
from sunsail_uq.inputs import INPUT_NAMES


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
    """MSE in kPa^2; RMSE, the largest error and the bias (mean of simulated - predicted) in kPa."""
    simulated, predicted = np.asarray(simulated), np.asarray(predicted)
    residuals = simulated - predicted
    mse = np.mean(residuals**2)
    return {"n": len(residuals), "mse": float(mse), "rmse": float(np.sqrt(mse)),
            "r2": float(1 - mse / np.var(simulated)), "max_error": float(np.max(np.abs(residuals))),
            "bias": float(np.mean(residuals))}


def inside_range(points, training):
    """True where every input lies between its smallest and largest value in the training data."""
    points, training = points[list(INPUT_NAMES)], training[list(INPUT_NAMES)]
    return ((points >= training.min()) & (points <= training.max())).all(axis=1).to_numpy()


def interval_coverage(simulated, mean, sd, level):
    """Share of the simulated stresses inside the central prediction interval mean ± z * sd.
    A model that knows its own errors reaches the level."""
    half_width = norm.ppf((1 + level) / 2) * np.asarray(sd)
    return float(np.mean(np.abs(np.asarray(simulated) - np.asarray(mean)) <= half_width))
