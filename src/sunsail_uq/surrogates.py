"""
surrogates.py
=============
The surrogate models: cheap approximations of the simulator, trained on simulated points.

    cfg = ModelConfig.from_yaml(surrogate="gpr")          # or a key of SURROGATES
    model, tuning = fit_surrogate(training, cfg, seed=1)  # training: inputs and sigma_mem_max
    predict(model, points)                                # stresses in kPa
    predict(model, points, return_std=True)               # gpr, gpr_ard: also the SD of each prediction

A model is a scikit-learn pipeline that standardizes its inputs. tuning says what was chosen and why.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from sunsail_uq.config import CONFIG_DIR, YamlConfig
from sunsail_uq.datasets import OUTPUT
from sunsail_uq.inputs import INPUT_NAMES


@dataclass(frozen=True)
class ModelConfig(YamlConfig):
    """Which surrogate, and the settings of all of them (configs/model.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "model.yaml"

    surrogate: str
    test_size: float
    split_seed: int
    cv_folds: int
    cv_seed: int
    svr_C: tuple[float, ...]
    svr_epsilon: tuple[float, ...]
    svr_gamma: tuple[float | str, ...]
    polynomial_degrees: tuple[int, ...]
    gpr_length_scale_bounds: tuple[float, float]
    gpr_noise_level: float
    gpr_noise_bounds: tuple[float, float]
    gpr_restarts: int

    def __post_init__(self):
        if self.surrogate not in SURROGATES:
            raise ValueError(f"unknown surrogate {self.surrogate!r}, known: {sorted(SURROGATES)}")
        for name in ("svr_C", "svr_epsilon", "polynomial_degrees",
                     "gpr_length_scale_bounds", "gpr_noise_bounds"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not all(isinstance(value, int | float) for value in values):
                raise ValueError(f"{name} must be a list of numbers like [1, 2.0e+3], got {values!r}")


def fit_surrogate(training, cfg, seed):
    """(model, tuning) for the training data; seed: start values of the optimizer of the gpr."""
    return SURROGATES[cfg.surrogate](training[list(INPUT_NAMES)], training[OUTPUT], cfg, seed)


def predict(model, points, return_std=False):
    """Stress at every point. The columns may be in any order; a missing one is an error."""
    points = points[list(INPUT_NAMES)]
    return model.predict(points, return_std=True) if return_std else model.predict(points)


def gives_sd(model):
    """Can predict(..., return_std=True) be used?"""
    return isinstance(model[-1], GaussianProcessRegressor)


def _fit_svr(x, y, cfg, seed):
    """As in the original analysis: C and epsilon are in kPa, the unit of the stress."""
    grid = {"svr__C": cfg.svr_C, "svr__epsilon": cfg.svr_epsilon, "svr__gamma": cfg.svr_gamma}
    return _grid_search(make_pipeline(StandardScaler(), SVR(kernel="rbf")), grid, "r2", x, y, cfg)


def _fit_svr_standardized(x, y, cfg, seed):
    """The same grid, but for a standardized stress: C and epsilon are in standard deviations."""
    svr = TransformedTargetRegressor(SVR(kernel="rbf"), transformer=StandardScaler())
    step = "transformedtargetregressor__regressor__"
    grid = {f"{step}C": cfg.svr_C, f"{step}epsilon": cfg.svr_epsilon, f"{step}gamma": cfg.svr_gamma}
    return _grid_search(make_pipeline(StandardScaler(), svr), grid, "r2", x, y, cfg)


def _fit_polynomial(x, y, cfg, seed):
    pipeline = make_pipeline(PolynomialFeatures(include_bias=False), StandardScaler(), LinearRegression())
    grid = {"polynomialfeatures__degree": cfg.polynomial_degrees}
    return _grid_search(pipeline, grid, "neg_mean_squared_error", x, y, cfg)


def _grid_search(pipeline, grid, scoring, x, y, cfg):
    """Choose the settings by cross-validation, then fit with them on all training data."""
    folds = KFold(cfg.cv_folds, shuffle=True, random_state=cfg.cv_seed)
    grid = {name: list(values) for name, values in grid.items()}
    search = GridSearchCV(pipeline, grid, cv=folds, scoring=scoring).fit(x, y)
    chosen = {key.rpartition("__")[2]: value for key, value in search.best_params_.items()}
    tuning = {"chosen": chosen, "scoring": scoring, "cv_score": float(search.best_score_)}
    return search.best_estimator_, tuning


def _fit_gpr(x, y, cfg, seed):
    """As in the original analysis: one length scale for all inputs."""
    return _maximize_likelihood(x, y, cfg, seed, start=1.0)


def _fit_gpr_ard(x, y, cfg, seed):
    """One length scale per input (automatic relevance determination): the stress may react faster to some
    inputs than to others."""
    model, tuning = _maximize_likelihood(x, y, cfg, seed, start=[1.0] * len(INPUT_NAMES))
    chosen = tuning["chosen"]
    chosen["length_scale"] = dict(zip(INPUT_NAMES, chosen["length_scale"], strict=True))
    return model, tuning


def _maximize_likelihood(x, y, cfg, seed, start):
    """Kernel parameters by maximum marginal likelihood, from several random starts."""
    kernel = (ConstantKernel(1.0) * RBF(start, cfg.gpr_length_scale_bounds)
              + WhiteKernel(cfg.gpr_noise_level, cfg.gpr_noise_bounds))
    model = make_pipeline(StandardScaler(), GaussianProcessRegressor(
        kernel, n_restarts_optimizer=cfg.gpr_restarts, normalize_y=True, random_state=seed))
    with warnings.catch_warnings():
        # The noise level ends at its lower bound, and scikit-learn warns about it. The simulator has no
        # noise: this term covers what the kernel cannot fit.
        warnings.filterwarnings("ignore", message=".*k2__noise_level is close to the specified lower",
                                category=ConvergenceWarning)
        if isinstance(start, list):   # the scale of an input that hardly matters ends at the upper bound
            warnings.filterwarnings("ignore", message=".*length_scale is close to the specified upper",
                                    category=ConvergenceWarning)
        model.fit(x, y)
    fitted = model[-1].kernel_
    return model, {
        "chosen": {"constant": float(fitted.k1.k1.constant_value),
                   "length_scale": np.asarray(fitted.k1.k2.length_scale).tolist(),
                   "noise_level": float(fitted.k2.noise_level)},
        "scoring": "log_marginal_likelihood",
        "log_marginal_likelihood": float(model[-1].log_marginal_likelihood_value_)}


SURROGATES = {"svr": _fit_svr, "svr_standardized": _fit_svr_standardized, "polynomial": _fit_polynomial,
              "gpr": _fit_gpr, "gpr_ard": _fit_gpr_ard}
