"""
inputs.py
=========
The random inputs of the sun sail, given by mean and SD in configs/inputs.yaml.

    from sunsail_uq.inputs import load_inputs, to_physical
    inputs = load_inputs()                       # {"f_mem": InputVariable(...), ...}
    inputs["sigma_mem"].quantile(0.5)            # median pre-stress of the membrane, kPa
    points = to_physical(inputs, unit_points)    # points in [0, 1]^6 -> table of input values
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from sunsail_uq.config import CONFIG_DIR

DEFAULT_INPUTS_CONFIG = CONFIG_DIR / "inputs.yaml"
INPUT_NAMES = ("f_mem", "sigma_mem", "E_mem", "nu_mem", "sigma_edg", "sigma_sup")   # column order


def _lognormal(mean, sd):
    sigma = np.sqrt(np.log(1 + (sd / mean) ** 2))
    return stats.lognorm(s=sigma, scale=mean * np.exp(-sigma**2 / 2))


def _gumbel(mean, sd):
    scale = sd * np.sqrt(6) / np.pi
    return stats.gumbel_r(loc=mean - np.euler_gamma * scale, scale=scale)


def _uniform(mean, sd):
    half_width = np.sqrt(3) * sd
    return stats.uniform(loc=mean - half_width, scale=2 * half_width)


DISTRIBUTIONS = {"lognormal": _lognormal, "gumbel": _gumbel, "uniform": _uniform}


@dataclass(frozen=True)
class InputVariable:
    """One random input: name, distribution, mean and SD."""

    name: str
    distribution: str
    mean: float
    sd: float

    def __post_init__(self):
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError(f"{self.name}: unknown distribution {self.distribution!r}, "
                             f"known: {sorted(DISTRIBUTIONS)}")
        if self.sd <= 0:
            raise ValueError(f"{self.name}: sd must be positive, got {self.sd}")

    @cached_property
    def frozen(self):
        """The scipy distribution with this mean and SD."""
        return DISTRIBUTIONS[self.distribution](self.mean, self.sd)

    def quantile(self, u):
        """Inverse of the distribution function: a uniform u becomes a value of this input."""
        return self.frozen.ppf(u)

    def density(self, x):
        return self.frozen.pdf(x)


def load_inputs(path=DEFAULT_INPUTS_CONFIG):
    """{name: InputVariable} in the order of INPUT_NAMES; the file must have exactly these."""
    with open(path) as f:
        specs = yaml.safe_load(f)["inputs"]
    if tuple(specs) != INPUT_NAMES:
        raise ValueError(f"{path}: expected the inputs {INPUT_NAMES}, got {tuple(specs)}")
    return {name: InputVariable(name=name, **spec) for name, spec in specs.items()}


def inputs_record(inputs):
    """The inputs as plain values, for design_info.json."""
    return {name: {"distribution": v.distribution, "mean": v.mean, "sd": v.sd} for name, v in inputs.items()}


def to_physical(inputs, unit_points):
    """Points in the unit cube, one column per input -> table of input values (inverse CDF)."""
    unit_points = np.asarray(unit_points)
    if unit_points.ndim != 2 or unit_points.shape[1] != len(inputs):
        raise ValueError(f"expected one column for each of {list(inputs)}, got shape {unit_points.shape}")
    return pd.DataFrame({name: v.quantile(unit_points[:, i]) for i, (name, v) in enumerate(inputs.items())})
