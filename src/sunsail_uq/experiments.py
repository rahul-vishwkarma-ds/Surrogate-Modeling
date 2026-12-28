"""
experiments.py
==============
A plan compares surrogates, a run folder keeps everything about one trained model.

    plan = HypothesisPlan.from_folder("experiments/01_surrogate_comparison")   # hypothesis.yaml
    plan.runs["r01_svr"].model        # {"surrogate": "svr"}

    run = Run("experiments/01_surrogate_comparison/r03_gpr")
    run.info, run.tuning, run.metrics                         # the recorded files
    run.load_model()                                          # the trained model
"""

import json
import platform
import re
import subprocess
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import yaml

from sunsail_uq.config import PROJECT_ROOT
from sunsail_uq.inputs import inputs_record, load_inputs
from sunsail_uq.simulator import SimulatorConfig
from sunsail_uq.surrogates import ModelConfig

DESIGNS = ("optimized_lhs", "random")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "KratosMultiphysics")
RUN_LABEL = re.compile(r"r\d\d_\w+")


@dataclass(frozen=True)
class RunPlan:
    """The changes of one run to configs/model.yaml."""

    model: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DataPlan:
    """One data set: how its points are made and how many of them are simulated."""

    folder: str      # relative to the project root
    design: str      # optimized_lhs or random
    points: int
    simulated: int   # the first ones
    seed: int

    def __post_init__(self):
        if self.design not in DESIGNS:
            raise ValueError(f"unknown design {self.design!r}, known: {DESIGNS}")
        if not 0 < self.simulated <= self.points:
            raise ValueError(f"{self.folder}: cannot simulate {self.simulated} of {self.points} points")

    @property
    def dir(self):
        return PROJECT_ROOT / self.folder

    def check_design(self, info):
        """Stop if the existing points (their design_info.json) were made with other settings."""
        self._check(info, {"design": self.design, "points": self.points, "seed": self.seed,
                           "inputs": inputs_record(load_inputs())})

    def check_simulation(self, info):
        """Stop if the existing stresses (their simulation_info.json) were simulated with other settings."""
        self._check(info, {"simulated": self.simulated, "simulator": SimulatorConfig.from_yaml().to_dict()})

    def _check(self, info, expected):
        for key, value in expected.items():
            if info.get(key) != value:
                raise ValueError(f"{self.folder} was made with other settings: {key} is {info.get(key)}, "
                                 f"but the plan and configs/ have {value}")


@dataclass(frozen=True)
class HypothesisPlan:
    """experiments/<plan>/hypothesis.yaml: what is compared, and on which data."""

    folder: Path
    statement: str
    training_data: DataPlan   # training and test points
    check_data: DataPlan      # points from the real distribution of the inputs
    seed: int                 # of the training
    runs: dict[str, RunPlan]

    def __post_init__(self):
        for label in self.runs:
            if not RUN_LABEL.fullmatch(label):
                raise ValueError(f"run label must look like r01_svr, got {label!r}")

    def check_run(self, label, run):
        """Stop if this existing run was trained with other settings than the plan and configs/ have."""
        expected = {**ModelConfig.from_yaml(**self.runs[label].model).to_dict(), "seed": self.seed,
                    "data_dir": relative_to_project(self.training_data.dir)}
        info = run.info
        found = {**ModelConfig.from_yaml(run.dir / "model.yaml").to_dict(), "seed": info["seed"],
                 "data_dir": info["data_dir"]}
        for key, value in expected.items():
            if found[key] != value:
                raise ValueError(f"{label} was trained with other settings: {key} is {found[key]}, but the "
                                 f"plan and configs/ have {value}. Use another folder (--out)")

    @classmethod
    def from_folder(cls, folder):
        """Read <folder>/hypothesis.yaml. Unknown or missing keys raise a TypeError."""
        folder = Path(folder)
        raw = yaml.safe_load((folder / "hypothesis.yaml").read_text())
        runs = {label: RunPlan(**(changes or {})) for label, changes in raw.pop("runs").items()}
        data = {key: DataPlan(**raw.pop(key)) for key in ("training_data", "check_data")}
        return cls(folder=folder, runs=runs, **data, **raw)


class Run:
    """One run folder:

    model.joblib       the trained model
    model.yaml         the settings used
    tuning.json        the hyperparameters that were chosen, and their score
    run_info.json      data, seed, time, git commit, package versions
    evaluation/        written by scripts/evaluate.py
    """

    def __init__(self, folder):
        self.dir = Path(folder)
        self.name = self.dir.name

    def __repr__(self):
        return f"Run({str(self.dir)!r})"

    @classmethod
    def create(cls, base, name):
        """New folder base/r<NN>_<name>/ with the next free number."""
        base = Path(base)
        numbers = [int(d.name[1:3]) for d in base.glob("r[0-9][0-9]_*") if d.is_dir()]
        run = cls(base / f"r{max(numbers, default=0) + 1:02d}_{name}")
        run.dir.mkdir(parents=True)
        return run

    @property
    def model_path(self):
        return self.dir / "model.joblib"

    @property
    def evaluation_dir(self):
        return self.dir / "evaluation"

    @property
    def is_trained(self):
        return self.model_path.exists() and (self.dir / "run_info.json").exists()

    @property
    def is_evaluated(self):
        return (self.evaluation_dir / "metrics.json").exists()

    @property
    def info(self):
        return read_json(self.dir / "run_info.json")

    @property
    def tuning(self):
        return read_json(self.dir / "tuning.json")

    @property
    def metrics(self):
        return read_json(self.evaluation_dir / "metrics.json")

    def load_model(self):
        """The trained model. scikit-learn does not promise that a saved model works in another version."""
        trained, installed = self.info["versions"]["scikit-learn"], version("scikit-learn")
        if trained != installed:
            raise RuntimeError(f"{self.name} was trained with scikit-learn {trained}, installed is "
                               f"{installed}: pip install scikit-learn=={trained}, or train in a new folder")
        return joblib.load(self.model_path)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def relative_to_project(path):
    """Paths in the records are relative to the project, so they mean the same on every computer."""
    path = Path(path).resolve()
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def git_describe():
    """Commit of the code, with '-dirty' if src/, scripts/ or configs/ have uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()

    try:
        changed = git("status", "--porcelain", "--", "src", "scripts", "configs")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_versions():
    """Python and key package versions, for the records. None: not installed."""
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions
