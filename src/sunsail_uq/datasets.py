"""
datasets.py
===========
One folder per data set, e.g. data/sim/design_200/:

    points.csv             the inputs, one row per point          scripts/make_design.py
    design_info.json       how the points were made
    stresses.csv           the maximal stress of the first rows   scripts/simulate.py
    simulation_info.json   how they were simulated

    data = load_simulated("data/sim/design_200")      # inputs and sigma_mem_max
    training, test = split(data, test_size=0.2, seed=42)
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from sunsail_uq.inputs import INPUT_NAMES

OUTPUT = "sigma_mem_max"
POINTS_FILE = "points.csv"
STRESSES_FILE = "stresses.csv"
DESIGN_INFO = "design_info.json"
SIMULATION_INFO = "simulation_info.json"


def save_points(folder, points):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    points[list(INPUT_NAMES)].to_csv(folder / POINTS_FILE, index=False)


def load_points(folder):
    """All points of the data set, simulated or not."""
    return pd.read_csv(Path(folder) / POINTS_FILE)


def save_stresses(folder, stresses):
    """The stresses of the first len(stresses) points."""
    pd.DataFrame({OUTPUT: stresses}).to_csv(Path(folder) / STRESSES_FILE, index=False)


def load_simulated(folder):
    """The simulated points with their stress in the column sigma_mem_max."""
    points, stresses = load_points(folder), pd.read_csv(Path(folder) / STRESSES_FILE)
    if len(stresses) > len(points):
        raise ValueError(f"{folder}: {len(stresses)} stresses for {len(points)} points")
    return points.head(len(stresses)).assign(**{OUTPUT: stresses[OUTPUT]})


def load_info(folder, file):
    """DESIGN_INFO or SIMULATION_INFO of the data set; None if it does not exist (yet)."""
    path = Path(folder) / file
    return json.loads(path.read_text()) if path.exists() else None


def split(data, test_size, seed):
    """(training, test). With the same number of rows and seed, the split of the original analysis."""
    return train_test_split(data, test_size=test_size, random_state=seed)
