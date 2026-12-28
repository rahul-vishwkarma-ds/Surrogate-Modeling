"""The whole chain on a tiny plan: design, simulation, training, evaluation, each in its own process."""

import subprocess
import sys

import numpy as np
import pytest
import yaml

from sunsail_uq.config import PROJECT_ROOT
from sunsail_uq.datasets import load_points, load_simulated
from sunsail_uq.experiments import Run
from sunsail_uq.surrogates import predict

pytest.importorskip("KratosMultiphysics.ConstitutiveLawsApplication", reason="needs all parts of Kratos")


def run_plan(folder):
    command = [sys.executable, PROJECT_ROOT / "scripts/run_hypothesis.py", folder, "--workers", "2"]
    return subprocess.run(command, check=True, capture_output=True, text=True, cwd=folder).stdout


@pytest.mark.slow
def test_a_tiny_plan_from_the_design_to_the_evaluation(tmp_path):
    data = {"design": "random", "points": 60, "simulated": 12, "seed": 2}
    (tmp_path / "hypothesis.yaml").write_text(yaml.safe_dump({
        "statement": "s", "seed": 1,
        "training_data": {"folder": str(tmp_path / "design"), "design": "optimized_lhs", "points": 24,
                          "simulated": 24, "seed": 1},
        "check_data": {"folder": str(tmp_path / "check"), **data},
        "runs": {"r01_gpr": {"model": {"surrogate": "gpr", "gpr_restarts": 1}}}}))
    run_plan(tmp_path)

    run = Run(tmp_path / "r01_gpr")
    metrics = run.metrics
    assert (metrics["training"]["n"], metrics["test"]["n"], metrics["check"]["n"]) == (19, 5, 12)
    assert metrics["check"]["r2"] > 0.8
    assert metrics["stress_distribution"]["monte_carlo_predicted"]["n"] == 60
    assert run.info["versions"]["KratosMultiphysics"]
    assert (run.evaluation_dir / "errors.png").exists()

    # the saved model gives the recorded numbers
    check = load_simulated(tmp_path / "check")
    errors = check["sigma_mem_max"] - predict(run.load_model(), check)
    assert np.mean(errors**2) == pytest.approx(metrics["check"]["mse"])
    assert len(load_points(tmp_path / "check")) == 60

    assert "nothing to do" in run_plan(tmp_path)
