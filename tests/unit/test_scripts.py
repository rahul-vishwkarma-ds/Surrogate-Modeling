import sys

import make_design
import pytest
import run_hypothesis
import simulate
import yaml

from sunsail_uq.datasets import (
    DESIGN_INFO,
    SIMULATION_INFO,
    load_info,
    load_points,
    save_points,
    save_stresses,
)
from sunsail_uq.design import random_points
from sunsail_uq.experiments import HypothesisPlan, Run, relative_to_project, write_json
from sunsail_uq.inputs import load_inputs, to_physical
from sunsail_uq.simulator import SimulatorConfig
from sunsail_uq.surrogates import ModelConfig


def call(script, monkeypatch, *args):
    """Run the script in this process."""
    monkeypatch.setattr(sys, "argv", [script.__name__, *map(str, args)])
    script.main()


@pytest.fixture
def plan(tmp_path):
    """Two tiny data sets, two runs."""
    data = {"design": "random", "points": 8, "simulated": 6}
    (tmp_path / "hypothesis.yaml").write_text(yaml.safe_dump({
        "statement": "s", "seed": 1, "training_data": {"folder": str(tmp_path / "a"), "seed": 1, **data},
        "check_data": {"folder": str(tmp_path / "b"), "seed": 2, **data},
        "runs": {"r01_svr": {"model": {"surrogate": "svr", "svr_C": [1, 10]}}, "r02_gpr": None}}))
    return HypothesisPlan.from_folder(tmp_path)


def finished_run(plan, label, seed=1, **changes):
    """The files of a trained and evaluated run, without a real model."""
    run = Run(plan.folder / label)
    run.evaluation_dir.mkdir(parents=True, exist_ok=True)
    ModelConfig.from_yaml(**plan.runs[label].model | changes).to_yaml(run.dir / "model.yaml")
    data_dir = relative_to_project(plan.training_data.dir)
    write_json(run.dir / "run_info.json", {"seed": seed, "data_dir": data_dir})
    run.model_path.touch()
    (run.evaluation_dir / "metrics.json").touch()
    return run


def names(steps):
    return [step[1].rpartition("/")[2] for step in steps]


def test_a_new_plan_needs_every_step(plan, tmp_path):
    steps = run_hypothesis.commands(plan, tmp_path)
    assert names(steps) == ["make_design.py", "simulate.py"] * 2 + ["train.py", "evaluate.py"] * 2
    assert steps[4][-4:] == ["--set", "surrogate=svr", "--set", "svr_C=[1, 10]"]


def test_finished_steps_are_skipped(plan, tmp_path, monkeypatch):
    call(make_design, monkeypatch, tmp_path / "a", "--design", "random", "--points", 8, "--seed", 1)
    simulator = SimulatorConfig.from_yaml().to_dict()
    write_json(tmp_path / "a" / SIMULATION_INFO, {"simulated": 6, "simulator": simulator})
    finished_run(plan, "r01_svr")
    assert names(run_hypothesis.commands(plan, tmp_path)) == ["make_design.py", "simulate.py", "train.py",
                                                             "evaluate.py"]


def test_a_new_model_is_evaluated_again(plan, tmp_path):
    before = names(run_hypothesis.commands(plan, tmp_path))
    finished_run(plan, "r01_svr").model_path.unlink()   # its old evaluation is still there
    assert names(run_hypothesis.commands(plan, tmp_path)) == before


def test_a_run_with_other_settings_stops_the_plan(plan, tmp_path):
    finished_run(plan, "r01_svr", surrogate="gpr")
    with pytest.raises(ValueError, match="r01_svr was trained with other settings: surrogate is gpr"):
        run_hypothesis.commands(plan, tmp_path)
    finished_run(plan, "r01_svr", seed=7)
    with pytest.raises(ValueError, match="seed is 7"):
        run_hypothesis.commands(plan, tmp_path)


def test_existing_data_with_another_seed_stops_the_plan(plan, tmp_path, monkeypatch):
    call(make_design, monkeypatch, tmp_path / "a", "--design", "random", "--points", 8, "--seed", 9)
    with pytest.raises(ValueError, match="seed is 9"):
        run_hypothesis.commands(plan, tmp_path)


def test_make_design_records_its_settings_and_never_overwrites(tmp_path, monkeypatch):
    args = (tmp_path / "d", "--design", "optimized_lhs", "--points", 12, "--seed", 3,
            "--set", "max_generations=5")
    call(make_design, monkeypatch, *args)
    info = load_info(tmp_path / "d", DESIGN_INFO)
    assert (info["design"], info["points"], info["seed"]) == ("optimized_lhs", 12, 3)
    assert info["settings"]["max_generations"] == 5 and info["criterion_last"] <= info["criterion_first"]
    assert len(load_points(tmp_path / "d")) == 12
    with pytest.raises(SystemExit, match="holds points already"):
        call(make_design, monkeypatch, *args)


def test_simulate_never_overwrites(tmp_path, monkeypatch):
    save_points(tmp_path, to_physical(load_inputs(), random_points(3, 6, seed=1)))
    with pytest.raises(SystemExit, match="between 1 and 3"):
        call(simulate, monkeypatch, tmp_path, "--first", 4)
    save_stresses(tmp_path, [1.0])
    with pytest.raises(SystemExit, match="holds stresses already"):
        call(simulate, monkeypatch, tmp_path)
