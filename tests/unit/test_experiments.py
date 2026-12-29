import joblib
import pytest
import yaml

from sunsail_uq.config import PROJECT_ROOT
from sunsail_uq.experiments import DataPlan, HypothesisPlan, Run, git_describe, write_json
from sunsail_uq.inputs import inputs_record, load_inputs
from sunsail_uq.simulator import SimulatorConfig

PLAN = HypothesisPlan.from_folder(PROJECT_ROOT / "experiments/01_surrogate_comparison")
DATA = {"folder": "data/sim/x", "design": "random", "points": 10, "simulated": 5, "seed": 1}


def write_plan(folder, **changes):
    plan = {"statement": "s", "training_data": DATA, "check_data": DATA, "seed": 1,
            "runs": {"r01_svr": {"model": {"surrogate": "svr"}}}, **changes}
    (folder / "hypothesis.yaml").write_text(yaml.safe_dump(plan))
    return folder


def test_the_runs_of_the_project_differ_only_in_the_surrogate():
    assert {label: run.model for label, run in PLAN.runs.items()} == {
        "r01_svr": {"surrogate": "svr"}, "r02_polynomial": {"surrogate": "polynomial"},
        "r03_gpr": {"surrogate": "gpr"}, "r04_svr_standardized": {"surrogate": "svr_standardized"},
        "r05_gpr_ard": {"surrogate": "gpr_ard"}}


def test_the_training_data_of_the_project_respects_the_limit_of_the_course():
    assert PLAN.training_data.simulated <= 200


def test_wrong_plans_are_errors(tmp_path):
    with pytest.raises(ValueError, match="r01_svr"):
        HypothesisPlan.from_folder(write_plan(tmp_path, runs={"svr": None}))
    with pytest.raises(TypeError, match="sed"):
        HypothesisPlan.from_folder(write_plan(tmp_path, sed=1))
    with pytest.raises(ValueError, match="unknown design"):
        DataPlan(**DATA | {"design": "sobol"})
    with pytest.raises(ValueError, match="cannot simulate 11 of 10"):
        DataPlan(**DATA | {"simulated": 11})


def test_data_made_with_other_settings_is_an_error():
    plan = DataPlan(**DATA)
    design = {"design": "random", "points": 10, "seed": 1, "inputs": inputs_record(load_inputs())}
    simulation = {"simulated": 5, "simulator": SimulatorConfig.from_yaml().to_dict()}
    plan.check_design(design)
    plan.check_simulation(simulation)
    with pytest.raises(ValueError, match="seed is 2"):
        plan.check_design(design | {"seed": 2})
    narrow = design["inputs"] | {"sigma_mem": {"distribution": "lognormal", "mean": 4000.0, "sd": 563.0}}
    with pytest.raises(ValueError, match="inputs"):
        plan.check_design(design | {"inputs": narrow})
    without_wrinkling = SimulatorConfig.from_yaml(wrinkling=False).to_dict()
    with pytest.raises(ValueError, match="simulator"):
        plan.check_simulation(simulation | {"simulator": without_wrinkling})


def test_run_folders_are_numbered(tmp_path):
    assert Run.create(tmp_path, "gpr").name == "r01_gpr"
    assert Run.create(tmp_path, "svr").name == "r02_svr"


def test_a_model_of_another_scikit_learn_is_not_loaded(tmp_path):
    run = Run(tmp_path)
    joblib.dump({}, run.model_path)
    assert not run.is_trained   # the records are missing
    write_json(tmp_path / "run_info.json", {"versions": {"scikit-learn": "0.1"}})
    assert run.is_trained
    with pytest.raises(RuntimeError, match=r"scikit-learn 0\.1, installed is"):
        run.load_model()


def test_records_must_be_valid_json(tmp_path):
    with pytest.raises(ValueError):
        write_json(tmp_path / "x.json", {"mse": float("nan")})


def test_git_describe_names_a_commit():
    assert git_describe() != "unknown"
