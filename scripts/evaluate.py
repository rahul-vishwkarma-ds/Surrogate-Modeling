"""
evaluate.py
===========
Compares a trained surrogate with the simulator, and predicts the distribution of the maximal stress.

    python scripts/evaluate.py experiments/01_surrogate_comparison/r03_gpr

Writes <run>/evaluation/: metrics.json, errors.png, stress_distribution.png, evaluation.yaml and
evaluation_info.json (settings, versions). The errors are on the training and test points of the run and on
the simulated points of the check data; the distribution uses all points of the check data.
Settings: configs/evaluation.yaml. An existing evaluation is replaced.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # save figures only, no windows

from sunsail_uq.config import PROJECT_ROOT, Paths, parse_key_values
from sunsail_uq.datasets import OUTPUT, load_points, load_simulated, split
from sunsail_uq.evaluation import EvaluationConfig, compute_metrics, inside_range
from sunsail_uq.experiments import Run, git_describe, package_versions, relative_to_project, write_json
from sunsail_uq.plotting import MODEL_NAMES, plot_errors, plot_stress_distribution
from sunsail_uq.surrogates import ModelConfig, predict


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a trained surrogate.")
    p.add_argument("run", type=Path, help="run folder")
    p.add_argument("--check-dir", type=Path, default=Paths.from_yaml().check_data,
                   help="data set with random points, the first ones simulated")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", dest="changes",
                   help="change one setting, e.g. interval_level=0.9; repeatable")
    return p.parse_args(argv)


def main():
    args = parse_args()
    run = Run(args.run)
    cfg = EvaluationConfig.from_yaml(**parse_key_values(args.changes))
    model_cfg = ModelConfig.from_yaml(run.dir / "model.yaml")
    training, test = split(load_simulated(PROJECT_ROOT / run.info["data_dir"]),
                           model_cfg.test_size, model_cfg.split_seed)
    check, monte_carlo = load_simulated(args.check_dir), load_points(args.check_dir)
    model = run.load_model()

    start = time.time()
    metrics = compute_metrics(model, training, test, check, monte_carlo, cfg)
    run.evaluation_dir.mkdir(exist_ok=True)
    errors = plot_errors({MODEL_NAMES[model_cfg.surrogate]:
                          (check[OUTPUT], predict(model, check), inside_range(check, training))})
    errors.savefig(run.evaluation_dir / "errors.png")
    distribution = plot_stress_distribution(predict(model, monte_carlo), check[OUTPUT],
                                            MODEL_NAMES[model_cfg.surrogate])
    distribution.savefig(run.evaluation_dir / "stress_distribution.png")
    cfg.to_yaml(run.evaluation_dir / "evaluation.yaml")
    write_json(run.evaluation_dir / "evaluation_info.json", {
        "check_dir": relative_to_project(args.check_dir), "n_check": len(check),
        "n_monte_carlo": len(monte_carlo), "seconds": round(time.time() - start, 1), "git": git_describe(),
        "versions": package_versions()})
    write_json(run.evaluation_dir / "metrics.json", metrics)
    for name in ("training", "test", "check"):
        values = metrics[name]
        print(f"{name:9s}n {values['n']:<5d} mse {values['mse']:<8.1f} max error {values['max_error']:.1f}")


if __name__ == "__main__":
    main()
