"""
train.py
========
Trains one surrogate and writes everything about it into a run folder (sunsail_uq.experiments.Run).

    python scripts/train.py --name gpr                                  # -> experiments/r01_gpr/
    python scripts/train.py --name svr --set surrogate=svr --set cv_folds=10

Settings: configs/model.yaml, changed with --set. Comparisons of several runs: scripts/run_hypothesis.py.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import joblib

from sunsail_uq.config import Paths, parse_key_values
from sunsail_uq.datasets import OUTPUT, load_simulated, split
from sunsail_uq.evaluation import error_metrics
from sunsail_uq.experiments import Run, git_describe, package_versions, relative_to_project, write_json
from sunsail_uq.surrogates import ModelConfig, fit_surrogate, predict


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a surrogate model.")
    p.add_argument("--data-dir", type=Path, default=Paths.from_yaml().training_data,
                   help="simulated data set (default: data/sim/design_200)")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--name", help="new folder experiments/r<NN>_<name>/")
    where.add_argument("--run-dir", type=Path, help="use this folder (scripts/run_hypothesis.py)")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", dest="changes",
                   help="change one setting, e.g. surrogate=svr; repeatable")
    return p.parse_args(argv)


def main():
    args = parse_args()
    cfg = ModelConfig.from_yaml(**parse_key_values(args.changes))
    training, test = split(load_simulated(args.data_dir), cfg.test_size, cfg.split_seed)
    if args.run_dir:
        run = Run(args.run_dir)
        if run.is_trained:
            raise SystemExit(f"{run.dir} holds a trained model already")
        run.dir.mkdir(parents=True, exist_ok=True)
    else:
        run = Run.create(Paths.from_yaml().experiments_dir, args.name)
    print(f"run folder: {run.dir}")
    git = git_describe()   # the code this run starts with
    cfg.to_yaml(run.dir / "model.yaml")

    start = time.time()
    model, tuning = fit_surrogate(training, cfg, args.seed)
    seconds = time.time() - start
    joblib.dump(model, run.model_path)
    write_json(run.dir / "tuning.json", tuning)
    write_json(run.dir / "run_info.json", {
        "created": f"{datetime.now():%Y-%m-%dT%H:%M:%S}", "seed": args.seed,
        "data_dir": relative_to_project(args.data_dir), "n_training": len(training), "n_test": len(test),
        "seconds": round(seconds, 1), "git": git, "versions": package_versions()})
    print(f"{cfg.surrogate} {tuning['chosen']}, trained in {seconds:.1f} s, "
          f"test MSE {error_metrics(test[OUTPUT], predict(model, test))['mse']:.1f} kPa^2")


if __name__ == "__main__":
    main()
