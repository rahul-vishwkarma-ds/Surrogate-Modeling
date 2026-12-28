"""
run_hypothesis.py
=================
Makes and simulates the data of a plan (experiments/<plan>/hypothesis.yaml) if it does not exist yet, then
trains and evaluates every run. Finished steps are skipped, so a stopped plan continues where it was. Data
and runs made with other settings than the plan stop it.

    python scripts/run_hypothesis.py experiments/01_surrogate_comparison --dry-run          # show only
    python scripts/run_hypothesis.py experiments/01_surrogate_comparison --out /tmp/repeat  # train again

Each step runs in its own process, so a run does not depend on what ran before it.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from sunsail_uq.datasets import DESIGN_INFO, SIMULATION_INFO, load_info
from sunsail_uq.experiments import HypothesisPlan, Run

SCRIPTS = Path(__file__).resolve().parent


def command(script, *args):
    return [sys.executable, str(SCRIPTS / script), *map(str, args)]


def set_items(changes):
    """{"surrogate": "svr"} -> ["--set", "surrogate=svr"]."""
    items = []
    for key, value in changes.items():
        text = yaml.safe_dump(value, default_flow_style=True).removesuffix("...\n").strip()
        items += ["--set", f"{key}={text}"]
    return items


def data_commands(data, workers):
    """Make and simulate one data set, as far as it is missing. Data made in another way is an error."""
    steps = []
    if info := load_info(data.dir, DESIGN_INFO):
        data.check_design(info)
    else:
        steps.append(command("make_design.py", data.dir, "--design", data.design, "--points", data.points,
                             "--seed", data.seed))
    if info := load_info(data.dir, SIMULATION_INFO):
        data.check_simulation(info)
    else:
        steps.append(command("simulate.py", data.dir, "--first", data.simulated, "--workers", workers))
    return steps


def commands(plan, out_dir, workers=4):
    """The commands still to run, in order."""
    steps = data_commands(plan.training_data, workers) + data_commands(plan.check_data, workers)
    for label, run_plan in plan.runs.items():
        run = Run(out_dir / label)
        if run.is_trained:
            plan.check_run(label, run)
        else:
            steps.append(command("train.py", "--run-dir", run.dir, "--data-dir", plan.training_data.dir,
                                 "--seed", plan.seed, *set_items(run_plan.model)))
        if not (run.is_trained and run.is_evaluated):   # a new model needs a new evaluation
            steps.append(command("evaluate.py", run.dir, "--check-dir", plan.check_data.dir))
    return steps


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train and evaluate the runs of a plan.")
    p.add_argument("folder", type=Path, help="experiments/<plan>")
    p.add_argument("--out", type=Path, help="write the run folders here instead of into the plan folder")
    p.add_argument("--workers", type=int, default=4, help="parallel simulations (default: 4)")
    p.add_argument("--dry-run", action="store_true", help="only print the commands")
    return p.parse_args(argv)


def main():
    args = parse_args()
    plan = HypothesisPlan.from_folder(args.folder)
    steps = commands(plan, (args.out or plan.folder).resolve(), args.workers)
    if not steps:
        print("nothing to do: every run is trained and evaluated")
    for step in steps:
        print("$", shlex.join(step), flush=True)
        if not args.dry_run:
            subprocess.run(step, check=True)


if __name__ == "__main__":
    main()
