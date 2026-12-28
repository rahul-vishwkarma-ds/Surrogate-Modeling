"""
make_design.py
==============
Makes the points of a data set: which input values are simulated.

    python scripts/make_design.py data/sim/design_200 --design optimized_lhs --points 200 --seed 1
    python scripts/make_design.py data/sim/monte_carlo_10k --design random --points 10000 --seed 2

optimized_lhs: space-filling, for training; random: plain Monte Carlo. The distributions of the inputs:
configs/inputs.yaml; the settings of the genetic algorithm: configs/design.yaml, changed with --set.
Next step: scripts/simulate.py.
"""

import argparse
from datetime import datetime
from pathlib import Path

from sunsail_uq.config import parse_key_values
from sunsail_uq.datasets import DESIGN_INFO, POINTS_FILE, save_points
from sunsail_uq.design import DesignConfig, optimized_lhs, random_points
from sunsail_uq.experiments import DESIGNS, git_describe, package_versions, write_json
from sunsail_uq.inputs import inputs_record, load_inputs, to_physical


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Make the points of a data set.")
    p.add_argument("folder", type=Path, help="new folder, e.g. data/sim/design_200")
    p.add_argument("--design", choices=DESIGNS, required=True)
    p.add_argument("--points", type=int, required=True, help="number of points")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", dest="changes",
                   help="change one setting of configs/design.yaml; repeatable")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if (args.folder / POINTS_FILE).exists():
        raise SystemExit(f"{args.folder} holds points already. If this step was interrupted, delete them")
    cfg = DesignConfig.from_yaml(**parse_key_values(args.changes))
    inputs = load_inputs()
    info = {"created": f"{datetime.now():%Y-%m-%dT%H:%M:%S}", "design": args.design, "points": args.points,
            "seed": args.seed, "inputs": inputs_record(inputs)}
    if args.design == "optimized_lhs":
        points, history = optimized_lhs(args.points, len(inputs), args.seed, cfg)
        info |= {"settings": cfg.to_dict(), "generations": len(history) - 1,
                 "criterion_first": history[0], "criterion_last": history[-1]}
        print(f"{len(history) - 1} generations, criterion {history[0]:.0f} -> {history[-1]:.0f}")
    else:
        points = random_points(args.points, len(inputs), args.seed)
    save_points(args.folder, to_physical(inputs, points))
    write_json(args.folder / DESIGN_INFO, info | {"git": git_describe(), "versions": package_versions()})
    print(f"{args.points} points in {args.folder}")


if __name__ == "__main__":
    main()
