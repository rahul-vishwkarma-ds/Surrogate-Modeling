"""
simulate.py
===========
Simulates the points of a data set with the finite element model (needs Kratos: README.md, Setup).

    python scripts/simulate.py data/sim/design_200                       # all points
    python scripts/simulate.py data/sim/monte_carlo_10k --first 1000     # only the first 1000

One simulation takes about 0.3 s alone, and 0.7 s in each of 5 parallel processes on a laptop. Every process
(--workers) needs about 220 MB of memory. Settings:
configs/simulator.yaml, changed with --set. Nothing is saved if one simulation does not converge.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

from sunsail_uq.config import parse_key_values
from sunsail_uq.datasets import SIMULATION_INFO, STRESSES_FILE, load_points, save_stresses
from sunsail_uq.experiments import git_describe, package_versions, write_json
from sunsail_uq.simulator import SimulatorConfig, simulate_many


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Simulate the points of a data set.")
    p.add_argument("folder", type=Path, help="data set made by scripts/make_design.py")
    p.add_argument("--first", type=int, help="simulate only the first N points")
    p.add_argument("--workers", type=int, default=4, help="parallel processes (default: 4)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", dest="changes",
                   help="change one setting of configs/simulator.yaml; repeatable")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if (args.folder / STRESSES_FILE).exists():
        raise SystemExit(f"{args.folder} holds stresses already. If this step was interrupted, delete them")
    cfg = SimulatorConfig.from_yaml(**parse_key_values(args.changes))
    points = load_points(args.folder)
    if args.first is not None:
        if not 0 < args.first <= len(points):
            raise SystemExit(f"--first must be between 1 and {len(points)}, got {args.first}")
        points = points.head(args.first)
    git = git_describe()   # the code this simulation starts with
    start = time.time()
    stresses = simulate_many(points, args.workers, cfg)
    seconds = time.time() - start
    save_stresses(args.folder, stresses)
    write_json(args.folder / SIMULATION_INFO, {
        "created": f"{datetime.now():%Y-%m-%dT%H:%M:%S}", "simulated": len(points),
        "simulator": cfg.to_dict(), "workers": args.workers, "seconds": round(seconds, 1),
        "git": git, "versions": package_versions()})
    print(f"{len(points)} simulations in {seconds:.0f} s, maximal stress {stresses.min():.0f} to "
          f"{stresses.max():.0f} kPa")


if __name__ == "__main__":
    main()
