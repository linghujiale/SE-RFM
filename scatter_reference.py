"""Generate two independent Q7 resolutions and a 36-incidence kite reference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .scatter import SCATTER_CASES
from .scatter_geometry import periodic_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--geometry", choices=tuple(SCATTER_CASES), nargs="*")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    config = []
    for geometry in args.geometry or SCATTER_CASES:
        for k in SCATTER_CASES[geometry]:
            angles = [.30, 1.05]
            if args.reuse and geometry == "kite" and k == 80:
                angles.extend(periodic_grid(36).tolist())
            for label, size in (("coarse", min(.09, 6.4 / k)), ("fine", min(.060, 4.4 / k))):
                config.append((geometry, k, label, size, angles))

    def compute(case):
        geometry, k, label, size, angles = case
        output = args.directory / f"{geometry}-{k}-q7-{label}.npz"
        if output.is_file():
            with np.load(output) as data:
                if data["degree"] == 7 and data["size"] == size and np.array_equal(data["angles"], angles):
                    return None
        command = [sys.executable, "-m", "experiments.cicp_validation.scatter_fem", geometry, str(k), "--degree", "7",
                   "--size", str(size), "--out", str(output), "--angles", *(str(a) for a in angles)]
        return subprocess.run(command, env=os.environ | {key: "1" for key in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}, check=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(compute, config))


if __name__ == "__main__":
    main()
