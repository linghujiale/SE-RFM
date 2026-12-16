"""Compare source marking for plane-wave scattering by a nonconvex obstacle."""

import argparse
import json
from pathlib import Path

import numpy as np

from exp5_impedance_ellipse import BUDGETS, OUTER_RADIUS, run_case


MEAN_RADIUS = 0.22
LOBING = 0.22
EVALUATION_SHAPE = (40, 320)
METHODS = ("mfs", "top_residual", "coverage", "safeguarded")
MFS_TIMING_REPEATS = 3


def trilobe_boundary(theta):
    """Return the radius and derivative of the exact sound-soft boundary."""
    radius = MEAN_RADIUS * (1 + LOBING * np.cos(3 * theta))
    derivative = -3 * MEAN_RADIUS * LOBING * np.sin(3 * theta)
    return radius, derivative


def trilobe_reference_levels(k):
    return [
        (max(12, 2 * k // 5), max(64, 13 * k // 5)),
        (max(18, 3 * k // 5), max(96, 39 * k // 10)),
        (max(24, 4 * k // 5), max(128, 26 * k // 5)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", default=[60, 80])
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/exp6_impedance_trilobe.json"))
    args = parser.parse_args()
    if args.seeds < 1 or min(args.k) < 1 or len(set(args.k)) != len(args.k):
        parser.error("Specify positive, distinct wavenumbers and at least one seed.")

    results = {
        "geometry": {"mean_radius": MEAN_RADIUS, "lobing": LOBING, "outer_radius": OUTER_RADIUS},
        "evaluation_shape": EVALUATION_SHAPE,
        "feature_budgets": BUDGETS[:3] if args.quick else BUDGETS,
        "mfs_timing_repeats": MFS_TIMING_REPEATS,
        "seeds": args.seeds,
        "quick": args.quick,
        "cases": [],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pending = args.output.with_suffix(".json.tmp")
    for k in args.k:
        print(f"k={k}: start", flush=True)
        levels = None if args.quick else trilobe_reference_levels(k)
        case = run_case(k, args.seeds, args.quick, methods=METHODS,
                        radial_boundary=trilobe_boundary, evaluation_shape=EVALUATION_SHAPE,
                        reference_levels=levels, mfs_timing_repeats=MFS_TIMING_REPEATS)
        results["cases"].append(case)
        pending.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        pending.replace(args.output)
        gaps = [100 * angle["reference_gap"]["rel_hk1"] for angle in case["angles"]]
        print(f"k={k}: done; relative Hk1 reference gaps ({gaps[0]:.3f}%, {gaps[1]:.3f}%)",
              flush=True)


if __name__ == "__main__":
    from cicp_entry import run_revised

    if not run_revised("trilobe"):
        main()
