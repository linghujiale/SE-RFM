"""Audit the four common-implementation 3D solver replays."""

import argparse
import json
from pathlib import Path
from statistics import median

from .bench import SEEDS
from .phase2_audit import final_rows, read_runs, solver_comparison
from .poisson3d_solvers import configurations


def audit(directory):
    runs = read_runs(directory, ("exp_poisson3d_unified",))
    fem = read_runs(directory, ("exp_poisson3d_fem", "exp_poisson3d_fem_refined"))
    manifest = {json.dumps(case, sort_keys=True) for case in configurations()}
    comparison = {}
    for profile in ("1", "2", "3", "3S"):
        selected = [run for run in runs if run["configuration"]["profile"] == profile]
        rows = final_rows(selected, with_ratio=True)
        level = selected[0]["configuration"]["level"]
        summary = solver_comparison(rows, level)
        summary["count_condition_estimate"] = median(rows[level, seed, "count", 3.]["cond_lsqr"] for seed in SEEDS)
        summary["count_iterations"] = {str(ratio): median(rows[level, seed, "count", ratio]["iters"] for seed in SEEDS)
                                       for ratio in (1.5, 2., 3., 4.)}
        comparison[profile] = summary

    def check_schedule(run):
        spec = run["configuration"]
        expected = [spec["m"]] if spec["method"] == "svd" else spec["solve_checkpoints"]
        return [row["dof"] for row in run["measurements"]] == expected

    refined = fem[-1]["measurements"][-1]
    largest = [comparison[name] for name in ("3", "3S")]
    checks = dict(
        all_measured_configurations=len(runs) == len(manifest) and
            {json.dumps(run["configuration"], sort_keys=True) for run in runs} == manifest,
        fused_checkpoints=all(check_schedule(run) for run in runs),
        single_thread_and_double=all(run["precision"] == "float64/complex128" and
                                     set(run["thread_limits"].values()) == {"1"} for run in runs + fem),
        evaluation_grid=len({row["evaluation_grid"]["sha256_float64"]
                             for run in runs + fem for row in run["measurements"]}) == 1,
        four_meshes=len(fem) == 4 and refined["dof"] == 250047 and refined["relative_residual"] < 1e-9,
        stress_condition=5e11 < comparison["3S"]["condition_from_svd"] < 7e11,
        same_field_error=all(max(entry["max_paired_h1_disagreement"].values()) <= 5e-7
                             for entry in comparison.values()),
        largest_time=all(entry["count_vs_qr_time"] >= 3.5 for entry in largest),
        largest_memory=all(entry["count_vs_svd_rss_reduction"] >= .4 for entry in largest),
    )
    return dict(passes=all(checks.values()), checks=checks, profiles=comparison,
                refined_fem={key: refined[key] for key in ("dof", "rel_h1", "time_total_s", "peak_rss_mib",
                                                           "relative_residual", "iters")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.results)
    (args.qa / "poisson-unified-gate.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return 0 if result["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
