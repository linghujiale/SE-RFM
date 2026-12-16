"""Cross-check the independent accuracy and same-trajectory Phase 2 requirements."""

import argparse
import json
from pathlib import Path
from statistics import median

from .bench import SEEDS
from .poisson3d_problem import LEVELS
from .poisson3d_rfm import METHODS as RFM_METHODS
from .poisson3d_solvers import METHODS as SOLVER_METHODS


def read_runs(directory, stems):
    return [run for stem in stems
            for run in json.loads((directory / f"{stem}.json").read_text(encoding="utf-8"))["runs"]]


def solver_results(directory):
    direct = [run for run in read_runs(directory, ("exp_poisson3d_solvers_level1", "exp_poisson3d_solvers_level2"))
              if run["configuration"]["method"] in ("svd", "qr", "lsqr")]
    replayed = read_runs(directory, ("exp_poisson3d_solvers_lower_replay", "exp_poisson3d_solvers_level3"))
    return direct + replayed


def final_rows(runs, with_ratio=False):
    table = {}
    for run in runs:
        config = run["configuration"]
        key = (config["level"], config["seed"], config["method"])
        if with_ratio:
            key += (config["oversampling"],)
        if key in table:
            raise ValueError(f"Duplicate final configuration {key}")
        row = run["measurements"][-1]
        if row["dof"] != config["m"]:
            raise ValueError(f"Configuration {key} failed to reach {config['m']} columns")
        table[key] = row
    return table


def solver_comparison(records, level, methods=SOLVER_METHODS):
    summary = {}
    for seed in SEEDS:
        same = [r for (i, s, _, _), r in records.items() if (i, s) == (level, seed)]
        if len({r["trajectory_sha256"] for r in same}) != 1:
            raise ValueError(f"Solvers in level {level}, seed {seed} replayed different trajectories")
    for method in methods:
        data = [records[level, seed, method, 3.] for seed in SEEDS]
        summary[method] = {field: median(row[field] for row in data)
                           for field in ("rel_h1", "relative_fit_residual", "time_total_s", "peak_rss_mib")}
    count, qr, svd = (summary[method] for method in ("count", "qr", "svd"))
    conditions = [records[level, seed, "svd", 3.]["cond2"] for seed in SEEDS]
    differences = {control: max(abs(records[level, seed, "count", 3.]["rel_h1"]
                                    / records[level, seed, control, 3.]["rel_h1"] - 1.)
                                for seed in SEEDS) for control in ("qr", "svd")}
    return dict(solvers=summary, condition_from_svd=median(conditions), condition_range=[min(conditions), max(conditions)],
                count_vs_qr_time=qr["time_total_s"] / count["time_total_s"],
                count_vs_svd_rss_reduction=1. - count["peak_rss_mib"] / svd["peak_rss_mib"],
                max_paired_h1_disagreement=differences)


def audit(rfm_runs, solver_runs, fem_runs, stress_runs, additional_runs=(), milestone_runs=(), fused_runs=()):
    rfm = final_rows(rfm_runs)
    solver = final_rows(solver_runs, with_ratio=True)
    stress = final_rows(stress_runs, with_ratio=True)
    expected_rfm = {(level, seed, method) for level in range(1, 4) for seed in SEEDS for method in RFM_METHODS}
    expected_solver = {(level, seed, method, ratio) for level in range(1, 4) for seed in SEEDS
                       for method in SOLVER_METHODS for ratio in ((1.5, 2., 3., 4.) if method == "count" else (3.,))}
    if set(rfm) != expected_rfm or set(solver) != expected_solver:
        raise ValueError("Results do not yet contain all three scales, paired seeds and solver configurations")
    if set(stress) != {key for key in expected_solver if key[0] == 3}:
        raise ValueError("The high-condition largest scale requires all five paired seeds and solver configurations")
    milestone = final_rows(milestone_runs, with_ratio=True)
    if milestone and set(milestone) != {(3, seed, method, 3.) for seed in SEEDS for method in ("qr", "count")}:
        raise ValueError("Both milestone solvers require the same five high-condition trajectories")
    if any(row["trajectory_sha256"] != stress[key]["trajectory_sha256"] for key, row in milestone.items()):
        raise ValueError("The milestone comparison changed the high-condition Gaussian columns")
    fused = final_rows(fused_runs, with_ratio=True)
    fused_methods = ("svd", "qr", "count")
    if fused and set(fused) != {(3, seed, method, 3.) for seed in SEEDS for method in fused_methods}:
        raise ValueError("Fused-assembly timings require paired SVD, QR and CountSketch results")
    if any(row["trajectory_sha256"] != stress[key]["trajectory_sha256"] for key, row in fused.items()):
        raise ValueError("Fused assembly used a different stress trajectory")

    fem = [run["measurements"][-1] for run in fem_runs]
    if len(fem) < 3:
        raise ValueError("At least three computed FEM meshes are required")

    extra = [run["measurements"][-1] for run in additional_runs]
    grids = {row["evaluation_grid"]["sha256_float64"] for row in [*rfm.values(), *solver.values(),
                                                                   *stress.values(), *milestone.values(), *fused.values(),
                                                                   *fem, *extra]}
    if len(grids) != 1:
        raise ValueError("The independent field evaluation points differ between methods")

    scales = []
    for level, (rows, columns) in enumerate(LEVELS, start=1):
        error = {method: median(rfm[level, seed, method]["rel_h1"] for seed in SEEDS) for method in RFM_METHODS}
        gain = {method: error[method] / error["adaptive"] for method in ("uniform", "pou")}
        adaptive_time = median(rfm[level, seed, "adaptive"]["time_total_s"] for seed in SEEDS)
        adaptive_rss = median(rfm[level, seed, "adaptive"]["peak_rss_mib"] for seed in SEEDS)
        dominates_fem = [r["dof"] for r in fem if error["adaptive"] <= r["rel_h1"] and columns < r["dof"]
                         and (adaptive_time < r["time_total_s"] or adaptive_rss < r["peak_rss_mib"])]
        scales.append(dict(level=level, rows=rows, columns=columns, median_relative_h1=error,
                           gains_over_rfm=gain, **solver_comparison(solver, level), adaptive_fit_time=adaptive_time,
                           adaptive_peak_rss_mib=adaptive_rss, dominated_fem_dof=dominates_fem))
    extra_summary = None
    if extra:
        if tuple(sorted(run["configuration"]["seed"] for run in additional_runs)) != SEEDS:
            raise ValueError("The added memory comparison requires the same five seeds")
        extra_summary = {field: median(r[field] for r in extra) for field in ("dof", "rel_h1", "time_total_s", "peak_rss_mib")}
        extra_summary["dominated_fem_dof"] = [r["dof"] for r in fem if extra_summary["rel_h1"] <= r["rel_h1"]
                                              and extra_summary["dof"] < r["dof"]
                                              and (extra_summary["time_total_s"] < r["time_total_s"]
                                                   or extra_summary["peak_rss_mib"] < r["peak_rss_mib"])]
    comparison = {"all_checkpoints": solver_comparison(stress, 3)}
    if milestone:
        comparison["milestones"] = solver_comparison(stress | milestone, 3)
    if fused:
        comparison["fused_assembly"] = solver_comparison(fused, 3, fused_methods)
    def qualifies(profile):
        return (1e11 <= profile["condition_range"][0] <= profile["condition_range"][1] <= 1e13
                and profile["count_vs_qr_time"] >= 3.5 and profile["count_vs_svd_rss_reduction"] >= .35
                and max(profile["max_paired_h1_disagreement"].values()) <= .005)

    eligible = [name for name, profile in comparison.items() if qualifies(profile)]
    largest = comparison[eligible[0] if eligible else "all_checkpoints"]
    efficient = bool(extra_summary and extra_summary["rel_h1"] <= 1e-5 and extra_summary["dominated_fem_dof"])
    checks = dict(rfm_100fold_all_levels=all(min(s["gains_over_rfm"].values()) >= 100 for s in scales),
                  largest_condition_near_1e12=1e11 <= largest["condition_range"][0] <= largest["condition_range"][1] <= 1e13,
                  largest_solver_agreement=max(largest["max_paired_h1_disagreement"].values()) <= .005,
                  largest_time_gain=largest["count_vs_qr_time"] >= 3.5,
                  largest_rss_reduction=largest["count_vs_svd_rss_reduction"] >= .35,
                  competitive_at_1e5=efficient or any(s["median_relative_h1"]["adaptive"] <= 1e-5
                                                       and s["dominated_fem_dof"] for s in scales))
    return dict(passes=all(checks.values()), checks=checks, scales=scales, stress_largest=largest,
                stress_comparisons=comparison, qualifying_replay_schedules=eligible, efficient=extra_summary,
                fem_meshes=len(fem), fem_best_relative_h1=min(r["rel_h1"] for r in fem))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--additional", help="Additional paired accuracy and memory comparison result stem")
    parser.add_argument("--milestone", help="Paired high-condition milestone comparison result stem")
    parser.add_argument("--fused", help="Paired high-condition fused assembly comparison result stem")
    args = parser.parse_args()
    result = audit(read_runs(args.results, ("exp_poisson3d_level1", "exp_poisson3d_upper")),
                   solver_results(args.results),
                   read_runs(args.results, ("exp_poisson3d_fem",)),
                   read_runs(args.results, ("exp_poisson3d_solvers_stress",)),
                   read_runs(args.results, (args.additional,)) if args.additional else (),
                   read_runs(args.results, (args.milestone,)) if args.milestone else (),
                   read_runs(args.results, (args.fused,)) if args.fused else ())
    (args.qa / "phase2-gate.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
