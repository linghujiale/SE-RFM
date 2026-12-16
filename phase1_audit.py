"""Check Phase 1 data coverage and report numerical acceptance criteria separately."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from .bench import SEEDS
from .scatter import INCIDENCES, MECHANISM_METHODS, SCATTER_CASES, SCATTER_METHODS


def read(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def metric(group, name):
    return group["statistics"][name]["median"]


def audit(root):
    file = read(root, "exp_mechanisms_final")
    main = [g for g in file["aggregate"] if not g["configuration"].get("audit")]
    normal = {(g["configuration"]["method"], g["configuration"]["budget"]): g for g in main}
    assert {(m, n) for m in MECHANISM_METHODS for n in (60, 120, 180)} == set(normal)
    assert all(tuple(sorted(g["seeds"])) == SEEDS for g in file["aggregate"])
    defect = max(r["energy_identity_defect"] for run in file["runs"] for r in run["measurements"])
    minimum = {ratio: min(r["measurements"][-1]["min_enforced_ratio"] for r in file["runs"]
                         if r["configuration"].get("bridge") == ratio) for ratio in (.25, .50, .80)}
    mechanism = []
    for budget in (120, 180):
        current = normal["coupled", budget]
        for method in ("uniform", "maximum", "coverage"):
            baseline = normal[method, budget]
            mechanism.append({"budget": budget, "control": method,
                              "error_gain": metric(baseline, "rel_hk1") / metric(current, "rel_hk1"),
                              "condition_gain": metric(baseline, "cond2") / metric(current, "cond2")})

    scattering = read(root, "exp_complex_scatter")
    fem = read(root, "exp_fem_scatter")
    fem_conditions = read(root, "exp_fem_scatter_condition")
    serial = read(root, "exp_scatter_serial_timing")
    runs = scattering["runs"]
    expected = {(g, k, a, method, seed) for g, wave in SCATTER_CASES.items() for k in wave for a in INCIDENCES
                for method in SCATTER_METHODS for seed in (SEEDS if method not in ("outgoing", "fixed_corrected") else (None,))}
    assert {(c["geometry"], c["k"], c["angle"], c["method"], c.get("seed")) for c in (r["configuration"] for r in runs)} == expected
    required = {"rel_l2", "rel_hk1", "cond2", "inner_rms", "outer_rms_over_k", "eff_rank", "dof", "peak_rss_mib",
                "time_total_s", "time_select_s", "time_assemble_s", "time_solve_s", "ref_diff", "evaluation_grid"}
    assert all(required <= set(row) and row["ref_diff"] > 0 for run in runs for row in run["measurements"])
    mesh_key = lambda c: (c["geometry"], c["k"], c["degree"], c["h"])
    estimates = {mesh_key(run["configuration"]): run["measurements"][0] for run in fem_conditions["runs"]}
    assert len(estimates) == 54 and len(fem["runs"]) == 108
    cases = {(g, k, degree, h, angle) for g, wave in SCATTER_CASES.items() for k in wave
             for degree in (3, 5) for h in (.13, .09, .065) for angle in INCIDENCES}
    assert cases == {(*mesh_key(r["configuration"]), r["configuration"]["angle"]) for r in fem["runs"]}
    assert set(estimates) == {c[:-1] for c in cases}
    mesh_retries = []
    for run in fem["runs"]:
        c, row = run["configuration"], run["measurements"][0]
        check = estimates[mesh_key(c)]
        assert required <= set(row) and row["ref_diff"] > 0
        assert check["dof"] == row["dof"] and check["cond2"] >= 1
        assert check["actual_mesh_size"] == row.get("actual_mesh_size", c["h"])
        if row.get("mesh_attempts", 1) > 1:
            mesh_retries.append({**c, "actual_mesh_size": check["actual_mesh_size"], "attempts": check["mesh_attempts"]})
    tuned = read(root, "exp_scatter_depth_validation")
    assert {(c["geometry"], c["k"], c["angle"], "coupled", c["seed"])
            for c in (r["configuration"] for r in tuned["runs"])} == {v for v in expected if v[3] == "coupled"}
    assert all(required <= set(row) and row["ref_diff"] > 0 for run in tuned["runs"] for row in run["measurements"])
    calibrated = [{**group, "configuration": {**group["configuration"], "method": "coupled_tuned"}} for group in tuned["aggregate"]]
    refs = scattering["aggregate"] + fem["aggregate"] + calibrated
    comparisons = []
    matched_cost = []
    for g, wave in SCATTER_CASES.items():
        for k in wave:
            for angle in INCIDENCES:
                all_cases = [r for r in refs if (r["configuration"]["geometry"], r["configuration"]["k"], r["configuration"]["angle"]) == (g, k, angle)]
                baseline = {r["configuration"]["budget"]: r for r in all_cases if r["configuration"]["method"] == "fixed_corrected"}
                adaptive = [r for r in all_cases if r["configuration"]["method"] in ("coupled", "joint", "coupled_tuned")]
                elements = [r for r in all_cases if r["configuration"]["method"] in ("q3", "q5")]
                assert len(elements) == 6
                mesh_gap = metric(all_cases[0], "ref_diff")
                for trial in adaptive:
                    error, cost = metric(trial, "rel_hk1"), metric(trial, "time_total_s")
                    slower = [control for control in baseline.values() if metric(control, "rel_hk1") >= error
                              and metric(control, "time_total_s") > cost]
                    if slower and error > mesh_gap:
                        matched_cost.append({"geometry": g, "k": k, "angle": angle, "method": trial["configuration"]["method"],
                                             "budget": trial["configuration"]["budget"],
                                             "best_time_gain": max(metric(v, "time_total_s") / cost for v in slower)})
                for b in (180, 360):
                    control = baseline[b]
                    for trial in (r for r in adaptive if r["configuration"]["budget"] == b):
                        trial_error, trial_time = metric(trial, "rel_hk1"), metric(trial, "time_total_s")
                        base_error, base_time = metric(control, "rel_hk1"), metric(control, "time_total_s")
                        comparisons.append({"geometry": g, "k": k, "angle": angle, "budget": b,
                                            "method": trial["configuration"]["method"], "error_gain": base_error / trial_error,
                                            "time_gain": base_time / trial_time, "reference_mesh_gap": mesh_gap,
                                            "resolved": min(base_error, trial_error) > mesh_gap,
                                            "matched_dof": metric(trial, "dof") == metric(control, "dof") == b,
                                            "fem_order_advantage": any(metric(v, "rel_hk1") >= trial_error
                                                and metric(v, "dof") >= 10 * metric(trial, "dof")
                                                and metric(v, "time_total_s") >= 10 * trial_time for v in elements)})

    cert = read(root, "exp_star_certificate")["runs"][0]["measurements"]
    certificate_ok = all(r["absolute_hk1"] < r["eta"] for r in cert) and cert[-1]["certified_stop"]
    reuse = read(root, "exp_scatter_reuse")
    pairs = {(r["configuration"]["method"], r["configuration"]["seed"]): r["measurements"][-1] for r in reuse["runs"]}
    assert {(m, s) for m in ("restart", "reuse") for s in SEEDS} == set(pairs)
    gains, rcs_differences = [], []
    for seed in SEEDS:
        a, b = [pairs[m, seed] for m in ("restart", "reuse")]
        assert len(a["angles"]) == len(b["angles"]) == 36 and a["angles"] == b["angles"]
        gains.append(a["time_total_s"] / b["time_total_s"])
        left, right = np.array(a["rcs_by_angle"]), np.array(b["rcs_by_angle"])
        rcs_differences.append(float(np.linalg.norm(left - right) / np.linalg.norm(left)))
    pass_rate = {g: sum(r["geometry"] == g and r["error_gain"] >= 10 and r["time_gain"] >= 1
                       and r["matched_dof"] and r["resolved"]
                       for r in comparisons) for g in SCATTER_CASES}
    timing = {}
    for r in serial["aggregate"]:
        g = r["configuration"]
        if g["budget"] == 180:
            assert tuple(sorted(r["seeds"])) == SEEDS
            timing[g["geometry"], g["angle"], g["method"]] = metric(r, "time_total_s")
    assert len(timing) == 12
    serial_overhead = [{"geometry": g, "angle": a, "adaptive_over_fixed":
                        timing[g, a, "coupled"] / timing[g, a, "fixed_corrected"]}
                       for g in SCATTER_CASES for a in INCIDENCES]
    return {"energy_defect_max": defect, "energy_gate": defect < 1e-14, "bridge_minima": minimum,
            "bridge_gate": all(value >= ratio - 1e-12 for ratio, value in minimum.items()),
            "mechanism": mechanism, "mechanism_gate": all(r["error_gain"] >= 10 and r["condition_gain"] > 1 for r in mechanism),
            "scattering": comparisons, "scatter_pareto_order_count": pass_rate,
            "scatter_serial_timing_180": serial_overhead,
            "scatter_matched_error_time_gain": matched_cost,
            "fem_mesh_retries": mesh_retries, "fem_condition_count": len(estimates),
            "fem_order_advantage_count": sum(r["fem_order_advantage"] for r in comparisons),
            "certificate_gate": certificate_ok, "certificate_stop_columns": cert[-1]["dof"],
            "reuse_speedup_median": median(gains), "reuse_rcs_median_relative_difference": median(rcs_differences)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.results), indent=2, allow_nan=False) + "\n", encoding="utf-8")
