"""Verify the prescribed Phase 1 comparisons across all three obstacle families."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .phase1_audit import audit as audit_original, metric, read
from .scatter import SCATTER_CASES
from .scatter_geometry_validation import audit as audit_analytic


def finite_element_witnesses(root, accelerated):
    controls = defaultdict(list)
    for group in read(root, "exp_fem_scatter")["aggregate"]:
        c = group["configuration"]
        controls[c["geometry"], c["k"], c["angle"]].append(group)

    sources = (read(root, "exp_complex_scatter"), read(root, "exp_scatter_depth_validation"), accelerated)
    witnesses = defaultdict(list)
    for suite in sources:
        for group in suite["aggregate"]:
            c = group["configuration"]
            if c["method"] not in ("coupled", "joint"):
                continue
            key = c["geometry"], c["k"], c["angle"]
            error, seconds, dof, gap = (metric(group, x) for x in ("rel_hk1", "time_total_s", "dof", "ref_diff"))
            if error <= gap:
                continue
            for reference in controls[key]:
                ref_error, ref_seconds, ref_dof = (metric(reference, x) for x in ("rel_hk1", "time_total_s", "dof"))
                time_gain, dof_gain = ref_seconds / seconds, ref_dof / dof
                if ref_error - error > 2 * gap and min(time_gain, dof_gain) >= 10.:
                    degree = reference["configuration"]["method"]
                    witnesses[c["geometry"], degree].append(dict(
                        k=c["k"], angle=c["angle"], method=c.get("variant", c["method"]), dof=dof, error=error, seconds=seconds,
                        fem_error=ref_error, fem_seconds=ref_seconds, fem_dof=ref_dof, ref_diff=gap,
                        dof_gain=dof_gain, time_gain=time_gain))
    return {g: {degree: {"count": len(witnesses[g, degree]),
                         "example": max(witnesses[g, degree], key=lambda row: min(row["dof_gain"], row["time_gain"]))
                         if witnesses[g, degree] else None}
                for degree in ("q3", "q5")} for g in SCATTER_CASES}


def phase1_gate(root):
    original = audit_original(root)
    accelerated = read(root, "exp_scatter_geometry_validation")
    measured = audit_analytic(accelerated)
    fixed = {g: [r for r in measured["comparisons"] if r["geometry"] == g
                 and r["baseline"] == "standard-fixed" and r["passes"]] for g in SCATTER_CASES}
    elements = finite_element_witnesses(root, accelerated)
    required = dict(mechanism=original["mechanism_gate"], energy=original["energy_gate"],
                    safeguard=original["bridge_gate"], stopping=original["certificate_gate"],
                    angular_reuse=original["reuse_speedup_median"] > 1.,
                    fixed_corrected_all_geometries=all(fixed.values()),
                    both_fem_degrees_all_geometries=all(record["count"] > 0 for row in elements.values()
                                                       for record in row.values()))
    return dict(passes=all(required.values()), required=required, standard_fixed_matches=fixed, fem_matches=elements,
                matched_compact_passes=sum(r["passes"] for r in measured["comparisons"] if r["baseline"] == "matched-fixed"),
                energy_defect=original["energy_defect_max"], reuse_speedup=original["reuse_speedup_median"],
                stop_columns=original["certificate_stop_columns"], accelerated_runs=measured["all_runs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = phase1_gate(args.results)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if not result["passes"]:
        raise SystemExit(1)
