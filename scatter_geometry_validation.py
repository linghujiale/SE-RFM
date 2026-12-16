"""Compare accelerated exact source checks on the independent scattering benchmark."""

import argparse
import json
from pathlib import Path

from .bench import SEEDS
from .scatter import INCIDENCES, evaluate, fit
from .scatter_efficiency import audit as audit_equal_budget


def configurations(earlier, narrow):
    cases = []
    screening = {"star": (96, 36, 18), "kite": (96, 60, 32)}
    for geometry in ("star", "kite", "cluster"):
        recorded = narrow if geometry == "cluster" else earlier
        chosen = next(row for row in recorded if row["geometry"] == geometry and row["variant"] == "speed-and-accuracy")
        for angle in INCIDENCES:
            for repeat, seed in enumerate(SEEDS):
                common = dict(problem="plane", geometry=geometry, k=80, angle=angle, seed=seed,
                              fast_table=True, analytic_source_checks=True)
                control = dict(common, method="fixed_corrected", budgets=[160, 180, 200, 220, 240, 320, 360],
                               variant="standard-fixed")
                matched = {key: chosen[key] for key in ("trace_oversampling", "arclength") if key in chosen}
                prior = {**chosen, **common, "variant": "speed-and-accuracy"}
                group = [control, dict(control, **matched, budgets=[180], variant="matched-fixed"), prior]
                if geometry in screening:
                    broad, limit, rows = screening[geometry]
                    group.append(dict(prior, shortlist=broad, screened_width=limit, screened_rows=rows,
                                      variant="accuracy"))
                # Include two additional budget points so the error-time comparison
                # can use measured Pareto points as well as the equal-budget check.
                group.extend(dict(prior, budgets=[budget], variant=f"adaptive-{budget}") for budget in (160, 200))
                shift = repeat % len(group)
                cases.extend(group[shift:] + group[:shift])
    return cases


def audit(payload):
    at_180 = {**payload, "runs": [run for run in payload["runs"]
                                   if any(r["budget"] == 180 for r in run["measurements"])]}
    paired = audit_equal_budget(at_180)
    paired["all_runs"] = len(payload["runs"])
    pareto = {}
    for group in payload["aggregate"]:
        spec = group["configuration"]
        key = spec["geometry"], spec["k"], spec["angle"]
        stats = group["statistics"]
        assert tuple(sorted(group["seeds"])) == SEEDS
        pareto.setdefault(key, []).append(dict(
            variant=spec["variant"], budget=spec["budget"], dof=stats["dof"]["median"],
            error=stats["rel_hk1"]["median"], seconds=stats["time_total_s"]["median"],
            ref_diff=stats["ref_diff"]["median"]))
    reports = []
    for (geometry, k, angle), points in pareto.items():
        fixed = [r for r in points if r["variant"] == "standard-fixed"]
        for row in points:
            if row["variant"] in ("standard-fixed", "matched-fixed"):
                continue
            above_gap = row["error"] > row["ref_diff"]
            dominated = [r for r in fixed if above_gap and row["error"] <= r["error"]
                         and row["seconds"] < r["seconds"]]
            faster_fixed = [r for r in fixed if r["seconds"] <= row["seconds"] and r["error"] <= row["error"]]
            reports.append(dict(geometry=geometry, k=k, angle=angle, adaptive=row,
                                dominated_fixed=dominated, faster_fixed=faster_fixed))
    paired["measured_error_time"] = reports
    return paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.audit:
        payload = json.loads(args.audit.read_text(encoding="utf-8"))
        (args.qa / "scatter-geometry-validation-audit.json").write_text(json.dumps(audit(payload), indent=2),
                                                                      encoding="utf-8")
        raise SystemExit
    earlier = json.loads((args.qa / "scatter-efficiency-config.json").read_text(encoding="utf-8"))
    narrow = json.loads((args.qa / "scatter-gap-confirmation-config.json").read_text(encoding="utf-8"))
    (args.qa / "scatter-geometry-validation-config.json").write_text(json.dumps(configurations(earlier, narrow), indent=2),
                                                                   encoding="utf-8")
