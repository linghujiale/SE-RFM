"""Freeze settings from calibration traces and confirm them against independent field references."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean

from .scatter import SCATTER_CASES, INCIDENCES, evaluate, fit
from .bench import SEEDS
from .runner import THREAD_ENV


CALIBRATIONS = ("optimized", "balanced", "arclength")


def choices(directory):
    recipes = {}
    for geometry in SCATTER_CASES:
        options = []
        for label in CALIBRATIONS:
            payload = json.loads((directory / f"scatter-{label}-result.json").read_text(encoding="utf-8"))
            control, adaptive = {}, {}
            for run in payload["runs"]:
                case = run["configuration"]
                if case["geometry"] != geometry:
                    continue
                measurement = run["measurements"][-1]
                if case["design"] == "fixed-density":
                    control[case["angle"]] = measurement
                elif case["method"] == "coupled":
                    config = {key: val for key, val in case.items() if key not in ("seed", "angle", "k")}
                    adaptive.setdefault(json.dumps(config, sort_keys=True), {})[case["angle"]] = measurement
            for key, rows in adaptive.items():
                if sorted(rows) != sorted(control) or any(r["dof"] != 180 for r in rows.values()):
                    continue
                gains = [control[angle]["inner_rms"] / row["inner_rms"] for angle, row in rows.items()]
                speeds = [control[angle]["time_total_s"] / row["time_total_s"] for angle, row in rows.items()]
                options.append(dict(configuration=json.loads(key), calibration=label, minimum_error_gain=min(gains),
                                    typical_error_gain=geometric_mean(gains), minimum_time_gain=min(speeds),
                                    typical_time_gain=geometric_mean(speeds)))

        def initial_score(option):
            return min(option["minimum_error_gain"] / 10., option["minimum_time_gain"])

        fastest = max(options, key=initial_score)
        most_accurate = max(options, key=lambda option: option["minimum_error_gain"])
        recipes[geometry] = {"speed_and_accuracy": fastest, "accuracy": most_accurate}
    return recipes


def confirmation(recipes, representative_only):
    settings = []
    for geometry, wave in SCATTER_CASES.items():
        for k in ((80,) if representative_only else wave):
            for angle in INCIDENCES:
                for repeat, seed in enumerate(SEEDS):
                    common = dict(problem="plane", geometry=geometry, k=k, angle=angle, seed=seed, fast_table=True)
                    control = dict(common, method="fixed_corrected", budgets=[180], variant="standard-fixed")
                    paired = [control]
                    deployed = recipes[geometry]["speed_and_accuracy"]["configuration"]
                    matched = {key: deployed[key] for key in ("trace_oversampling", "arclength", "row_factor", "min_rows",
                                                            "reduce_rows") if key in deployed}
                    if "trace_oversampling" in matched:
                        paired.append(dict(control, **matched, variant="matched-fixed"))
                    paired.append({**deployed, **common, "variant": "speed-and-accuracy"})
                    accurate = recipes[geometry]["accuracy"]["configuration"]
                    if k == 80 and accurate != deployed:
                        paired.append({**accurate, **common, "variant": "accuracy"})
                    shift = repeat % len(paired)
                    settings.extend(paired[shift:] + paired[:shift])
    return settings


def audit(payload):
    groups = {}
    evaluation_grids = {}
    for run in payload["runs"]:
        row = run["configuration"]
        key = (row["geometry"], row["k"], row["angle"], row["variant"], row["seed"])
        assert key not in groups
        assert run["thread_limits"] == dict.fromkeys(THREAD_ENV, "1")
        measurement = next(r for r in run["measurements"] if r["budget"] == 180)
        assert measurement["ref_diff"] > 0
        grid = measurement["evaluation_grid"]
        assert grid == evaluation_grids.setdefault(key[:3], grid)
        assert grid["sha256_float64"] not in (measurement["fit_grid"]["sha256_float64"],
                                             measurement["probe_grid"]["sha256_float64"])
        groups[key] = measurement

    aggregates = {}
    for group in payload["aggregate"]:
        c = group["configuration"]
        if c["budget"] == 180:
            assert tuple(sorted(group["seeds"])) == SEEDS
            key = (c["geometry"], c["k"], c["angle"], c["variant"])
            aggregates[key] = group["statistics"]

    results = []
    for (geometry, k, angle, variant), trial in aggregates.items():
        if variant not in ("speed-and-accuracy", "accuracy"):
            continue
        case = (geometry, k, angle)
        field = "rel_hk1"
        trial_error = trial[field]["median"]
        trial_time = trial["time_total_s"]["median"]
        gap = trial["ref_diff"]["median"]
        for baseline in ("standard-fixed", "matched-fixed"):
            if (*case, baseline) not in aggregates:
                continue
            fixed = aggregates[(*case, baseline)]
            fixed_error = fixed[field]["median"]
            gain = fixed_error / trial_error
            speedup = fixed["time_total_s"]["median"] / trial_time
            assert gap == fixed["ref_diff"]["median"]
            both_above_gap = min(trial_error, fixed_error) > gap
            full_budget = trial["dof"]["min"] == trial["dof"]["max"] == fixed["dof"]["median"] == 180
            pairs_faster = sum(groups[(*case, variant, s)]["time_total_s"] < groups[(*case, baseline, s)]["time_total_s"]
                               for s in SEEDS)
            results.append(dict(geometry=case[0], k=case[1], angle=case[2], variant=variant, baseline=baseline,
                                trial_rel_hk1=trial_error, fixed_rel_hk1=fixed_error, trial_time=trial_time,
                                fixed_time=fixed["time_total_s"]["median"], ref_diff=gap, gain=gain,
                                speedup=speedup, pairs_faster=pairs_faster, resolved=both_above_gap,
                                full_budget=full_budget,
                                passes=gain >= 10 and speedup > 1 and both_above_gap and full_budget))
    return {"runs": len(payload["runs"]), "comparisons": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--audit", type=Path, help="Audit the result instead of freezing settings")
    parser.add_argument("--representative-only", action="store_true")
    args = parser.parse_args()
    if args.audit is not None:
        payload = json.loads(args.audit.read_text(encoding="utf-8"))
        (args.qa / "scatter-efficiency-audit.json").write_text(json.dumps(audit(payload), indent=2), encoding="utf-8")
        raise SystemExit
    recipes = choices(args.qa)
    for filename, data in (("scatter-efficiency-recipes.json", recipes),
                           ("scatter-efficiency-config.json", confirmation(recipes, args.representative_only))):
        (args.qa / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
