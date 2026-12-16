"""Calibrate sampled trace screening before exact orthogonal source selection."""

import argparse
import json
from pathlib import Path

from . import scatter_calibration
from .scatter_compact import stability_configurations


fit = scatter_calibration.fit
evaluate = scatter_calibration.evaluate


def calibration_cases(recipes):
    cases = []
    for geometry in ("star", "kite", "cluster"):
        simple = recipes[geometry]["speed_and_accuracy"]["configuration"]
        if geometry == "cluster":
            simple = next(c for c in stability_configurations() if
                          c["method"] == "coupled" and c["novelty"] == 1e-3
                          and c["trace_oversampling"] == 1.2 and c["shortlist"] == 112)
        alternatives = ((36, 18, False), (48, 24, False), (60, 32, False),
                        (36, 24, True), (48, 32, True), (60, 48, True))
        if geometry == "cluster":
            alternatives += ((48, 40, False), (72, 56, True), (72, 80, False))
        for angle, seed in ((.67, 113), (1.49, 127)):
            base = {**simple, "geometry": geometry, "angle": angle, "seed": seed, "k": 80}
            fixed = dict(problem="plane", geometry=geometry, k=80, angle=angle, seed=seed,
                         method="fixed_corrected", budgets=[180], fast_table=True, design="fixed-density")
            matched = {key: base[key] for key in ("trace_oversampling", "arclength") if key in base}
            cases.extend([fixed, {**fixed, **matched, "design": "fixed-matched"},
                          {**base, "design": "unscreened"}])
            for limit, rows, corrected in alternatives:
                broad = max(base["shortlist"], 96 if geometry != "cluster" else 144)
                cases.append({**base, "design": "screened", "shortlist": broad, "screened_width": limit,
                              "screened_rows": rows, "corrected_screen": corrected})
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(calibration_cases(json.loads(args.recipes.read_text(encoding="utf-8"))), indent=2),
                        encoding="utf-8")
