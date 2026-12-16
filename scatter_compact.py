"""Calibrate fitted trace counts and shortlists on separate incidences."""

from .scatter_calibration import evaluate, fit
from .scatter_depth_validation import configurations as reference_configurations


CALIBRATION = ((.67, 113), (1.49, 127))
BUDGETS = (120, 160, 180)


def configurations():
    settings = {}
    for spec in reference_configurations():
        if spec["k"] == 80:
            settings[spec["geometry"]] = spec
    cases = []
    for geometry, spec in settings.items():
        lists = ((36, 12), (60, 16), (96, 16)) if geometry != "cluster" else ((64, 16), (112, 16), (176, 12))
        for angle, seed in CALIBRATION:
            base = dict(spec, angle=angle, seed=seed, budgets=BUDGETS)
            cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
            cases.append(dict(base, design="adaptive-density"))
            for ratio in (1.20, 1.45, 1.75):
                cases.append(dict(base, method="fixed_corrected", design="fixed-compact", trace_oversampling=ratio))
                cases.extend(dict(base, design="adaptive-compact", trace_oversampling=ratio, shortlist=width, batch=batch)
                             for width, batch in lists)
    return cases


def optimized_configurations():
    variant_options = {
        "star": ((1.20, 60, 16), (1.20, 72, 18), (1.45, 60, 16), (1.45, 96, 16), (1.75, 96, 16)),
        "kite": ((1.20, 96, 16), (1.45, 36, 12), (1.45, 60, 16), (1.75, 36, 12), (1.75, 60, 16)),
        "cluster": ((1.20, 112, 16), (1.20, 136, 16), (1.20, 160, 12),
                    (1.35, 112, 16), (1.45, 176, 12), (1.60, 192, 16)),
    }
    settings = {spec["geometry"]: spec for spec in reference_configurations() if spec["k"] == 80}
    cases = []
    for geometry, spec in settings.items():
        for angle, seed in CALIBRATION:
            base = dict(spec, angle=angle, seed=seed, budgets=BUDGETS, fast_table=True)
            cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
            for ratio in (1.20, 1.45, 1.75, 2.40):
                cases.append(dict(base, method="fixed_corrected", design="fixed-compact", trace_oversampling=ratio))
            cases.append(dict(base, blas_scoring=True, design="adaptive-density"))
            for ratio, width, batch in variant_options[geometry]:
                option = dict(base, design="adaptive-compact", blas_scoring=True,
                              trace_oversampling=ratio, shortlist=width, batch=batch)
                cases.append(option)
                if geometry == "cluster" and ratio <= 1.45:
                    cases.append(dict(option, refit_oversampling=2.6, design="adaptive-refit"))
    return cases


def balanced_configurations():
    settings = {spec["geometry"]: spec for spec in reference_configurations() if spec["k"] == 80}
    cases = []
    for geometry, spec in settings.items():
        designs = ((1.20, 28, 16), (1.20, 42, 22), (1.20, 54, 24), (1.45, 28, 16), (1.45, 42, 22))
        if geometry == "cluster":
            designs = ((1.20, 42, 20), (1.20, 60, 24), (1.20, 80, 24), (1.35, 60, 24), (1.45, 80, 24))
        for angle, seed in CALIBRATION:
            base = dict(spec, angle=angle, seed=seed, budgets=(180,), fast_table=True, blas_scoring=True)
            cases.extend(dict(base, depth_balanced=True, trace_oversampling=ratio, shortlist=width, batch=batch,
                              coarse_ratio=initial, design="balanced", per_ring=per_ring)
                         for ratio, width, batch in designs
                         for initial, per_ring in ((spec["coarse_ratio"], 112), (1.75, 160)))
            cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
            for ratio in (1.20, 1.45, 1.75):
                cases.append(dict(base, method="fixed_corrected", design="fixed-compact", trace_oversampling=ratio))
    return cases


def arclength_configurations():
    settings = {spec["geometry"]: spec for spec in reference_configurations() if spec["k"] == 80}
    cases = []
    for geometry, spec in settings.items():
        designs = ((1.2, 40, 20, 1.75), (1.2, 54, 24, 1.75), (1.45, 54, 24, 1.75), (1.45, 68, 24, 1.35))
        if geometry == "cluster":
            designs = ((1.2, 72, 20, .75), (1.2, 92, 24, .95), (1.2, 112, 24, 1.25),
                       (1.45, 72, 20, 1.35), (1.45, 112, 20, .58), (1.45, 112, 20, 1.50))
        for angle, seed in CALIBRATION:
            base = dict(spec, angle=angle, seed=seed, budgets=(180,), fast_table=True, blas_scoring=True)
            cases.extend(dict(base, arclength=True, trace_oversampling=ratio, shortlist=width, batch=batch,
                              coarse_ratio=initial, coarse_layer=layer, design="arclength", per_ring=144)
                         for ratio, width, batch, initial in designs for layer in (1, 2))
            cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
            for ratio in (1.20, 1.45, 2.4):
                cases.append(dict(base, method="fixed_corrected", arclength=True,
                                  design="fixed-arclength", trace_oversampling=ratio))
    return cases


def gap_configurations():
    spec = next(s for s in reference_configurations() if s["geometry"] == "cluster" and s["k"] == 80)
    cases = []
    for angle, seed in CALIBRATION:
        base = dict(spec, angle=angle, seed=seed, budgets=BUDGETS, fast_table=True, blas_scoring=True)
        cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
        for ratio in (1.20, 1.60, 2.00):
            cases.append(dict(base, method="fixed_corrected", trace_oversampling=ratio, design="fixed-compact"))
        for ratio, width, batch in ((1.2, 112, 16), (1.6, 112, 16), (1.6, 152, 16), (2.0, 128, 16)):
            for bias, depth in ((0., 0.), (3., 0.), (6., 0.), (3., .7), (3., -.65)):
                cases.append(dict(base, design="gap", trace_oversampling=ratio, shortlist=width, batch=batch,
                                  gap_bias=bias, gap_depth=depth))
    return cases


def stability_configurations():
    spec = next(s for s in reference_configurations() if s["geometry"] == "cluster" and s["k"] == 80)
    cases = []
    for angle, seed in CALIBRATION:
        base = dict(spec, angle=angle, seed=seed, budgets=BUDGETS, fast_table=True, blas_scoring=True)
        cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
        for ratio in (1.20, 1.45, 1.75):
            cases.append(dict(base, method="fixed_corrected", trace_oversampling=ratio, design="fixed-compact"))
        for ratio, width, batch in ((1.20, 88, 16), (1.20, 112, 16), (1.45, 96, 16), (1.60, 152, 16), (1.75, 144, 24)):
            cases.extend(dict(base, design="novelty", trace_oversampling=ratio, shortlist=width, batch=batch, novelty=threshold)
                         for threshold in (1e-6, 1e-5, 1e-4, 1e-3))
    return cases


def stability_speed_configurations():
    spec = next(s for s in reference_configurations() if s["geometry"] == "cluster" and s["k"] == 80)
    designs = ((1.20, 80, 24, .58), (1.20, 96, 24, .58), (1.20, 112, 24, .58),
               (1.20, 96, 24, 1.10), (1.20, 112, 28, 1.10), (1.20, 112, 28, 1.35),
               (1.35, 96, 24, 1.10), (1.35, 112, 24, .58), (1.45, 112, 24, 1.35))
    cases = []
    for angle, seed in CALIBRATION:
        base = dict(spec, angle=angle, seed=seed, budgets=(180,), fast_table=True, blas_scoring=True, dense_trace_cache=True)
        cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
        for ratio, width, batch, initial in designs:
            cases.extend(dict(base, design="novelty-speed", trace_oversampling=ratio, shortlist=width, batch=batch,
                              coarse_ratio=initial, novelty=threshold)
                         for threshold in (.0004, .001, .0025))
    return cases


def stable_refit_configurations():
    previous = next(s for s in stability_configurations() if s["method"] == "coupled"
                    and s.get("novelty") == 1e-3 and s.get("trace_oversampling") == 1.2 and s.get("shortlist") == 112)
    cases = []
    for angle, seed in CALIBRATION:
        base = dict(previous, angle=angle, seed=seed, analytic_source_checks=True, fast_table=True)
        cases.append(dict(base, method="fixed_corrected", design="fixed-density"))
        cases.append(dict(base, design="stable-original"))
        for factor in ((1., 1., 1.), (1.25, 1., 1.), (1., 1.2, 1.2)):
            for selection in (1.2, 1.45):
                option = dict(base, design="stable-refit", trace_oversampling=selection, trace_row_factors=factor)
                for refit in (None, 1.75, 2.05):
                    cases.append(dict(option, refit_oversampling=refit))
        for shortlist, batch in ((80, 16), (96, 20), (112, 24)):
            cases.append(dict(base, design="stable-refit", shortlist=shortlist, batch=batch, refit_oversampling=1.75))
    return cases + [dict(case, k=45) for case in cases]
