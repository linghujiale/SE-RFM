"""Unified paired comparisons using a common collocation grid by geometry."""

from .bench import SEEDS
from .scatter import INCIDENCES, SCATTER_CASES, SCATTER_METHODS, evaluate, fit


def setup(geometry, k, angle, method, seed):
    settings = {
        "star": dict(depths=(.075,.22,.48),shortlist=72,batch=16,row_factor=.72,per_ring=224),
        "kite": dict(depths=(.12,.28,.55),shortlist=96,batch=12),
        "cluster": dict(depths=(.16,.36,.66),shortlist=192,batch=8,reduce_rows=True,coarse_ratio=.58),
    }
    spec = dict(problem="plane", geometry=geometry, k=k, angle=angle, method=method, seed=seed,
                budgets=[120,160,180,240,320,360], coarse_ratio=1.35, novelty=1e-8, min_rows=384,
                fast_table=True, analytic_source_checks=True, rank_one_scoring=True, dense_trace_cache=True)
    spec.update(settings[geometry])
    if method == "coverage":
        spec["stable_coverage"] = True
    if method == "joint":
        spec.update(cutoff_ratio=.9,mode_start=190,mode_budget=12,mode_batch=2,mode_slots=8,outer_trigger=1e-9)
        if k == 80 and angle == .30 and seed == 71:
            spec["artifacts"] = "results/cicp_validation/field_polished"
    return spec


def configurations():
    result = []
    for geometry, waves in SCATTER_CASES.items():
        for k in waves:
            for angle in INCIDENCES:
                for i, seed in enumerate(SEEDS):
                    ordered = SCATTER_METHODS[i:]+SCATTER_METHODS[:i]
                    result.extend(setup(geometry,k,angle,method,seed) for method in ordered)
    return result


def timing_configurations():
    result = []
    for g in SCATTER_CASES:
        for i, seed in enumerate(SEEDS):
            for new in (False,True) if i%2 else (True,False):
                for method in ("coupled","joint"):
                    spec = setup(g,80,.30,method,seed)
                    spec.pop("artifacts", None)
                    result.append(dict(spec, rank_one_scoring=new))
    return result
