"""Confirm the independently calibrated multidepth coupled-source design."""

from . import scatter
from .bench import SEEDS


def configurations():
    settings = {
        "star": dict(depths=(.075, .22, .48), shortlist=72, batch=16, row_factor=.72, per_ring=224),
        "kite": dict(depths=(.12, .28, .55)),
        "cluster": dict(depths=(.16, .36, .66), coarse_ratio=.58, shortlist=192, batch=8, reduce_rows=True),
    }
    baseline = dict(problem="plane", method="coupled", budgets=[120, 160, 180, 240, 320, 360],
                    coarse_ratio=1.35, shortlist=96, novelty=1e-8, min_rows=384)
    return [{**baseline, **settings[geometry], "geometry": geometry, "k": k, "angle": angle, "seed": seed}
            for geometry, wave in scatter.SCATTER_CASES.items() for k in wave
            for angle in scatter.INCIDENCES for seed in SEEDS]


fit = scatter.fit
evaluate = scatter.evaluate
