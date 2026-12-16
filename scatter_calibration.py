"""Screen candidate source layers on separate incidences and seeds using boundary residuals."""

import numpy as np

from . import scatter
from .scatter_fem import incident
from .scatter_geometry import RADIUS, periodic_grid, radial_units


def configurations():
    designs = {
        "default": {},
        "arc": {"arc_fraction": .75},
        "deep": {"depths": (.075, .22, .48)},
        "deep-arc": {"depths": (.075, .22, .48), "arc_fraction": .75},
        "shallow": {"depths": (.018, .095, .24)},
        "shallow-arc": {"depths": (.018, .095, .24), "arc_fraction": .75},
        "small-initial": {"coarse_ratio": .5, "arc_fraction": .75},
        "dense-ring": {"per_ring": 224, "arc_fraction": .75},
        "tight-list": {"shortlist": 36, "batch": 8, "arc_fraction": .75},
        "large-batch": {"shortlist": 64, "batch": 24, "arc_fraction": .75},
        "large-batch-deep": {"depths": (.075, .22, .48), "shortlist": 64, "batch": 24, "arc_fraction": .75},
        "small-initial-deep": {"depths": (.075, .22, .48), "coarse_ratio": .5, "arc_fraction": .75},
    }
    base = dict(problem="plane", k=80, budgets=[120, 160, 180, 240], coarse_ratio=1.35, shortlist=96, novelty=1e-8)
    return [{**base, **design, "geometry": geometry, "angle": angle, "method": "coupled", "seed": seed, "design": name}
            for geometry in ("star", "kite", "cluster") for angle, seed in ((.67, 113), (1.49, 127))
            for name, design in designs.items()] + [
        dict(base, geometry=geometry, angle=angle, method="fixed_corrected", design="control", seed=None)
        for geometry in ("star", "kite", "cluster") for angle in (.67, 1.49)]


def additional_configurations():
    base = dict(problem="plane", k=80, budgets=[120, 160, 180, 240], coarse_ratio=1.35, shortlist=96, novelty=1e-8)
    designs = {
        "deeper": {"depths": (.12, .28, .55)},
        "far": {"depths": (.16, .36, .66)},
        "very-far": {"depths": (.20, .48, .84)},
        "very-far-arc": {"depths": (.20, .48, .84), "arc_fraction": .75},
        "deep-coarse": {"depths": (.075, .22, .48), "coarse_ratio": 1.5},
        "deep-small-list": {"depths": (.075, .22, .48), "shortlist": 60, "batch": 10},
        "deep-fast": {"depths": (.075, .22, .48), "shortlist": 80, "batch": 16, "row_factor": .72},
        "deep-fast-list": {"depths": (.075, .22, .48), "shortlist": 52, "batch": 14, "row_factor": .72},
        "deep-fast-low": {"depths": (.075, .22, .48), "shortlist": 80, "batch": 16, "row_factor": .56},
        "deep-fast-dense": {"depths": (.075, .22, .48), "shortlist": 72, "batch": 16, "row_factor": .72, "per_ring": 224},
        "deep-fit": {"depths": (.075, .22, .48), "row_factor": .72},
        "far-fit": {"depths": (.16, .36, .66), "row_factor": .72},
    }
    cluster_designs = {
        "deep-low-initial": {"depths": (.075, .22, .48), "coarse_ratio": .58},
        "deep-low-initial-arc": {"depths": (.075, .22, .48), "coarse_ratio": .58, "arc_fraction": .75},
        "far-low-initial-arc": {"depths": (.16, .36, .66), "coarse_ratio": .58, "arc_fraction": .75},
        "far-short-low-initial": {"depths": (.16, .36, .66), "coarse_ratio": .58, "shortlist": 64},
        "far-wide": {"depths": (.16, .36, .66), "coarse_ratio": .58, "shortlist": 192, "batch": 8},
    }
    cases = []
    for geometry in ("star", "kite", "cluster"):
        design_set = designs if geometry != "cluster" else {**designs, **cluster_designs}
        for angle, seed in ((.67, 113), (1.49, 127)):
            cases.extend({**base, **design, "geometry": geometry, "angle": angle, "method": "coupled", "seed": seed,
                          "design": name, "reduce_rows": geometry == "cluster"} for name, design in design_set.items())
    return cases


fit = scatter.fit


def evaluate(spec, fitted):
    k = spec["k"]
    test = scatter.boundary_points(fitted.curves, 997, .427)
    data = -incident(test, k, spec["angle"])[:, 0]
    directions = radial_units(periodic_grid(743, .731))
    assert not np.intersect1d(test.view('V16'), fitted.fit_points.view('V16')).size
    rows = []
    for atoms, coefficients, stats in fitted.snapshots:
        trace, _ = fitted.response.field(test, atoms, coefficients)
        outer, gradient = fitted.response.field(RADIUS * directions, atoms, coefficients)
        impedance = np.sum(directions * gradient, axis=1) / k - 1j * outer
        rows.append({**stats, "inner_rms": float(np.sqrt(np.mean(np.abs(trace - data)**2))),
                     "outer_rms_over_k": float(np.sqrt(np.mean(np.abs(impedance)**2)))})
    return rows
