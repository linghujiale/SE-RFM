"""A posteriori trace certification on the five-lobed benchmark."""

import numpy as np
from time import perf_counter

from experiments.exp_robin_certificate import certificate

from .bench import SEEDS
from .scatter import evaluate as evaluate_scatter, fit as fit_scatter
from .scatter_geometry import RADIUS, independent_domain_points


def configurations():
    return [dict(problem="certificate", geometry="star", k=60, angle=.30, method="joint", seed=seed,
                 budgets=[48, 80, 120, 180, 240, 300, 360, 460], novelty=1e-9, tolerance=.05,
                 legacy_lift=legacy) for legacy in (False, True) for seed in SEEDS]


def radial_star(theta):
    return .22 * (1 + .38 * np.cos(5 * theta)), -.22 * .38 * 5 * np.sin(5 * theta)


def fit(spec):
    def stop(response, truth, atoms, coefficients):
        model, exact_centers, exact_coefficients = truth
        started = perf_counter()
        bound = certificate(model, "star", radial_star, coefficients, atoms, exact_coefficients,
                            exact_centers, spec["tolerance"], response.model, legacy_lift=spec.get("legacy_lift", False))
        return {**bound, "certificate_time_s": perf_counter() - started,
                "certified_stop": bound["eta"] <= spec["tolerance"]}

    return fit_scatter(spec, stop)


def evaluate(spec, fitted):
    rows = evaluate_scatter(spec, fitted)
    model, exact_centers, exact_coefficients = fitted.truth
    points, weights = independent_domain_points(fitted.curves)
    exact = model.fields(*points.T, exact_centers, exact_coefficients, model.modes.evaluate(*points.T, gradient=True))
    area = np.pi * (RADIUS**2 - .22**2 * (1 + .38**2 / 2))
    norm = np.sqrt(area * (spec["k"]**2 * (weights @ abs(exact[0])**2)
                          + sum(weights @ abs(component)**2 for component in exact[1:])))
    out = []
    for row in rows:
        absolute = row["rel_hk1"] * norm
        out.append({**row, "absolute_hk1": float(absolute), "effectivity": float(row["eta"] / absolute)})
    return out
