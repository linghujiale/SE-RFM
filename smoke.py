"""Small independent-grid check of the benchmark output contract."""

import numpy as np

from .bench import FitClock, SEEDS, field_errors, point_evidence, spectrum_metrics


def configurations():
    return [{"name": "smoke", "seed": seed, "method": method} for seed in SEEDS for method in ("qr", "svd")]


def fit(spec):
    rng = np.random.default_rng(spec["seed"])
    fit_grid, probe, evaluation = rng.random((3, 48, 1))
    clock = FitClock()
    x = fit_grid[:, 0]
    with clock.measure("assemble"):
        matrix = np.vander(x, 4, increasing=True)
        rhs = 1.2 + x - .5 * x**2 + 1e-6 * np.sin(25 * x)
    with clock.measure("solve"):
        if spec["method"] == "qr":
            basis, triangular = np.linalg.qr(matrix, mode="reduced")
            coefficients = np.linalg.solve(triangular, basis.T @ rhs)
        else:
            coefficients = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    return fit_grid, probe, evaluation, coefficients, {"budget": 4, "dof": 4, **clock.report(),
                                                      **spectrum_metrics(np.linalg.svd(matrix, compute_uv=False), matrix.shape)}


def evaluate(spec, fitted):
    fit_grid, probe, evaluation, coefficients, measurements = fitted
    x = evaluation[:, 0]
    value = np.polynomial.polynomial.polyval(x, coefficients)
    gradient = np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(coefficients))[:, None]
    return [{**measurements, **point_evidence(fit_grid, probe, evaluation), **field_errors(
        value, gradient, 1.2 + x - .5 * x**2 + 1e-6 * np.sin(25 * x),
        (1.0 - x + 25e-6 * np.cos(25 * x))[:, None], np.full(len(x), 1. / len(x)))}]
