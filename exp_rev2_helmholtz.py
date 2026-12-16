"""Residual-guided growth for a manufactured variable-index Helmholtz problem."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss

from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver


QUAD_NODES, QUAD_WEIGHTS = leggauss(32)


def index(x):
    return (1. + 0.35 * np.cos(2. * np.pi * x))**2 + 0.24**2


def window(x, y):
    return (np.sin(np.pi * x) * np.sin(np.pi * y),
            np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
            np.pi * np.sin(np.pi * x) * np.cos(np.pi * y))


def manufactured(points, k):
    x, y = points.T
    w, wx, wy = window(x, y)
    phase = k * (x + 0.35 / (2. * np.pi) * np.sin(2. * np.pi * x) + 0.24 * y)
    phase_x = k * (1. + 0.35 * np.cos(2. * np.pi * x))
    phase_xx = -0.7 * np.pi * k * np.sin(2. * np.pi * x)
    envelope = 1. + 0.30 * np.sin(2. * np.pi * y)
    envelope_y = 0.60 * np.pi * np.cos(2. * np.pi * y)
    envelope_yy = -1.20 * np.pi**2 * np.sin(2. * np.pi * y)
    forcing_cos = (-2. * np.pi**2 * w * envelope + 2. * wy * envelope_y + w * envelope_yy)
    forcing_sin = (2. * wx * envelope * phase_x
                   + 0.48 * k * (wy * envelope + w * envelope_y)
                   + w * envelope * phase_xx)
    return w * envelope * np.cos(phase), forcing_cos * np.cos(phase) - forcing_sin * np.sin(phase)


def features(points, parameters, k):
    x, y = points.T
    w, wx, wy = (v[:, None] for v in window(x, y))
    cx, cy, alpha, kx, ky, phase, index_fit = parameters.T
    dx, dy = x[:, None] - cx, y[:, None] - cy
    ex, ey = -alpha * dx, -alpha * dy
    envelope = np.exp(-0.5 * alpha * (dx**2 + dy**2))
    argument = dx * kx + dy * ky + phase
    phase_x = np.broadcast_to(kx, argument.shape).copy()
    phase_xx = np.zeros_like(argument)
    fitted = index_fit.astype(bool)
    if np.any(fitted):
        # Ray phases computed from the coefficient and a proposed transverse frequency.
        unique, inverse = np.unique(x, return_inverse=True)
        xi = unique[:, None, None] * (1. + QUAD_NODES[None, :, None]) / 2.
        transverse = ky[fitted] / k
        integrand = np.sqrt(index(xi) - transverse**2)
        integral = k * unique[:, None] / 2. * np.einsum("q,xqj->xj", QUAD_WEIGHTS, integrand)
        slope = np.sqrt(index(x[:, None]) - transverse**2)
        phase_x[:, fitted] = k * slope
        index_dx = -1.4 * np.pi * np.sin(2. * np.pi * x) * (1. + 0.35 * np.cos(2. * np.pi * x))
        phase_xx[:, fitted] = k * index_dx[:, None] / (2. * slope)
        argument[:, fitted] = integral[inverse] + dy[:, fitted] * ky[fitted] + phase[fitted]
    cosine, sine = np.cos(argument), np.sin(argument)
    values = w * envelope * cosine
    lap_cos = w * (ex**2 + ey**2 - 2. * alpha - phase_x**2 - ky**2 - 2. * np.pi**2)
    lap_cos += 2. * (wx * ex + wy * ey)
    lap_sin = 2. * (w * (ex * phase_x + ey * ky) + wx * phase_x + wy * ky) + w * phase_xx
    operator = envelope * ((lap_cos + w * (k**2 * index(x[:, None]))) * cosine - lap_sin * sine)
    return values, operator


def proposals(rng, points, residual, k, method, count=36):
    if method == "initial":
        directions = np.arange(count) * 2. * np.pi / count
        return np.column_stack((np.zeros((count, 3)), k * np.cos(directions),
                                k * np.sin(directions), rng.uniform(0., np.pi, count), np.zeros(count)))
    if method in ("residual", "index_residual"):
        mass = residual**2
        mass = mass + 0.03 * np.mean(mass) + np.finfo(float).tiny
        centers = points[rng.choice(len(points), size=count, p=mass / mass.sum())]
    else:
        centers = rng.uniform(0., 1., (count, 2))
    theta = rng.uniform(0., np.pi, count)
    width = rng.choice([3., 6., 12.], count) / k
    omega = k * np.sqrt(index(centers[:, 0])) * rng.choice([0.9, 1., 1.1], count)
    fitted = np.zeros(count)
    ky = omega * np.sin(theta)
    if method == "index_residual":
        split = slice(count // 2, None)
        fitted[split] = 1.
        ky[split] = k * rng.uniform(-0.60, 0.60, count // 2)
        width[split] = rng.choice([6. / k, 12. / k, 0.25, 0.50], count // 2)
    return np.column_stack((centers, width**-2, omega * np.cos(theta),
                            ky, rng.uniform(0., np.pi, count), fitted))


def square_grid(n, offset):
    nodes = (np.arange(n) + offset) / n
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def run(k, seed, method, budgets=(12, 48, 96, 144), solve_strategy="qr"):
    fit = square_grid(max(60, k), 0.5)
    check = square_grid(max(121, 2 * k + 1), 0.29)
    _, forcing = manufactured(fit, k)
    truth, check_forcing = manufactured(check, k)
    rng = np.random.default_rng(seed)
    solver = IncrementalQRSolver(forcing / np.sqrt(len(fit)), budgets[-1])
    selector = BatchOrthogonalSelector(solver)
    active = np.empty((0, 7))
    elapsed = 0.
    history = []
    novelty = []
    sketch = None
    last = None
    rhsnorm = np.linalg.norm(solver.rhs)
    for budget in budgets:
        start = perf_counter()
        while solver.size < budget:
            initial = budget == budgets[0]
            candidates = proposals(rng, fit, solver.residual, k,
                                   "initial" if initial else method, 12 if initial else 36)
            columns = features(fit, candidates, k)[1] / np.sqrt(len(fit))
            choices = selector.select(columns, min(12 if initial else 8, budget - solver.size))
            if not choices:
                break
            active = np.vstack((active, candidates[[i for i, _, _ in choices]]))
            novelty.extend(d for _, _, d in choices)
        if solve_strategy == "count" and len(fit) >= 10000 and solver.size >= 300:
            from se_rfm.solvers import IncrementalSketchSolver
            if sketch is None:
                sketch = IncrementalSketchSolver(len(fit), budgets[-1], rng, kind="count")
                selected_matrix = np.empty((len(fit), budgets[-1]), order="F")
            prefix = sketch.factor.size
            for first in range(prefix, len(active), 48):
                end = min(len(active), first + 48)
                selected_matrix[:, first:end] = features(fit, active[first:end], k)[1] / np.sqrt(len(fit))
                sketch.append(selected_matrix[:, first:end])
            coeff, solve_info = sketch.solve(selected_matrix[:, :len(active)], solver.rhs, initial_coefficients=last)
            residual_norm = np.linalg.norm(selected_matrix[:, :len(active)] @ coeff - solver.rhs)
        else:
            coeff = solver.coefficients()
            residual_norm = np.linalg.norm(solver.residual)
            solve_info = {}
        last = coeff
        elapsed += perf_counter() - start
        prediction = np.empty(len(check))
        residual = np.empty(len(check))
        for first in range(0, len(check), 2048):
            last_point = min(len(check), first + 2048)
            values, operator = features(check[first:last_point], active, k)
            prediction[first:last_point] = values @ coeff
            residual[first:last_point] = operator @ coeff - check_forcing[first:last_point]
        history.append({
            "columns": solver.size,
            "l2": float(np.linalg.norm(prediction - truth) / np.linalg.norm(truth)),
            "relative_test_residual": float(np.linalg.norm(residual) / np.linalg.norm(check_forcing)),
            "relative_fit_residual": float(residual_norm / rhsnorm),
            "seconds": elapsed, "min_novelty": min(novelty) if novelty else None,
            "index_fitted_atoms": int(np.count_nonzero(active[:, 6])),
            "solve_info": solve_info,
        })
    return {"k": k, "seed": seed, "method": method, "history": history}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for k in (40, 80, 120):
        for seed in (71, 91, 111):
            for method in ("uniform", "residual", "index_residual"):
                row = run(k, seed, method)
                rows.append(row)
                print(k, seed, method, row["history"][-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
