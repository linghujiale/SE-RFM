"""Manufactured outflow layers with exact errors and nested residual selection."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss

from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver


def line_rule(eps, n):
    nodes, weights = leggauss(n)
    edges = [0., 1. - 12. * eps, 1. - 3. * eps, 1.]
    return tuple(np.concatenate(parts) for parts in zip(*[
        (a + (b - a) * (nodes + 1.) / 2., weights * (b - a) / 2.)
        for a, b in zip(edges[:-1], edges[1:])
    ]))


def grid(eps, dim, n):
    x, wx = line_rule(eps, n)
    if dim == 1:
        return x[:, None], wx
    y, wy = leggauss(n)
    y, wy = (1. + y) / 2., wy / 2.
    xx, yy = np.meshgrid(x, y, indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel())), np.outer(wx, wy).ravel()


def exact(points, eps):
    x = points[:, 0]
    e = np.exp((x - 1.) / eps)
    den = -np.expm1(-1. / eps)
    g = x - (e - np.exp(-1. / eps)) / den
    gx = 1. - e / (eps * den)
    if points.shape[1] == 1:
        return g, gx[:, None], np.ones_like(x)
    y = points[:, 1]
    h = np.sin(np.pi * y) + 0.2 * np.sin(2. * np.pi * y)
    hy = np.pi * (np.cos(np.pi * y) + 0.4 * np.cos(2. * np.pi * y))
    hyy = -np.pi**2 * (np.sin(np.pi * y) + 0.8 * np.sin(2. * np.pi * y))
    return g * h, np.column_stack((gx * h, g * hy)), h - eps * g * hyy


def gaussian(x, center, width):
    displacement = (x[:, None] - center) / width
    exponential = np.exp(-0.5 * displacement**2)
    first = -displacement / width * exponential
    second = (displacement**2 - 1.) / width**2 * exponential
    window = x[:, None] * (1. - x[:, None])
    window_first = 1. - 2. * x[:, None]
    return (
        window * exponential,
        window * first + window_first * exponential,
        window * second + 2. * window_first * first - 2. * exponential,
    )


def features(points, parameters, eps):
    v, vx, vxx = gaussian(points[:, 0], parameters[:, 0], parameters[:, 1])
    layer = parameters[:, 0] < 0.
    if np.any(layer):
        x = points[:, :1]
        width = parameters[layer, 1]
        exponential = np.exp((x - 1.) / width)
        denom = -np.expm1(-1. / width)
        v[:, layer] = x - (exponential - np.exp(-1. / width)) / denom
        vx[:, layer] = 1. - exponential / (width * denom)
        vxx[:, layer] = -exponential / (width**2 * denom)
    if points.shape[1] == 1:
        return v, (vx,), vx - eps * vxx
    w, wy, wyy = gaussian(points[:, 1], parameters[:, 2], parameters[:, 3])
    sine = parameters[:, 2] < 0.
    if np.any(sine):
        frequency = -np.pi * parameters[sine, 2]
        phase = points[:, 1:] * frequency
        w[:, sine] = np.sin(phase)
        wy[:, sine] = frequency * np.cos(phase)
        wyy[:, sine] = -frequency**2 * w[:, sine]
    return v * w, (vx * w, v * wy), (vx - eps * vxx) * w - eps * v * wyy


def uniform_parameters(rng, dimension, count):
    return np.column_stack([
        rng.uniform(0., 1., count) if col % 2 == 0 else rng.uniform(0.12, 0.55, count)
        for col in range(2 * dimension)
    ])


def evaluate(coeff, selected, check, weights, eps, trace):
    values, gradients, operator = features(check, selected, eps)
    truth, truth_grad, forcing = exact(check, eps)
    value_error = values @ coeff - truth
    grad_error = np.column_stack([grad @ coeff for grad in gradients]) - truth_grad
    error_sq = weights @ value_error**2
    gradient_sq = weights @ np.sum(grad_error**2, axis=1)
    energy_sq = weights @ (truth**2 + eps * np.sum(truth_grad**2, axis=1))
    result = {
        "l2": float(np.sqrt(error_sq / (weights @ truth**2))),
        "energy": float(np.sqrt((error_sq + eps * gradient_sq) / energy_sq)),
        "test_residual": float(np.sqrt(weights @ (operator @ coeff - forcing)**2)),
    }
    if trace is not None:
        profile = features(trace, selected, eps)[0] @ coeff
        result.update({
            "undershoot": float(max(0., -min(profile))),
            "overshoot": float(max(0., max(profile) - max(exact(trace, eps)[0]))),
            "profile": profile.tolist(),
        })
    return result


def adaptive_shortlist(rng, points, residual, eps, dimension, method):
    # Half the centers follow the strong residual. A uniform portion stays available
    # as the residual shifts between the interior and the outflow.
    count = 48
    distribution = residual**2
    peak = np.max(distribution)
    if peak:
        distribution = distribution / peak + 0.02
    else:
        distribution = np.ones(len(points))
    distribution /= distribution.sum()
    sampled = points[rng.choice(len(points), count // 2, p=distribution)]
    coarse = uniform_parameters(rng, dimension, count // 2)
    adaptive = uniform_parameters(rng, dimension, count // 2)
    adaptive[:, ::2] = sampled
    local_scale = np.clip(np.maximum(1. - sampled[:, 0], eps), eps, 0.4)
    adaptive[:, 1] = local_scale * rng.choice([0.5, 1., 2., 4.], size=len(sampled))
    if method in ("layer", "layer_modes"):
        layer = slice(len(sampled) // 2, None)
        adaptive[layer, 0] = -1.
        exponents = np.around(np.log2(local_scale[layer])).astype(int)
        exponents += rng.integers(-2, 3, size=len(exponents))
        adaptive[layer, 1] = np.exp2(exponents)
    if method == "layer_modes":
        # The normal scale is known from the operator. The exact width is not
        # included and the transverse Fourier index is sampled independently.
        modes = adaptive[len(sampled) // 2:].copy()
        phase = int(np.floor(8. * np.log2(eps)))
        modes[:, 1] = np.exp2((phase + rng.integers(-6, 8, len(modes))) / 8.)
        if dimension == 2:
            modes[:, 2] = -rng.integers(1, 7, len(modes))
            modes[:, 3] = 1.
        adaptive[len(sampled) // 2:] = modes
    return np.vstack((coarse, adaptive))


def run(eps, dimension, seed, method, *, trace_points=None):
    rng = np.random.default_rng(seed)
    fit, fw = grid(eps, dimension, 32)
    check, cw = grid(eps, dimension, 47)
    initial = 10 if dimension == 1 else 20
    budgets = [initial, 24, 48, 72] if dimension == 1 else [initial, 60, 120, 180]
    trace = None
    if dimension == 1:
        if trace_points is None:
            trace_points = np.unique(np.r_[np.linspace(0., 1., 300), 1. - eps * np.linspace(0., 16., 241)])
        trace = np.asarray(trace_points)[:, None]
    elapsed = 0.
    history = []
    selected = np.empty((0, dimension * 2))
    novelty = []
    root_w = np.sqrt(fw)
    model = IncrementalQRSolver(root_w * exact(fit, eps)[2], budgets[-1],
                                novelty=1e-6 if method == "layer_modes" else 1e-3)
    selector = BatchOrthogonalSelector(model)
    for budget in budgets:
        start = perf_counter()
        while model.size < budget:
            count = min(8, budget - model.size)
            if method != "uniform" and budget > initial:
                proposal = adaptive_shortlist(rng, fit, model.residual, eps, dimension, method)
            else:
                proposal = uniform_parameters(rng, dimension, 48)
            columns = features(fit, proposal, eps)[2] * root_w[:, None]
            choices = selector.select(columns, count)
            if not choices:
                break
            selected = np.vstack((selected, proposal[[idx for idx, _, _ in choices]]))
            novelty.extend(d for _, _, d in choices)
        coeff = model.coefficients()
        elapsed += perf_counter() - start
        result = evaluate(coeff, selected, check, cw, eps, trace)
        result.update({
            "budget": budget, "columns": model.size, "seconds": elapsed,
            "fit_residual": float(np.linalg.norm(model.residual)),
            "near_outflow": int(np.count_nonzero(selected[:, 0] >= 1. - 12. * eps)),
            "layer_atoms": int(np.count_nonzero(selected[:, 0] < 0.)),
            "min_novelty": min(novelty) if novelty else None,
            "condition": float(np.linalg.cond(model.r[:model.size, :model.size])) if model.size else None,
        })
        history.append(result)
    return {
        "method": method, "eps": eps, "dimension": dimension, "seed": seed,
        "trace_x": None if trace is None else trace[:, 0].tolist(),
        "trace_truth": None if trace is None else exact(trace, eps)[0].tolist(),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = []
    for dimension, diffusion in [(1, (0.01, 0.002, 0.0005)), (2, (0.001, 0.0001))]:
        for eps in diffusion:
            for seed in (71, 91, 111, 131):
                for method in ("uniform", "adaptive", "layer", "layer_modes"):
                    result = run(eps, dimension, seed, method)
                    data.append(result)
                    row = result["history"][-1]
                    print(dimension, eps, seed, method, row["columns"], row["l2"], row["energy"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
