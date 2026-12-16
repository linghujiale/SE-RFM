"""Four boundary treatments with paired carriers and independent interior and trace grids."""

import numpy as np
from scipy.linalg import svd

from exp_rev2_helmholtz import square_grid, window
from se_rfm.solvers import normalize_columns
from .bench import FitClock, peak_rss_mib, point_evidence, spectrum_metrics
from .wave_problem import SEEDS, WAVENUMBERS, errors, evaluation_grid, exact, index


METHODS = ("constant", "scaled", "tangential", "window")


def configurations():
    return [dict(k=k, method=method, seed=seed) for k in WAVENUMBERS
            for method in METHODS for seed in SEEDS]


def trace(side, offset):
    x = (np.arange(side) + offset)/side
    z, o = np.zeros(side), np.ones(side)
    points = np.column_stack((np.r_[x, x, z, o], np.r_[z, o, x, x]))
    tangents = np.repeat([[1., 0.], [1., 0.], [0., 1.], [0., 1.]], side, axis=0)
    return points, tangents


def basis(points, carrier, phase, k, embed, *, gradient=False):
    argument = points @ carrier.T + phase
    c, s = np.cos(argument), np.sin(argument)
    kx, ky = carrier.T
    w, wx, wy = 1., 0., 0.
    if embed:
        w, wx, wy = (v[:, None] for v in window(*points.T))
    if gradient:
        return w*c, wx*c-w*kx*s, wy*c-w*ky*s
    contrast = k*k*index(points[:, :1]) - (kx*kx+ky*ky) - (2*np.pi**2 if embed else 0.)
    return w*contrast*c-2*(wx*kx+wy*ky)*s


def fit(spec):
    k, method, seed = (spec[key] for key in ("k", "method", "seed"))
    rng = np.random.default_rng(seed)
    n = max(48, int(np.ceil(.65*k)))
    clock = FitClock()
    with clock.measure("assemble"):
        p = square_grid(n, .5)
        rhs = exact(*p.T, k)[2] / np.sqrt(len(p))
        edge_length = max(120, k)
        edge, tangents = trace(edge_length, .5)
    with clock.measure("select"):
        dec = 48
        direction = (np.arange(dec)+rng.uniform())*2*np.pi/dec
        magnitudes = k * np.array([.65, .77, .90, 1., 1.11, 1.24, 1.36, 1.48])
        carrier = (np.column_stack((np.cos(direction), np.sin(direction)))[:, None, :]
                   * magnitudes[None, :, None]).reshape(-1, 2)
        phase = rng.uniform(0, 2*np.pi, len(carrier))
    embed = method == "window"
    with clock.measure("assemble"):
        matrix = basis(p, carrier, phase, k, embed)/np.sqrt(len(p))
        if not embed:
            weight = 50. if method == "constant" else k**1.5
            edge_columns, gx, gy = basis(edge, carrier, phase, k, False, gradient=True)
            stack = [matrix, weight*edge_columns/np.sqrt(edge_length)]
            if method == "tangential":
                stack.append(np.sqrt(k/edge_length)*(gx*tangents[:, :1]+gy*tangents[:, 1:]))
            combined = np.vstack(stack)
            target = np.pad(rhs, (0, len(combined)-len(rhs)))
        else:
            combined, target = matrix, rhs
        normalized, scales = normalize_columns(combined)
    with clock.measure("solve"):
        u, singular, vh = svd(normalized, full_matrices=False, overwrite_a=True, check_finite=False, lapack_driver="gesdd")
        rank = int(np.count_nonzero(singular > 1e-11*singular[0]))
        coeff = ((u[:, :rank].T @ target / singular[:rank]) @ vh[:rank]) / scales
        residual = float(np.linalg.norm(combined @ coeff-target)/np.linalg.norm(target))
    return p, edge, carrier, phase, coeff, singular, combined.shape, rank, residual, clock.report(), peak_rss_mib()


def evaluate(spec, fitted):
    fit_points, edge, carrier, phase, coeff, singular, shape, rank, residual, times, rss = fitted
    k, method = spec["k"], spec["method"]
    embed = method == "window"
    check = evaluation_grid(k)
    evidence = point_evidence(np.vstack((fit_points, edge)), fit_points, check)
    trace_check, tangents = trace(max(521, 2*k+1), .281)
    boundary_evidence = point_evidence(edge, edge, trace_check)
    trace_values, trace_x, trace_y = basis(trace_check, carrier, phase, k, embed, gradient=True)
    trace_derivative = trace_x*tangents[:, :1]+trace_y*tangents[:, 1:]
    truth, true_gradient, _ = exact(*check.T, k)
    values, gradient = np.empty(len(check)), np.empty((len(check), 2))
    for start in range(0, len(check), 1024):
        sl = slice(start, start + 1024)
        phi, dx, dy = basis(check[sl], carrier, phase, k, embed, gradient=True)
        values[sl], gradient[sl, 0], gradient[sl, 1] = phi @ coeff, dx @ coeff, dy @ coeff
    stats = spectrum_metrics(singular, shape)
    stats["eff_rank"] = rank
    return [dict(times, **evidence, **errors(values, gradient, truth, true_gradient, k), **stats,
                 boundary_grid=boundary_evidence["evaluation_grid"], peak_rss_mib=rss,
                 dof=len(coeff), budget=len(coeff), relative_fit_residual=residual,
                 trace_rms=float(np.linalg.norm(trace_values @ coeff) / np.sqrt(len(trace_check))),
                 trace_tangential_rms=float(np.linalg.norm(trace_derivative @ coeff) / np.sqrt(len(trace_check))))]
