"""Analytic outflow layers with non-exact widths and independent residual checks."""

import numpy as np
from scipy.linalg import lstsq, svdvals

from exp_rev2_transport import exact, features, grid
from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver, normalize_columns
from .bench import FitClock, SEEDS, field_errors, peak_rss_mib, point_evidence, spectrum_metrics
from .wave_rfm import patch_factors


PROBLEMS = ((1, .01), (1, .002), (1, .0005), (2, .001), (2, .0001))
METHODS = ("uniform", "pou", "residual", "adaptive")


def configurations():
    main = [dict(dimension=d, eps=eps, method=method, seed=seed) for d, eps in PROBLEMS
            for method in METHODS for seed in SEEDS]
    control = [dict(dimension=1, eps=.0005, method=method, seed=seed)
               for method in ("coarse_cells", "refined_cells") for seed in SEEDS]
    return main + control


def design(points, atoms, eps, patch_ids=None):
    value, gradient, operator = features(points, atoms, eps)
    if patch_ids is None:
        return value, gradient, operator
    partition, first, second = patch_factors(points)
    dims = points.shape[1]
    factors, derivatives, second_derivatives = (v[:, 0, patch_ids[:, 0]] for v in (partition, first, second))
    if dims == 1:
        lap = second_derivatives
        pg = (derivatives,)
    else:
        y, dy, ddy = (v[:, 1, patch_ids[:, 1]] for v in (partition, first, second))
        pg = (derivatives*y, factors*dy)
        lap = second_derivatives*y + factors*ddy
        factors = factors*y
    op = operator*factors + value*(pg[0]-eps*lap) - 2*eps*sum(a*b for a, b in zip(pg, gradient))
    return value*factors, tuple(a*factors+value*b for a, b in zip(gradient, pg)), op


def nonexact_widths(eps):
    start = int(np.floor(12*np.log2(eps)))
    widths = np.exp2((start + np.arange(-15, 16))/12)
    return widths[~np.isclose(widths, eps, rtol=2e-6, atol=0)]


def proposal(points, residual, dim, eps, method, rng, count, patches=None):
    location = rng.uniform(0, 1, (count, dim))
    if method in ("residual", "adaptive"):
        scores = residual**2
        scores += .025*np.mean(scores) + np.finfo(float).tiny
        anchors = points[rng.choice(len(points), count//2, p=scores/scores.sum())]
        location[:len(anchors)] = anchors
    elif patches is not None:
        location = np.clip((patches+.5)/3 + rng.uniform(-.20, .20, (count, dim)), 0., 1.)
    widths = np.exp(rng.uniform(np.log(.035), np.log(.6), (count, dim)))
    layer_tail = location[:, 0] > .85
    if method in ("residual", "adaptive"):
        widths[layer_tail, 0] *= np.clip((1-location[layer_tail, 0])*12, eps*12, 1.)
    atoms = np.empty((count, 2*dim))
    atoms[:, ::2], atoms[:, 1::2] = location, widths
    if method == "adaptive":
        tag = slice(count//2, None)
        atoms[tag, 0] = -1.
        atoms[tag, 1] = rng.choice(nonexact_widths(eps), count-count//2)
        if dim == 2:
            atoms[tag, 2] = -rng.integers(1, 9, count-count//2)
            atoms[tag, 3] = 1.
    return atoms


def normalized_fit(matrix, target):
    normalized, scaling = normalize_columns(matrix)
    coef, _, _, _ = lstsq(normalized, target, cond=1e-12, lapack_driver="gelsy", check_finite=False)
    return coef/scaling, normalized


def refine_intervals(points, sizes, scale):
    points = points.ravel()
    while True:
        split = ((1-points-sizes/2) < 16*scale) & (sizes > scale/12)
        if not np.any(split):
            return points[:, None], sizes
        children = (points[split, None]+sizes[split, None]*np.array([-.25, .25])).ravel()
        points = np.r_[points[~split], children]
        sizes = np.r_[sizes[~split], np.repeat(sizes[split]/2, 2)]


def fit_control(spec, rng, clock):
    eps = spec["eps"]
    with clock.measure("assemble"):
        original = ((np.arange(24)+.5)/24)[:, None]
        points, weights = original, np.full(len(original), 1/len(original))
    with clock.measure("select"):
        widths = nonexact_widths(eps)[6:25:3]
        atoms = np.column_stack((-np.ones(len(widths)), rng.permutation(widths)))
        scale = np.min(atoms[:, 1])
    if spec["method"] == "refined_cells":
        with clock.measure("select"):
            points, weights = refine_intervals(points, weights, scale)
    with clock.measure("assemble"):
        raw = design(points, atoms, eps)[2]
        matrix = raw*np.sqrt(weights[:, None])
        target = np.sqrt(weights)*exact(points, eps)[2]
    with clock.measure("solve"):
        coefficient, normalized = normalized_fit(matrix, target)
        fit_residual = float(np.linalg.norm(matrix @ coefficient-target))
    return points, original, [(points, atoms, None, coefficient, normalized, len(atoms), fit_residual, clock.report(), peak_rss_mib())]


def fit(spec):
    dim, eps, method, seed = (spec[key] for key in ("dimension", "eps", "method", "seed"))
    rng = np.random.default_rng(seed)
    clock = FitClock()
    if method.endswith("_cells"):
        return fit_control(spec, rng, clock)
    with clock.measure("assemble"):
        points, weights = grid(eps, dim, 144 if dim == 1 else 36)
        probe, probe_weights = grid(eps, dim, 20)
        target = exact(points, eps)[2]*np.sqrt(weights)
        probe_load = exact(probe, eps)[2]
    budgets = (24, 48, 72) if dim == 1 else (60, 120, 180)
    solver = IncrementalQRSolver(target, max(budgets), novelty=1e-7)
    selector = BatchOrthogonalSelector(solver)
    active, patch_ids = np.empty((0, 2*dim)), None
    coefficient, fitted = None, []
    matrix = np.empty((len(points), 0))
    weighted = np.sqrt(weights[:, None])
    monitor = dim == 2 and method == "adaptive"
    target_norm = np.linalg.norm(target)
    probe_norm = np.linalg.norm(probe_load*np.sqrt(probe_weights))
    best_probe, best_state, stale = np.inf, None, 0
    stopped = ""
    for budget in budgets:
        misses = 0
        while len(active) < budget and not stopped:
            add = min(12, budget-len(active))
            adaptive = method in ("adaptive", "residual")
            count = add*5 if adaptive else add
            with clock.measure("select"):
                if coefficient is None or not adaptive:
                    residual = -probe_load
                else:
                    residual = design(probe, active, eps)[2] @ coefficient-probe_load
                residual = residual*np.sqrt(probe_weights)
                patches = rng.integers(0, 3, (count, dim)) if method == "pou" else None
                candidates = proposal(probe, residual, dim, eps, method, rng, count, patches)
            with clock.measure("assemble"):
                columns = design(points, candidates, eps, patches)[2]*weighted
            with clock.measure("select"):
                if adaptive:
                    choices = selector.select(columns, add)
                    indices = np.array([j for j, _, _ in choices], dtype=int)
                else:
                    indices = np.arange(add)
                active = np.vstack((active, candidates[indices]))
                if patches is not None:
                    patch_ids = patches if patch_ids is None else np.vstack((patch_ids, patches))
            with clock.measure("solve"):
                if adaptive:
                    coefficient = solver.coefficients()
                    normalized = solver.r[:solver.size, :solver.size].copy()
                    fit_residual = float(np.linalg.norm(solver.residual))
                else:
                    matrix = np.column_stack((matrix, columns))
                    if len(active) == budget:
                        coefficient, normalized = normalized_fit(matrix, target)
                        fit_residual = float(np.linalg.norm(matrix @ coefficient-target))
            misses = 0 if len(indices) else misses+1
            if monitor and len(active):
                with clock.measure("select"):
                    probe_error = design(probe, active, eps)[2] @ coefficient-probe_load
                    probe_relative = np.linalg.norm(probe_error*np.sqrt(probe_weights))/probe_norm
                    if probe_relative < best_probe:
                        best_probe = probe_relative
                        best_state = active, coefficient, normalized, fit_residual
                        stale = 0
                    else:
                        stale += 1
                    if fit_residual <= 1e-9*target_norm and best_probe <= 1e-8:
                        stopped = "fit and probe residual"
                    elif best_probe <= 1e-5 and stale >= 2:
                        stopped = "probe residual stagnation"
            if misses == 5:
                if monitor:
                    stopped = "novelty exhaustion"
                break
        atoms, coeff, factor, residual = best_state if monitor and best_state else (active, coefficient, normalized, fit_residual)
        fitted.append((points, atoms, patch_ids, coeff, factor, budget, residual, clock.report(), peak_rss_mib(),
                       {"stop_reason": stopped, "attempted_dof": len(active), "probe_relative": float(best_probe)}
                       if monitor else {}))
    return points, probe, fitted


def evaluate(spec, fitted):
    points, probe, history = fitted
    eps, dim = spec["eps"], spec["dimension"]
    check, weights = grid(eps, dim, 136 if dim == 1 else 58)
    truth, truth_gradient, load = exact(check, eps)
    rows = []
    for current, atoms, patches, coef, normalized, budget, fit_residual, time, rss, *state in history:
        value, gradient, op = design(check, atoms, eps, patches)
        residual = op @ coef-load
        independent = float(np.sqrt(weights @ residual**2))
        rows.append(dict(time, **(state[0] if state else {}), **point_evidence(current, probe, check),
                         **field_errors(value @ coef, np.column_stack([d @ coef for d in gradient]), truth, truth_gradient, weights),
                         **spectrum_metrics(svdvals(normalized), (len(current), len(coef))), budget=budget, dof=len(coef),
                         peak_rss_mib=rss, n_fit=len(current), fit_rms=fit_residual, independent_rms=independent,
                         residual_ratio=independent/max(fit_residual, np.finfo(float).eps)))
    return rows
