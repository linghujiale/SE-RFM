"""Independent-grid comparison of Gabor, partition, and layered ray dictionaries."""

import numpy as np
from scipy.linalg import lstsq, svdvals
from scipy.optimize import minimize_scalar
from scipy.signal import hilbert

from exp_rev2_helmholtz import QUAD_NODES, QUAD_WEIGHTS, square_grid, window
from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver
from .bench import FitClock, peak_rss_mib, point_evidence, spectrum_metrics
from .wave_problem import SEEDS, WAVENUMBERS, errors, evaluation_grid, exact, index


METHODS = ("uniform", "pou", "guided", "index")


def configurations():
    return [dict(k=k, method=method, seed=seed) for k in WAVENUMBERS
            for method in METHODS for seed in SEEDS]


def patch_factors(points):
    x = points[:, :, None]
    t = (x - np.array([1/6, 1/2, 5/6])) / .43
    inside = np.abs(t) < 1
    b = np.maximum(0, 1-t*t)
    val = b**3
    first = np.where(inside, -6*t*b*b/.43, 0)
    second = np.where(inside, (-6*b*b + 24*t*t*b)/.43**2, 0)
    total = val.sum(-1, keepdims=True)
    dtotal = first.sum(-1, keepdims=True)
    ddtotal = second.sum(-1, keepdims=True)
    q = val / total
    dq = (first - q * dtotal) / total
    ddq = (second - q * ddtotal - 2*dq*dtotal) / total
    return q, dq, ddq


def gabor(points, atoms, k, *, gradient=False):
    cx, cy, width, kx, ky, shift, px, py = atoms.T
    x, y = points.T[:, :, None]
    w, wx, wy = window(x, y)
    dx, dy = x-cx, y-cy
    sx, sy = -dx / width**2, -dy / width**2
    gaussian = np.exp(-.5*(dx*dx + dy*dy)/width**2)
    bx, by = 1., 1.
    dbx, dby, ddbx, ddby = 0., 0., 0., 0.
    if np.all(px >= 0):
        q, dq, ddq = patch_factors(points)
        px, py = px.astype(int), py.astype(int)
        bx, by = q[:, 0, px], q[:, 1, py]
        dbx, dby = dq[:, 0, px], dq[:, 1, py]
        ddbx, ddby = ddq[:, 0, px], ddq[:, 1, py]
    h = bx*by
    hx, hy = dbx*by, bx*dby
    hxx, hyy = ddbx*by, bx*ddby
    u = w*h
    ux, uy = wx*h+w*hx, wy*h+w*hy
    dx_amp = ux + u*sx
    dy_amp = uy + u*sy
    phase = dx*kx+dy*ky+shift
    co, si = np.cos(phase), np.sin(phase)
    if gradient:
        return gaussian*u*co, gaussian*(dx_amp*co-u*kx*si), gaussian*(dy_amp*co-u*ky*si)
    lap = -2*np.pi**2*u + 2*(wx*hx+wy*hy) + w*(hxx+hyy)
    lap = lap + 2*(ux*sx+uy*sy) + u*(sx*sx+sy*sy-2/width**2)
    return gaussian*((lap + u*(k*k*index(x)-kx*kx-ky*ky))*co - 2*(dx_amp*kx+dy_amp*ky)*si)


def ray_phase(points, transverse, k):
    x, y = points.T
    unique, inverse = np.unique(x, return_inverse=True)
    distance = unique[:, None]*(1+QUAD_NODES)/2
    integral = unique/2*(np.sqrt(index(distance)-transverse**2) @ QUAD_WEIGHTS)
    slope = np.sqrt(index(x)-transverse**2)
    index_derivative = -1.4*np.pi*np.sin(2*np.pi*x)*(1+.35*np.cos(2*np.pi*x))
    return k*(integral[inverse]+transverse*y), k*slope, k*transverse, k*index_derivative/(2*slope)


def ray_envelopes(points):
    x, y = points.T
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    ax, ay = 2*np.pi*x, 2*np.pi*y
    sx, sy, cx, cy = np.sin(ax), np.sin(ay), np.cos(ax), np.cos(ay)
    harmonics = np.column_stack((ones, sx, cx, sy, cy))
    hx = 2*np.pi*np.column_stack((zeros, cx, -sx, zeros, zeros))
    hy = 2*np.pi*np.column_stack((zeros, zeros, zeros, cy, -sy))
    lap = -(2*np.pi)**2*np.column_stack((zeros, sx, cx, sy, cy))
    w, wx, wy = (v[:, None] for v in window(x, y))
    return w*harmonics, wx*harmonics+w*hx, wy*harmonics+w*hy, w*(lap-2*np.pi**2*harmonics)+2*(wx*hx+wy*hy)


def ray_design(points, envelopes, transverse, k, *, gradient=False):
    u, ux, uy, lap = envelopes
    phase, px, py, pxx = ray_phase(points, transverse, k)
    c, s, px, pxx = (v[:, None] for v in (np.cos(phase), np.sin(phase), px, pxx))

    def combine(left, right):
        return np.column_stack((left*c-right*s, left*s+right*c))

    if gradient:
        return combine(u, 0), combine(ux, u*px), combine(uy, u*py)
    return combine(lap, 2*(ux*px+uy*py)+u*pxx)


def wavevectors(residual, grid_size):
    analytic = hilbert(residual.reshape(grid_size, grid_size), axis=0)
    amplitude = np.abs(analytic)
    weight = amplitude**2 + .005*np.mean(amplitude**2) + np.finfo(float).tiny
    # The adjacent-point phase increment avoids the high-frequency attenuation of
    # differentiating the real-valued residual with centered finite differences.
    phase_steps = []
    for axis in (0, 1):
        data = np.moveaxis(analytic, axis, 0)
        cross = data[1:]*data[:-1].conj()
        increments = np.pad(cross, [(1, 1), (0, 0)], mode="edge")
        phase_steps.append(np.moveaxis(np.angle(increments[1:]+increments[:-1]), 0, axis)*grid_size)
    phase_steps[0] = np.where(weight > .01*np.mean(weight), phase_steps[0], 0.)
    return np.column_stack([a.ravel() for a in phase_steps])


def proposals(points, residual, initial_vectors, rng, n, k, method, count):
    direction = rng.uniform(-np.pi, np.pi, count)
    patches = np.full((count, 2), -1)
    if method == "guided":
        signal = residual**2
        p = signal + .06 * np.mean(signal) + np.finfo(float).tiny
        pick = rng.choice(len(points), count, p=p/p.sum())
        centers = points[pick]
        local_vectors = wavevectors(residual, n)[pick]
        local_vectors[count//2:] = initial_vectors[pick[count//2:]]
        direction = np.arctan2(local_vectors[:, 1], local_vectors[:, 0]) + rng.normal(0, .10, count)
    elif method == "pou":
        patches = rng.integers(0, 3, (count, 2))
        centers = np.clip((patches+.5)/3+rng.uniform(-.18, .18, (count, 2)), 0., 1.)
    else:
        centers = rng.uniform(0, 1, (count, 2))
    omega = k*np.sqrt(index(centers[:, 0]))*rng.choice([.92, 1, 1.08], size=count)
    width = rng.choice(np.array([3.5, 6., 11., 18.])/k, size=count)
    return np.column_stack((centers, width, omega*np.cos(direction), omega*np.sin(direction),
                            rng.uniform(0, 2*np.pi, count), patches))


def fit_phase(points, forcing, n, k, rng):
    # The direction search only reads the PDE data on a subset of fitting points.
    # It estimates the transverse slowness, then applies the physical eikonal law.
    rows = rng.choice(len(points), min(1200, len(points)), replace=False)
    sample, target = points[rows], forcing[rows]
    envelopes = ray_envelopes(sample)
    target_norm = np.linalg.norm(target)

    def objective(transverse):
        columns = ray_design(sample, envelopes, transverse, k)
        coeff = lstsq(columns, target, lapack_driver="gelsy", check_finite=False)[0]
        return np.linalg.norm(columns @ coeff-target)/target_norm

    carriers = wavevectors(forcing, n)
    mask = np.abs(forcing) > np.quantile(np.abs(forcing), .80)
    guide = np.clip(np.median(carriers[mask, 1])/k, -.61, .61)
    width = .58/k**.40
    local = np.clip(guide + np.linspace(-width, width, 9), -.64, .64)
    global_grid = np.linspace(-.64, .64, 28)
    grid = np.unique(np.r_[local, global_grid])
    scores = np.asarray([objective(t) for t in grid])
    candidates = []
    for i in np.argsort(scores)[:3]:
        bounds = grid[max(0, i-1)], grid[min(len(grid)-1, i+1)]
        candidates.append(minimize_scalar(objective, bounds=bounds, method="bounded", options=dict(xatol=1e-13)))
    return float(min(candidates, key=lambda result: result.fun).x)


def fit(spec):
    method, k, seed = (spec[key] for key in ("method", "k", "seed"))
    rng = np.random.default_rng(seed)
    n = max(36, int(np.ceil(.65*k)))
    clock = FitClock()
    with clock.measure("assemble"):
        points = square_grid(n, .5)
        forcing = exact(*points.T, k)[2]
        weight = 1 / np.sqrt(len(points))
        target = weight * forcing
    default = (12, 48, 96, 192, 384)
    budgets = spec.get("budgets", default)
    capacity = max(budgets)
    with clock.measure("solve"):
        solver = IncrementalQRSolver(target, capacity if method != "index" else 10,
                                     novelty=1e-8 if method == "index" else 1e-3)
        selector = BatchOrthogonalSelector(solver)
    predictions = []
    if method == "index":
        with clock.measure("select"):
            transverse = fit_phase(points, forcing, n, k, rng)
        with clock.measure("assemble"):
            columns = ray_design(points, ray_envelopes(points), transverse, k) * weight
        with clock.measure("select"):
            choices = selector.select(columns, columns.shape[1])
            picked = np.array([j for j, _, _ in choices])
        with clock.measure("solve"):
            coefficient = solver.coefficients()
        return points, [(transverse, picked, coefficient, solver.r[:solver.size, :solver.size].copy(), clock.report(),
                         peak_rss_mib(), float(np.linalg.norm(solver.residual) / np.linalg.norm(target)), {})]
    active = []
    with clock.measure("select"):
        carriers = wavevectors(forcing, n) if method == "guided" else None
    for budget in budgets:
        if method != "guided":
            with clock.measure("select"):
                atoms = proposals(points, target, carriers, rng, n, k, method, budget-len(active))
                active.extend(atoms)
            with clock.measure("assemble"):
                columns = gabor(points, np.asarray(active), k)*weight
            with clock.measure("solve"):
                solver.refactor(columns)
        while len(active) < budget:
            count = min(16, budget-len(active))
            with clock.measure("select"):
                atoms = proposals(points, solver.residual, carriers, rng, n, k, method, count*3)
            with clock.measure("assemble"):
                columns = gabor(points, atoms, k) * weight
            with clock.measure("select"):
                last = selector.select(columns, count)
                indices = [j for j, _, _ in last]
                active.extend(atoms[indices])
            if not indices:
                raise ValueError(f"{method} had no admissible column at budget {budget}")
        info = {}
        with clock.measure("solve"):
            coefficient = solver.coefficients()
            relative_residual = float(np.linalg.norm(solver.residual) / np.linalg.norm(target))
        predictions.append((None, np.asarray(active).copy(), coefficient, solver.r[:solver.size, :solver.size].copy(),
                            clock.report(), peak_rss_mib(), relative_residual, info))
    return points, predictions


def evaluate(spec, fitted):
    points, predictions = fitted
    k = spec["k"]
    check = evaluation_grid(k)
    truth, true_gradient, _ = exact(*check.T, k)
    evidence = point_evidence(points, points, check)
    result = []
    for transverse, atoms, coefficient, r, time, rss, residual, solver_info in predictions:
        values = np.empty(len(check))
        gradient = np.empty((len(check), 2))
        for start in range(0, len(check), 768):
            sl = slice(start, start + 768)
            xy = check[sl]
            if transverse is None:
                v, gx, gy = gabor(xy, atoms, k, gradient=True)
            else:
                v, gx, gy = (b[:, atoms] for b in ray_design(xy, ray_envelopes(xy), transverse, k, gradient=True))
            values[sl] = v @ coefficient
            gradient[sl, 0], gradient[sl, 1] = gx @ coefficient, gy @ coefficient
        dof = len(coefficient)
        result.append(dict(time, **evidence, **errors(values, gradient, truth, true_gradient, k), **solver_info,
                           **spectrum_metrics(svdvals(r), (len(points), dof)), budget=dof, dof=dof,
                           phase_slowness=transverse, relative_fit_residual=residual, peak_rss_mib=rss))
    return result
