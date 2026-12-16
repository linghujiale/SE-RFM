"""Nested phase-adapted and Gabor fits for the two-carrier layered problem."""

import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve, lstsq, svdvals
from scipy.optimize import minimize_scalar
from scipy.signal import hilbert

from exp_rev2_helmholtz import window
from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver, IncrementalSketchSolver

from .bench import FitClock, peak_rss_mib, point_evidence, spectrum_metrics
from .wave_problem import SEEDS, WAVENUMBERS, errors, evaluation_grid, exact, index, index_derivative
from .wave_rfm import gabor, proposals


BUDGETS = (48, 96, 192, 320, 480)
METHODS = ("uniform", "pou", "guided", "index")
SLOWNESS_GRID = np.linspace(-.55, .55, 34)


def configurations():
    core = [dict(k=k, method=method, seed=seed) for k in WAVENUMBERS for method in METHODS for seed in SEEDS]
    sketch = [dict(k=k, method="index_sketch", seed=seed) for k in (160, 200) for seed in SEEDS]
    return core + sketch


def points(k, rng):
    nx, ny = max(37, int(np.ceil(.50*k))), max(30, int(np.ceil(.32*k)))
    x = (np.arange(nx)+.5)/nx
    y = (np.arange(ny)+rng.uniform(.15, .85, (nx, ny)))/ny
    return np.column_stack((np.repeat(x, ny), y.ravel()))


def wavenumber_signal(target, side):
    analytic = hilbert(target.reshape(side, side), axis=0)
    estimates = []
    for axis in (0, 1):
        field = np.moveaxis(analytic, axis, 0)
        cross = field[1:]*field[:-1].conj()
        padded = np.pad(cross, [(1, 1), (0, 0)], mode="edge")
        estimates.append(np.moveaxis(np.angle(padded[1:]+padded[:-1]), 0, axis).ravel()*side)
    return np.column_stack(estimates)


class PhaseCache:
    """Numerical eikonal integrals of the given index, keyed by trial slowness."""

    def __init__(self, k):
        self.k = k
        self.nodes = np.linspace(0, 1, 513)
        self.index = index(self.nodes)
        self.integrals = {}

    def evaluate(self, points, beta):
        x, y = points.T
        phase = np.empty((len(x), len(beta)))
        for mode in np.unique(beta):
            if mode not in self.integrals:
                self.integrals[mode] = CubicSpline(self.nodes, np.sqrt(self.index-mode*mode)).antiderivative()
            selected = beta == mode
            phase[:, selected] = self.k*(self.integrals[mode](x)+mode*y)[:, None]
        root = np.sqrt(index(x[:, None])-beta**2)
        return phase, self.k*root, self.k*beta, self.k*index_derivative(x[:, None])/(2*root)


def window_envelope(points, envelope, ex, ey, lap):
    w, wx, wy = (f[:, None] for f in window(*points.T))
    return (w*envelope, wx*envelope+w*ex, wy*envelope+w*ey,
            w*(lap-2*np.pi**2*envelope)+2*(wx*ex+wy*ey))


def design_phase(points, atoms, cache, *, gradient=False):
    cx, cy, width, beta, shift = atoms.T
    x, y = points.T[:, :, None]
    dx, dy = x-cx, y-cy
    inv = 1/width**2
    sx, sy = -dx*inv, -dy*inv
    envelope = np.exp(-.5*(dx*dx+dy*dy)*inv)
    v, vx, vy, lap = window_envelope(points, envelope, sx*envelope, sy*envelope,
                                    (sx*sx+sy*sy-2*inv)*envelope)
    arg, px, py, pxx = cache.evaluate(points, beta)
    c, s = np.cos(arg+shift), np.sin(arg+shift)
    if gradient:
        return v*c, vx*c-v*px*s, vy*c-v*py*s
    return lap*c-(2*(vx*px+vy*py)+v*pxx)*s


def low_order_envelopes(points, degree):
    x, y = (2*p-1 for p in points.T)
    polynomials = [Legendre.basis(i) for i in range(degree+1)]
    def polynomial_data(t):
        return [np.column_stack([2**d*p.deriv(d)(t) for p in polynomials]) for d in (0, 1, 2)]
    X, Y = polynomial_data(x), polynomial_data(y)
    a, b = np.asarray([(i,j) for i in range(degree+1) for j in range(degree+1-i)]).T
    return window_envelope(points, X[0][:, a]*Y[0][:, b], X[1][:, a]*Y[0][:, b],
                           X[0][:, a]*Y[1][:, b], X[2][:, a]*Y[0][:, b]+X[0][:, a]*Y[2][:, b])


def discover_speeds(points, target, cache):
    # Variable projection on generic envelopes is a proposal guide only. None
    # of these envelopes enters the retained least-squares trial space.
    env, dx, dy, lap = low_order_envelopes(points, 3)
    tnorm = np.linalg.norm(target)

    def block(beta):
        arg, px, py, pxx = cache.evaluate(points, np.array([beta]))
        c, s = np.cos(arg), np.sin(arg)
        mixed = 2*(px*dx+py*dy)+env*pxx
        return np.column_stack((lap*c-mixed*s, lap*s+mixed*c))

    scout = [block(beta) for beta in SLOWNESS_GRID]

    def defect(fixed, candidate):
        a = np.column_stack((*fixed, candidate))
        coefficient = lstsq(a, target, cond=1e-10, lapack_driver="gelsy", check_finite=False)[0]
        return np.linalg.norm(target-a @ coefficient)/tnorm

    speeds, fixed, previous = [], [], 1.
    separation = max(.08, 8/cache.k)
    for _ in range(3):
        admissible = [i for i,beta in enumerate(SLOWNESS_GRID) if all(abs(beta-r)>separation for r in speeds)]
        m = min(admissible, key=lambda i: defect(fixed, scout[i]))
        bracket = (SLOWNESS_GRID[max(0,m-1)], SLOWNESS_GRID[min(len(SLOWNESS_GRID)-1,m+1)])
        result = minimize_scalar(lambda beta: defect(fixed, block(beta)), method="bounded",
                                 bounds=bracket, options={"xatol":3e-6})
        if previous-result.fun < .12*previous:
            break
        previous = result.fun
        speeds.append(float(result.x))
        fixed.append(block(result.x))
        if previous < .025:
            break
    for _ in range(2):
        for j,beta in enumerate(speeds):
            residual_blocks = [a for i,a in enumerate(fixed) if i != j]
            delta = min(.04, separation/2)
            bounds = (max(-.55,beta-delta), min(.55,beta+delta))
            res = minimize_scalar(lambda b: defect(residual_blocks, block(b)), bounds=bounds,
                                  method="bounded", options={"xatol":3e-7})
            speeds[j], fixed[j] = float(res.x), block(res.x)
    return np.array(speeds)


def phase_reservoir(rng):
    beta = np.repeat(SLOWNESS_GRID, 128)
    n = len(beta)
    centers = rng.uniform(.02, .98, (n, 2))
    widths = np.exp(rng.uniform(np.log(.12), np.log(.95), n))
    return np.column_stack((centers, widths, beta, rng.uniform(0, 2*np.pi, n)))


def shortlist(probe, residual, speeds, reservoir, k, rng, count):
    mass = residual**2 + .08*np.mean(residual**2) + np.finfo(float).tiny
    centers = probe[rng.choice(len(probe), count, p=mass/mass.sum())].copy()
    centers[count//2:] = rng.uniform(.02, .98, (count-count//2, 2))
    beta = rng.choice(speeds, count)
    dev = max(.0025, .65/k)
    beta[:count//4] += dev*rng.choice([-1., 1.], count//4)
    widths = np.exp(rng.uniform(np.log(.18), np.log(.85), count))
    phase = rng.uniform(0, 2*np.pi, count)
    proposed = np.column_stack((centers, widths, np.clip(beta, -.55, .55), phase))
    proposed[-4:] = reservoir[rng.choice(len(reservoir), 4, replace=False)]
    return proposed


def guided_atoms(probe, fit_residual, reference_vectors, side, k, rng, count):
    # Limit concentration in one residual peak. A wide proposal distribution
    # also leaves directions available after the local response loses rank.
    mass = np.abs(fit_residual) + .35*np.mean(np.abs(fit_residual)) + np.finfo(float).tiny
    mass = np.minimum(mass, np.quantile(mass, .92))
    j = rng.choice(len(probe), count, p=mass/mass.sum())
    location = probe[j]
    cache = wavenumber_signal(fit_residual, side)[j]
    cache[count//2:] = reference_vectors[j[count//2:]]
    theta = np.arctan2(cache[:, 1], cache[:, 0])+rng.normal(0,.09,count)
    omega = k*np.sqrt(index(location[:, 0]))
    orientation = np.hypot(cache[:, 0], cache[:, 1])
    local = np.clip(orientation, .88*omega, 1.12*omega)
    norm = .55*omega+.45*local
    norm *= rng.choice([.95,1.,1.05], count)
    width = rng.choice([4., 8., 14., 20.], count)/k
    candidates = np.column_stack((location, width, norm*np.cos(theta), norm*np.sin(theta),
                                  rng.uniform(0, 2*np.pi, count), np.full((count,2), -1)))
    explore = max(2, count//8)
    candidates[-explore:] = proposals(probe, fit_residual, None, rng, side, k, "uniform", explore)
    return candidates


def stable_gabor_coefficients(solver, penalty):
    """Ridge fit on normalized Gabor responses, using the retained QR factor."""
    n = solver.size
    r = solver.r[:n, :n]
    normal = r.T @ r
    normal.flat[::n+1] += penalty**2
    scaled = cho_solve(cho_factor(normal, check_finite=False), r.T @ solver.projected_rhs[:n], check_finite=False)
    return scaled/solver.scales[:n]


def fit(spec):
    k, method, seed = (spec[key] for key in ("k", "method", "seed"))
    rng = np.random.default_rng(seed)
    adapted = method.startswith("index")
    penalty = spec.get("gabor_penalty", .025)
    budgets = spec.get("budgets", BUDGETS)
    clock = FitClock()
    with clock.measure("assemble"):
        fit_points = points(k, rng)
        side = max(37, int(np.ceil(.47*k)))
        grid = (np.arange(side)+.293)/side
        probe = np.column_stack((np.repeat(grid, side), np.tile(grid, side)))
        probe_target = exact(*probe.T, k)[2]
        target = exact(*fit_points.T, k)[2]
        weight = 1/np.sqrt(len(target))
        target *= weight
        cache = PhaseCache(k) if adapted else None

    def design(p, atoms, gradient=False):
        if adapted:
            return design_phase(p, atoms, cache, gradient=gradient)
        return gabor(p, atoms, k, gradient=gradient)

    with clock.measure("select"):
        if adapted:
            pick = rng.choice(len(probe), min(720, len(probe)), replace=False)
            speeds = discover_speeds(probe[pick], probe_target[pick], cache)
            reservoir = phase_reservoir(np.random.default_rng(seed+77199))
        else:
            speeds = None
        if method == "guided":
            vectors = wavenumber_signal(probe_target, side)
    with clock.measure("solve"):
        novelty = 2e-8 if adapted else (spec.get("guided_novelty", .02) if method == "guided" else 1e-4)
        solver = IncrementalQRSolver(target, max(budgets), novelty=novelty)
        selector = BatchOrthogonalSelector(solver)
    history, active = [], []
    sketch = None
    with clock.measure("assemble"):
        marker = np.empty((len(probe), max(budgets)), order="F") if method not in ("uniform","pou") else None
        fit_columns = np.empty((len(target), max(budgets)), order="F") if method != "index" else None
    probe_residual = probe_target.copy()
    for budget in budgets:
        if method in ("uniform", "pou"):
            with clock.measure("select"):
                start = len(active)
                new = proposals(fit_points, target, None, rng, side, k, method, budget-start)
                active.extend(new)
            with clock.measure("assemble"):
                for i in range(0, len(new), 32):
                    block = new[i:i+32]
                    fit_columns[:, start+i:start+i+len(block)] = weight*design(fit_points, block)
            with clock.measure("solve"):
                solver.refactor(fit_columns[:, :budget])
        while solver.size < budget:
            start = solver.size
            batch = min(16, budget-start)
            with clock.measure("select"):
                num = max(48, batch*3)
                if adapted:
                    new = shortlist(probe, probe_residual, speeds, reservoir, k, rng, num)
                else:
                    new = guided_atoms(probe, probe_residual, vectors, side, k, rng, num)
            with clock.measure("assemble"):
                columns = weight*design(fit_points, new)
            with clock.measure("select"):
                choice = selector.select(columns, batch)
                if not choice:
                    raise ValueError(f"No admissible column at {k=}, {method=}, {start=}")
                indices = [j for j,_,_ in choice]
                accepted = new[indices]
                active.extend(accepted)
            with clock.measure("assemble"):
                if fit_columns is not None:
                    fit_columns[:, start:solver.size] = columns[:, indices]
                marker[:, start:solver.size] = design(probe, accepted)
            with clock.measure("solve"):
                coeff = solver.coefficients() if adapted else stable_gabor_coefficients(solver, penalty)
                probe_residual = probe_target-marker[:, :solver.size] @ coeff
        with clock.measure("solve"):
            if method == "index_sketch" and budget >= 320:
                old = history[-1][1]
                if sketch is None:
                    sketch = IncrementalSketchSolver(len(target), max(budgets), np.random.default_rng(seed+1885), kind="count")
                for first in range(sketch.factor.size, solver.size, 24):
                    sketch.append(fit_columns[:, first:min(first+24,solver.size)])
                coeff, diagnostics = sketch.solve(fit_columns[:, :solver.size], target, initial_coefficients=old)
                info = {"iters": diagnostics["iterations"], "cond_lsqr": diagnostics["lsqr_acond"]}
                probe_residual = probe_target-marker[:, :solver.size] @ coeff
            else:
                coeff = solver.coefficients() if adapted else stable_gabor_coefficients(solver, penalty)
                info = {} if adapted else {"ridge_parameter": penalty}
            audit_residual = solver.residual if fit_columns is None else target-fit_columns[:, :budget] @ coeff
            fit_residual = np.linalg.norm(audit_residual)/np.linalg.norm(target)
        history.append((np.asarray(active).copy(), coeff, solver.r[:budget,:budget].copy(), clock.report(),
                        peak_rss_mib(), float(fit_residual), info))
    return fit_points, probe, history, speeds, cache


def evaluate(spec, fitted):
    fit_points, probe, history, speeds, cache = fitted
    k = spec["k"]
    if "calibration" in spec:
        from exp_rev2_helmholtz import square_grid
        check = square_grid(max(181,2*k+1), .415)
    else:
        check = evaluation_grid(k)
    truth, true_gradient, _ = exact(*check.T, k)
    evidence = point_evidence(fit_points, probe, check)
    rows = []
    atoms = history[-1][0]
    coefficients = np.zeros((len(atoms), len(history)))
    for i, (_, coef, *_) in enumerate(history):
        coefficients[:len(coef), i] = coef
    values = np.empty((len(check), len(history)))
    gradient = np.empty((len(check), 2, len(history)))
    for start in range(0, len(check), 720):
        sl = slice(start, start+720)
        if cache is None:
            v, gx, gy = gabor(check[sl], atoms, k, gradient=True)
        else:
            v, gx, gy = design_phase(check[sl], atoms, cache, gradient=True)
        values[sl] = v @ coefficients
        gradient[sl,0], gradient[sl,1] = gx @ coefficients, gy @ coefficients
    for i, (accepted, coef, r, times, rss, residual, extra) in enumerate(history):
        dof = len(coef)
        rows.append(dict(times, **evidence, **errors(values[:,i], gradient[:,:,i], truth, true_gradient,k), **extra,
                         **spectrum_metrics(svdvals(r), (len(fit_points), dof)), budget=dof, dof=dof,
                         peak_rss_mib=rss, relative_fit_residual=residual,
                         proposed_guides=None if speeds is None else speeds.tolist(),
                         reservoir_size=0 if speeds is None else 128*len(SLOWNESS_GRID),
                         accepted_slownesses=None if speeds is None else np.unique(accepted[:,3]).tolist()))
    return rows
