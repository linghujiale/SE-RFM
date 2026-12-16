"""Reusing one adaptive scattering space for 36 held-out incidences."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import hankel1

from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver

from .bench import FitClock, SEEDS, field_errors, peak_rss_mib, point_evidence
from .scatter import SourceResponses, boundary_points, fit as fit_scattering, ordinary_shortlist, reference_data
from .scatter_fem import incident
from .scatter_geometry import RADIUS, domain, independent_domain_points, periodic_grid, radial_units, sample_bank


def configurations():
    return [dict(geometry="kite", k=80, method=method, seed=seed, budget=360)
            for seed in SEEDS for method in ("restart", "reuse")]


def shared_space(spec, angles):
    clock = FitClock()
    k, budget = spec["k"], spec["budget"]
    curves = domain(spec["geometry"])
    n = max(320, 7 * k)
    with clock.measure("assemble"):
        points = boundary_points(curves, n, 0.)
        response = SourceResponses(k, points, n, "joint")
        centers, theta, obstacles, layers = sample_bank(curves, 144, spec["seed"])
        atoms = response.model.bank(centers)
        training = periodic_grid(18, .21)
        training_rhs = np.column_stack([response.rhs(v) for v in -incident(points, k, training).T])
        rhs = np.column_stack([response.rhs(v) for v in -incident(points, k, angles).T])
        seed_ids = np.flatnonzero(layers == 1)[::12]
        storage = {}

    def assemble(indices):
        with clock.measure("assemble"):
            fresh = [j for j in indices if j not in storage]
            if fresh:
                storage.update(zip(fresh, response.columns(atoms[fresh]).T.copy()))
            return np.column_stack([storage[j] for j in indices])

    solver = IncrementalQRSolver(training_rhs[:, 0], budget, 1e-7)
    selector = BatchOrthogonalSelector(solver)
    starts = assemble(seed_ids)
    with clock.measure("solve"):
        solver.refactor(starts)
    accepted = seed_ids.tolist()
    available = np.ones(len(atoms), dtype=bool)
    available[seed_ids] = False
    n_sources = len(theta)
    mark = np.rint(theta * n / (2 * np.pi)).astype(int) % n
    while solver.size < budget:
        with clock.measure("select"):
            q = solver.q[:, :solver.size]
            coordinates = q.conj().T @ training_rhs
            residuals = training_rhs - q @ coordinates
            active = np.linalg.norm(residuals, axis=0).argmax()
            solver.rhs[:] = training_rhs[:, active]
            solver.projected_rhs[:solver.size] = coordinates[:, active]
            solver.residual[:] = residuals[:, active]
            point_residuals = np.fft.ifft(residuals[:n] / response.fft_weights[:, None], axis=0, norm="ortho")
            scores = np.linalg.norm(point_residuals[mark], axis=1)
            shortlist = ordinary_shortlist(scores, available[:n_sources], theta, obstacles, 72)
            modal = np.linalg.norm(residuals[n:], axis=1)
            reg = np.flatnonzero(available[n_sources:] & (modal > 2e-14))
            reg = reg[np.argsort(-modal[reg], kind="stable")[:24]] + n_sources
            shortlist = np.r_[shortlist[:72 - len(reg)], reg]
        if not len(shortlist):
            break
        prep = assemble(shortlist)
        with clock.measure("select"):
            choice = selector.select(prep, min(12, budget - solver.size))
        if not choice:
            shortlist = np.flatnonzero(available)
            prep = assemble(shortlist)
            with clock.measure("select"):
                choice = selector.select(prep, min(12, budget - solver.size))
        if not choice:
            break
        chosen = [shortlist[i] for i, _, _ in choice]
        available[chosen] = False
        accepted.extend(chosen)
    with clock.measure("solve"):
        m = solver.size
        coefficients = solve_triangular(solver.r[:m, :m], solver.q[:, :m].conj().T @ rhs) / solver.scales[:m, None]
    return [(response, atoms[accepted], column) for column in coefficients.T], points, clock.report()


def fit(spec):
    angles = periodic_grid(36)
    if spec["method"] == "reuse":
        solutions, points, timing = shared_space(spec, angles)
    else:
        solutions, timings = [], []
        for angle in angles:
            config = dict(spec, problem="plane", method="joint", angle=float(angle), budgets=[spec["budget"]])
            fitted = fit_scattering(config)
            atoms, coefficients, row = fitted.snapshots[-1]
            solutions.append((fitted.response, atoms, coefficients))
            timings.append({key: val for key, val in row.items() if key.startswith("time_")})
        points = fitted.fit_points
        timing = {key: sum(item[key] for item in timings) for key in timings[0]}
    return angles, solutions, points, {**timing, "peak_rss_mib": peak_rss_mib()}


def far_field(trace, k):
    frequencies = np.fft.fftfreq(len(trace), d=1. / len(trace)).astype(int)
    indices = abs(frequencies) <= int(np.ceil(k * RADIUS)) + 24
    modes = frequencies[indices]
    amplitudes = np.zeros(len(trace), dtype=np.complex128)
    amplitudes[indices] = (np.fft.fft(trace)[indices] * np.exp(-.5j * np.pi * modes)
                           / hankel1(modes, k * RADIUS))
    return np.sqrt(2. / (np.pi * k)) * np.exp(-.25j * np.pi) * np.fft.ifft(amplitudes)


def evaluate(spec, fitted):
    angles, solutions, fit_points, stats = fitted
    k = spec["k"]
    curves = domain(spec["geometry"])
    points, weights = independent_domain_points(curves)
    holdout = boundary_points(curves, 920, .71)
    circle_directions = radial_units(periodic_grid(256))
    outer = RADIUS * circle_directions
    traces, angular_rcs, errors, differences, inner_rms, outer_rms = [], [], [], [], [], []
    for (response, atoms, coefficients), angle in zip(solutions, angles):
        fine, coarse = reference_data(dict(spec, angle=angle), points)
        field = response.field(points, atoms, coefficients)
        errors.append(field_errors(*field, *fine, weights, k=k))
        differences.append(field_errors(*coarse, *fine, weights, k=k)["rel_hk1"])
        trace, gradient = response.field(outer, atoms, coefficients)
        traces.append(trace)
        independent_trace = response.field(holdout, atoms, coefficients)[0] + incident(holdout, k, angle)[:, 0]
        inner_rms.append(float(np.sqrt(np.mean(abs(independent_trace)**2))))
        outer_rms.append(float(np.sqrt(np.mean(abs(np.sum(circle_directions * gradient, axis=1) / k - 1j * trace)**2))))
        angular_rcs.append((2 * np.pi * abs(far_field(trace, k))**2).tolist())
    counts = [len(atoms) for _, atoms, _ in solutions]
    return [{**stats, **point_evidence(fit_points, fit_points, points), "budget": spec["budget"],
             "dof": float(np.median(counts)), "rel_l2": float(np.median([e["rel_l2"] for e in errors])),
             "rel_hk1": float(np.median([e["rel_hk1"] for e in errors])), "ref_diff": max(differences),
             "inner_rms": float(np.median(inner_rms)), "outer_rms_over_k": float(np.median(outer_rms)),
             "angles": angles.tolist(), "rcs_by_angle": angular_rcs, "field_errors_by_angle": errors}]
