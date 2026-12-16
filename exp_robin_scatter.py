"""Circular impedance correction and residual-adaptive source selection."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import lstsq
from scipy.special import hankel1, h1vp, j0, j1, jv, jvp, y0, y1

from exp5_impedance_ellipse import (
    OUTER_RADIUS, coverage_indices, ellipse_boundary, evaluate_reference, fitted_reference,
    on_boundary, polar_geometry, pressure, trial_experiment, weighted_errors,
)
from exp6_impedance_trilobe import trilobe_boundary, trilobe_reference_levels
from se_rfm.helmholtz2d import CircularImpedanceModes, _miller_bessel_sequence, _signed_bessel_sequence
from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver


JOINT_METHODS = ("joint_coarse", "joint_precision", "joint_partial", "joint_balanced")
SELECTION_CONTROLS = ("corrected_top", "corrected_coverage", "corrected_safeguarded")


class ImpedanceSources:
    """Evaluate a Hankel source and its coupled regular-wave correction."""

    def __init__(self, k, cutoff, *, fast_table=False):
        self.k = k
        self.modes = CircularImpedanceModes(k, OUTER_RADIUS, cutoff, fast_table=fast_table)

    def traces(self, x, y, centers, regular):
        distance = self.k * np.hypot(x[:, None] - centers[:, 0], y[:, None] - centers[:, 1])
        return j0(distance) + 1j * y0(distance) + regular @ self.modes.source_coefficients(centers)

    def fields(self, x, y, centers, coef, regular):
        dx, dy = x[:, None] - centers[:, 0], y[:, None] - centers[:, 1]
        radius = np.hypot(dx, dy)
        argument = self.k * radius
        derivative = -self.k * (j1(argument) + 1j * y1(argument)) / radius
        spectrum = self.modes.source_coefficients(centers) @ coef
        outgoing = (j0(argument) + 1j * y0(argument), dx * derivative, dy * derivative)
        return tuple(field @ coef + basis @ spectrum for field, basis in zip(outgoing, regular))


class JointImpedanceDictionary:
    """Hankel sources and independently selectable regular circular modes."""

    def __init__(self, k, cutoff, order, *, fast_table=False):
        if not 0 <= cutoff < order:
            raise ValueError("The joint dictionary needs a nonempty set of unresolved outer modes")
        self.k = k
        self.cutoff = cutoff
        self.order = order
        self.sources = ImpedanceSources(k, cutoff, fast_table=fast_table)
        self.regular = CircularImpedanceModes(k, OUTER_RADIUS, order, fast_table=fast_table)
        modes = self.regular.modes
        self.unresolved = abs(modes) > cutoff
        self.free_modes = modes[self.unresolved]
        argument = k * OUTER_RADIUS
        scale = np.sqrt(2 * np.pi * OUTER_RADIUS)
        self.outgoing = scale * (h1vp(self.free_modes, argument) - 1j * hankel1(self.free_modes, argument))
        self.incoming = scale * (jvp(self.free_modes, argument) - 1j * jv(self.free_modes, argument))

    def fit(self, x, y, regular, atoms, weights, *, trace_transform=None, outer_scale=1.):
        source = np.isnan(atoms[:, 2])
        order = atoms[~source, 2].astype(int)
        mode = order + self.order
        free = np.searchsorted(self.free_modes, order)
        trace = np.empty((len(x), len(atoms)), dtype=complex)
        outer = np.zeros((len(self.free_modes), len(atoms)), dtype=complex)
        trace[:, ~source] = regular[:, mode]
        outer[free, np.flatnonzero(~source)] = self.incoming[free]
        if np.any(source):
            centers = atoms[source, :2]
            m = self.regular.modes[:, None]
            radius = self.k * np.linalg.norm(centers, axis=1)
            angle = np.arctan2(centers[:, 1], centers[:, 0])
            bessel = (_signed_bessel_sequence(_miller_bessel_sequence(radius, self.order)).T
                      if self.regular.fast_table else jv(m, radius))
            spectrum = bessel * np.exp(-1j * m * angle)
            distance = self.k * np.hypot(x[:, None] - centers[:, 0], y[:, None] - centers[:, 1])
            correction = self.regular.reflection[~self.unresolved, None] * spectrum[~self.unresolved]
            start = self.order - self.cutoff
            trace[:, source] = j0(distance) + 1j * y0(distance) + regular[:, start:-start] @ correction
            outer[:, source] = self.outgoing[:, None] * spectrum[self.unresolved]
        inner = fft_columns(trace, weights) if trace_transform is None else trace_transform(trace)
        return np.vstack((inner, outer_scale*outer))

    def fields(self, x, y, atoms, coefficients, regular):
        source = np.isnan(atoms[:, 2])
        mode = atoms[~source, 2].astype(int) + self.order
        start = self.order - self.cutoff
        corrected = tuple(basis[:, start:-start] for basis in regular)
        return tuple(value + basis[:, mode] @ coefficients[~source]
                     for value, basis in zip(self.sources.fields(x, y, atoms[source, :2],
                                                                 coefficients[source], corrected), regular))

    def bank(self, sources):
        return np.vstack((np.column_stack((sources, np.full(len(sources), np.nan))),
                          np.column_stack((np.zeros((len(self.free_modes), 2)), self.free_modes))))

    def shortlist(self, residual, source_score, allowed, angles, groups, limit):
        ns = len(angles)
        mode_available = np.flatnonzero(allowed[ns:])
        modal_score = abs(residual[mode_available])
        # Reserve slots for modes carrying unresolved impedance residual. Rank the
        # remaining candidates by local inner-trace residual as for the source bank.
        influential = modal_score > 1e-13
        mode_available, modal_score = mode_available[influential], modal_score[influential]
        count = min(limit // 3, len(mode_available))
        modes = ns + mode_available[np.argsort(-modal_score, kind="stable")[:count]]
        sources = select_shortlist(source_score, allowed[:ns], angles / groups, limit - count)
        return np.r_[sources, modes]


def select_shortlist(score, allowed, angles, limit):
    """Keep pointwise residual leaders across angular sectors and across scales."""
    index = np.flatnonzero(allowed)
    if len(index) <= limit:
        return index
    half = limit // 2
    sectors = np.floor(angles[index] * half / (2. * np.pi)).astype(int) % half
    sector_order = np.lexsort((-score[index], sectors))
    _, first = np.unique(sectors[sector_order], return_index=True)
    balanced = index[sector_order[first]]
    excluded = np.isin(index, balanced)
    leaders = index[~excluded]
    nleader = limit - len(balanced)
    return np.r_[balanced, leaders[np.argsort(score[leaders], kind="stable")[-nleader:]]]


def center_bank(radius, seed, per_ring=112, fractions=(0.50, 0.65, 0.78, 0.89)):
    rng = np.random.default_rng(seed)
    fractions = np.asarray(fractions)
    angles = (np.arange(per_ring)[None, :] + rng.uniform(0., 1., (len(fractions), 1))) * (2. * np.pi / per_ring)
    radii = fractions[:, None] * radius(angles)[0]
    return np.column_stack((np.cos(angles).ravel(), np.sin(angles).ravel())) * radii.ravel()[:, None], angles.ravel()


def fft_weights(n):
    return np.sqrt(2. * np.pi / n) * (1. + np.fft.fftfreq(n, d=1. / n)**2)**0.75


def polar_derivatives(field, theta):
    value, ux, uy = field
    return value, np.cos(theta) * ux + np.sin(theta) * uy, -np.sin(theta) * ux + np.cos(theta) * uy


def audit_scores(solver, shortlist, columns):
    """Compare admissible projected scores at the current fitted space."""
    norms = np.linalg.norm(columns, axis=0)
    cols = columns / norms
    q = solver.q[:, :solver.size]
    orth = cols - q @ (q.conj().T @ cols)
    new = np.linalg.norm(orth, axis=0)
    gain = np.zeros(len(new))
    accepted = new >= solver.novelty
    gain[accepted] = np.abs(orth[:, accepted].conj().T @ solver.residual) / new[accepted]
    best = np.max(gain)
    return {
        "columns_before_batch": solver.size,
        "ratio": float(np.max(gain[shortlist]) / best) if best else 1.,
        "shortlist_admissible": int(np.count_nonzero(accepted[shortlist])),
        "full_bank_admissible": int(np.count_nonzero(accepted)),
    }


def adaptive(rhs, weights, fit_x, fit_y, fit_regular, model, centers, angles, budgets,
             q, shortlist_size, novelty, audit, target, error_indicator=None,
             certified_tolerance=None, initial_count=0, recover_stalled=False, joint=None, refine=None,
             selection_rule=None):
    solver = IncrementalQRSolver(rhs, budgets[-1], novelty=novelty)
    selector = BatchOrthogonalSelector(solver)
    n = len(weights)
    groups = len(fit_x) // n
    inner_rows = groups * n
    which = np.floor(angles / (2. * np.pi)).astype(int)
    where = np.rint(angles * n / (2. * np.pi)).astype(int) % n + which * n
    allowed = np.ones(len(centers), dtype=bool)
    cached = {}
    all_columns = None
    records = []
    active = []
    clocks = np.zeros(3)
    minimum_ratio = 1.
    maximum_mismatch = 0.
    reached = False
    recovered = 0
    assembled = initial_count

    def assemble(indices):
        if joint is not None:
            return joint.fit(fit_x, fit_y, fit_regular, centers[indices], weights)
        return fft_columns(model.traces(fit_x, fit_y, centers[indices], fit_regular), weights)

    def fit_block(shortlist):
        nonlocal assembled
        started = perf_counter()
        new = np.asarray([j for j in shortlist if j not in cached], dtype=int)
        if len(new):
            cached.update(zip(new, assemble(new).T.copy()))
            assembled += len(new)
        matrices = np.column_stack([cached[j] for j in shortlist])
        clocks[0] += perf_counter() - started
        return matrices

    if initial_count:
        started = perf_counter()
        seed_matrix = assemble(np.arange(initial_count))
        clocks[0] += perf_counter() - started
        started = perf_counter()
        solver.refactor(seed_matrix)
        clocks[1] += perf_counter() - started
        active = list(range(initial_count))
        allowed[:initial_count] = False
    for budget in budgets:
        if budget < initial_count:
            continue
        score_audit = [] if audit else None
        if refine is not None and budget > 120:
            started = perf_counter()
            rhs, weights, fit_x, fit_y, fit_regular = refine()
            n = len(weights)
            inner_rows = groups * n
            where = np.rint(angles * n / (2. * np.pi)).astype(int) % n + which * n
            replacement = IncrementalQRSolver(rhs, budgets[-1], novelty=novelty)
            cached.clear()
            all_columns = None
            clocks[0] += perf_counter() - started
            retained = fit_block(np.asarray(active)) if active else None
            started = perf_counter()
            if retained is not None:
                replacement.refactor(retained)
            solver = replacement
            selector = BatchOrthogonalSelector(solver)
            clocks[1] += perf_counter() - started
            reached = False
            refine = None
        while solver.size < budget and not reached:
            started = perf_counter()
            residual = abs(np.fft.ifft(solver.residual[:inner_rows].reshape(groups, n) / weights, norm="ortho")).ravel()
            score = residual[where]
            if joint is None:
                shortlist = select_shortlist(score, allowed, angles / groups, shortlist_size)
            else:
                shortlist = joint.shortlist(solver.residual[inner_rows:], score, allowed,
                                            angles, groups, shortlist_size)
            if not len(shortlist):
                break
            clocks[1] += perf_counter() - started
            if audit:
                if all_columns is None:
                    all_columns = assemble(np.arange(len(centers)))
                scores = audit_scores(solver, shortlist, all_columns)
                minimum_ratio = min(minimum_ratio, scores["ratio"])
                score_audit.append(scores)

            matrices = fit_block(shortlist)
            started = perf_counter()
            before = np.vdot(solver.residual, solver.residual).real
            count = min(q, budget - solver.size)
            if selection_rule is None:
                choice = selector.select(matrices, count)
            else:
                if selection_rule == "corrected_top":
                    ordered = shortlist[np.argsort(-score[shortlist], kind="stable")]
                else:
                    ordered = coverage_indices(shortlist, score, centers, active, len(shortlist))
                ordered = np.searchsorted(np.sort(shortlist), ordered)
                ordered = np.argsort(shortlist)[ordered]
                if selection_rule == "corrected_safeguarded":
                    corr = abs(matrices.conj().T @ solver.residual) / np.linalg.norm(matrices, axis=0)
                    worst, best = np.argmin(corr[ordered[:count]]), np.argmax(corr)
                    if np.max(corr[ordered[:count]]) < 0.8 * corr[best]:
                        best_at = np.flatnonzero(ordered == best)[0]
                        ordered[worst], ordered[best_at] = ordered[best_at], ordered[worst]
                choice = []
                for column in ordered:
                    accepted = selector.select(matrices[:, column:column + 1], 1)
                    choice.extend((column, gain, novelty) for _, gain, novelty in accepted)
                    if len(choice) == count:
                        break
            clocks[1] += perf_counter() - started
            if not choice and recover_stalled and (len(shortlist) < np.count_nonzero(allowed)):
                shortlist = np.flatnonzero(allowed)
                matrices = fit_block(shortlist)
                started = perf_counter()
                choice = selector.select(matrices, min(q, budget - solver.size))
                clocks[1] += perf_counter() - started
                recovered += int(bool(choice))
            after = np.vdot(solver.residual, solver.residual).real
            mismatch = abs((before - after) - sum(gain for _, gain, _ in choice))
            maximum_mismatch = max(maximum_mismatch, mismatch / max(before, 1e-300))
            if not choice:
                break
            chosen = shortlist[[column for column, _, _ in choice]]
            allowed[chosen] = False
            active.extend(chosen)
            reached = after <= target**2

        started = perf_counter()
        coeff = solver.coefficients()
        clocks[2] += perf_counter() - started
        r = solver.r[:solver.size, :solver.size]
        diagnostics = {
            "columns": solver.size, "budget": budget, "assembled": assembled,
            "seconds": float(sum(clocks)), "assembly_seconds": float(clocks[0]),
            "selection_seconds": float(clocks[1]), "backsolve_seconds": float(clocks[2]),
            "condition": float(np.linalg.cond(r)) if solver.size else None,
            "fit_h32": float(np.linalg.norm(solver.residual)), "min_bridge_ratio": minimum_ratio if audit else None,
            "max_energy_defect": maximum_mismatch, "stop_reached": bool(reached), "recovered_batches": recovered,
        }
        if audit:
            diagnostics["score_audit"] = score_audit
        if joint is not None:
            diagnostics.update({
                "independent_modes": int(sum(j >= len(angles) for j in active)),
                "fit_h32": float(np.linalg.norm(solver.residual[:inner_rows])),
                "fit_outer_l2_over_k": float(np.linalg.norm(solver.residual[inner_rows:])),
                "fit_inner_points": n,
            })
        if error_indicator is not None:
            started = perf_counter()
            diagnostics.update(error_indicator(centers[active], coeff))
            diagnostics["certificate_seconds"] = perf_counter() - started
            diagnostics["certified_stop"] = bool(diagnostics["eta"] <= certified_tolerance)
        records.append((centers[active], coeff, diagnostics))
        if diagnostics.get("certified_stop", False):
            break
    return records


def fft_columns(pointwise, weights):
    n, m = len(weights), pointwise.shape[1]
    block = np.fft.fft(pointwise.reshape(-1, n, m), axis=1, norm="ortho")
    return (weights[None, :, None] * block).reshape(-1, m)


def run(k, boundary, angle, sample, boundary_data, seed, budgets, method, *, q=8,
        shortlist_size=48, novelty=1e-4, audit=False, target=0.,
        error_indicator=None, certified_tolerance=None):
    begin = perf_counter()
    n = max(160, 4 * k)
    if method in ("coarse_robin", "joint_coarse", "joint_partial", "joint_balanced", *SELECTION_CONTROLS):
        n = max(144, int(np.ceil(3.25 * k)))
    if method in ("precision_robin", "joint_precision"):
        n = max(256, 8 * k)
    evaluation_n = max(n, 4 * k) if method in JOINT_METHODS else n
    check = on_boundary(2 * evaluation_n, False, 0.441, boundary)
    outer = on_boundary(2 * evaluation_n, True, 0.121, boundary)
    cutoff = int(np.ceil(k * OUTER_RADIUS)) + 24
    joint = None
    if method in JOINT_METHODS:
        if method == "joint_partial":
            cutoff = int(0.44 * k * OUTER_RADIUS)
        if method == "joint_balanced":
            cutoff = int(0.65 * k * OUTER_RADIUS)
        order = int(np.ceil(k * OUTER_RADIUS)) + 30
        joint = JointImpedanceDictionary(k, cutoff, order)
        model = joint.sources
        modes = joint.regular
    else:
        model = ImpedanceSources(k, cutoff)
        modes = model.modes
    def fit_rows(count):
        _, x, y, _ = on_boundary(count, False, radial_boundary=boundary)
        regular = modes.evaluate(x, y)
        weights = fft_weights(count)
        rhs = weights * np.fft.fft(boundary_data(x, y), norm="ortho")
        if joint is not None:
            rhs = np.r_[rhs, np.zeros(len(joint.free_modes))]
        return rhs, weights, x, y, regular

    rhs, weights, fit_x, fit_y, fit_regular = fit_rows(n)
    setup = perf_counter() - begin
    if method in ("adaptive_robin", "coarse_robin", "precision_robin", *JOINT_METHODS, *SELECTION_CONTROLS):
        begin = perf_counter()
        centers, angles = center_bank(boundary, seed)
        seed_count = 0
        if method != "adaptive_robin":
            if method in ("precision_robin", "joint_precision"):
                centers, angles = center_bank(boundary, seed, fractions=(0.5, 0.65, 0.78, 0.89, 0.93, 0.96))
            seed_count = int(np.ceil(0.62 * k)) + 12
            fixed_angle = np.linspace(0., 2. * np.pi, seed_count, endpoint=False)
            fixed_radius = 0.68 * boundary(fixed_angle)[0]
            fixed_sites = fixed_radius[:, None] * np.column_stack((np.cos(fixed_angle), np.sin(fixed_angle)))
            centers = np.vstack((fixed_sites, centers))
            angles = np.r_[fixed_angle, angles]
            q, shortlist_size = 12, 28
        if joint is not None:
            centers = joint.bank(centers)
            setup += perf_counter() - begin
        refine = None
        if method in ("joint_partial", "joint_balanced"):
            def refine():
                return fit_rows(max(256, 8 * k))

        records = adaptive(rhs, weights, fit_x, fit_y, fit_regular, model,
                           centers, angles, budgets, q, shortlist_size, novelty, audit, target,
                           error_indicator, certified_tolerance, seed_count,
                           method in ("precision_robin", "joint_precision", "joint_partial", "joint_balanced"), joint, refine,
                           method if method in SELECTION_CONTROLS else None)
    else:
        records = []
        for budget in budgets:
            begin = perf_counter()
            angles = 2. * np.pi * np.arange(budget) / budget
            r = 0.68 * boundary(angles)[0]
            centers = r[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
            v = model.traces(fit_x, fit_y, centers, fit_regular)
            matrix = weights[:, None] * np.fft.fft(v, norm="ortho", axis=0)
            assembly = perf_counter() - begin
            coeff, _, rank, sing = lstsq(matrix, rhs, cond=1e-12)
            elapsed = perf_counter() - begin
            records.append((centers, coeff, {
                "columns": budget, "budget": budget, "assembled": budget, "rank": int(rank),
                "seconds": elapsed, "assembly_seconds": assembly, "selection_seconds": 0.,
                "backsolve_seconds": elapsed - assembly, "condition": float(sing[0] / sing[rank-1]),
                "fit_h32": float(np.linalg.norm(matrix @ coeff - rhs)),
            }))
    if sample is None:
        history = [dict(row, setup_seconds=setup, seconds=row["seconds"] + setup) for _, _, row in records]
        return {"method": method, "angle": angle, "seed": seed, "history": history}
    theta, radius, measure, truth = sample
    x, y = radius * np.cos(theta), radius * np.sin(theta)
    field_basis = modes.evaluate(x, y, gradient=True)
    check_basis = modes.evaluate(check[1], check[2], gradient=True)
    out_basis = modes.evaluate(outer[1], outer[2], gradient=True)
    fields = model.fields if joint is None else joint.fields
    expected_trace = boundary_data(check[1], check[2])
    history = []
    for centers, coeff, row in records:
        values = polar_derivatives(fields(x, y, centers, coeff, field_basis), theta)
        trace = fields(check[1], check[2], centers, coeff, check_basis)[0] - expected_trace
        out = polar_derivatives(fields(outer[1], outer[2], centers, coeff, out_basis), outer[0])
        impedance = out[1] - 1j * k * out[0]
        row.update(weighted_errors(values, truth, measure, k))
        row.update({
            "setup_seconds": setup, "seconds": row["seconds"] + setup,
            "inner_rms": float(np.sqrt(np.mean(abs(trace)**2))),
            "inner_h32": float(np.linalg.norm(fft_weights(len(trace)) * np.fft.fft(trace, norm="ortho"))),
            "outer_rms_over_k": float(np.sqrt(np.mean(abs(impedance / k)**2))),
            "coefficient_l1": float(np.sum(abs(coeff))),
        })
        history.append(row)
    return {"method": method, "angle": angle, "seed": seed, "history": history}


def evaluate_case(k, boundary, name, profile, budgets, seeds, audit=False, legacy=False,
                  reference_degree=3, novelty=1e-4, methods=("fixed_robin", "adaptive_robin")):
    angles = (0.30, 1.05)
    t, theta = np.meshgrid((np.arange(16) + 0.391) / 16.,
                           2. * np.pi * (np.arange(144) + 0.331) / 144)
    t, theta = t.ravel(), theta.ravel()
    r, rt, _ = polar_geometry(t, theta, boundary)
    measure = r * rt
    refs = []
    if profile == "plane":
        levels = trilobe_reference_levels(k)[-2:]
        if reference_degree == 5:
            levels = [(max(20, 3 * k // 8), max(80, 11 * k // 5)),
                      (max(26, k // 2), max(96, 14 * k // 5))]
        elif reference_degree == 7:
            levels = [(max(19, 3 * k // 10), max(94, 8 * k // 5)),
                      (max(25, 4 * k // 10), max(126, 11 * k // 5))]
        for nr, nt in levels:
            solution, _ = fitted_reference(k, angles, nr, nt, boundary, degree=reference_degree)
            refs.append(evaluate_reference(solution, nr, nt, t, theta, boundary, degree=reference_degree))
    else:
        source_theta = np.array([0.259, 1.158, 3.280, 4.901])
        rho = boundary(source_theta)[0] * np.array([0.55, 0.71, 0.48, 0.70])
        source_centers = rho[:, None] * np.column_stack((np.cos(source_theta), np.sin(source_theta)))
        exact_model = ImpedanceSources(k, int(np.ceil(k * OUTER_RADIUS)) + 34)
        x, y = r * np.cos(theta), r * np.sin(theta)
        exact_basis = exact_model.modes.evaluate(x, y, gradient=True)
    records = []
    for j, angle in enumerate(angles):
        if profile == "plane":
            def trace(x, y):
                return pressure(k, angle, x, y)
            reference = tuple(v[:, j] for v in refs[-1])
            gap = weighted_errors(tuple(v[:, j] for v in refs[0]), reference, measure, k)
        else:
            coef = np.exp(1j * source_theta * (j + 1)) * np.array([0.3, -0.2, 0.4, 0.5])

            def trace(x, y):
                reg = exact_model.modes.evaluate(x, y)
                return exact_model.traces(x, y, source_centers, reg) @ coef

            reference = polar_derivatives(exact_model.fields(x, y, source_centers, coef, exact_basis), theta)
            gap = None

        for method in methods:
            for seed in (seeds[:1] if method == "fixed_robin" else seeds):
                row = run(k, boundary, angle, (theta, r, measure, reference), trace, seed, budgets, method,
                          audit=audit, novelty=novelty)
                row["reference_gap"] = gap
                records.append(row)
                latest = row["history"][-1]
                print(name, profile, k, angle, method, seed, latest["rel_hk1"],
                      latest["inner_rms"], latest["seconds"], flush=True)
        if legacy and profile == "plane":
            for method in ("mfs", "top_residual", "coverage", "safeguarded"):
                for seed in (seeds[:1] if method == "mfs" else seeds):
                    history = trial_experiment(k, angle, method, seed,
                                               (t, theta, measure, reference), False,
                                               radial_boundary=boundary, mfs_timing_repeats=3)
                    records.append({"method": method, "seed": seed, "angle": angle,
                                    "history": history, "reference_gap": gap})
    return {"geometry": name, "k": k, "profile": profile, "runs": records,
            "reference_degree": reference_degree, "novelty": novelty}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--k", nargs="+", type=int, default=[45, 60, 80])
    parser.add_argument("--geometry", choices=("ellipse", "trilobe"), nargs="+", default=["ellipse", "trilobe"])
    parser.add_argument("--profile", choices=("plane", "manufactured"), nargs="+", default=["plane", "manufactured"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[71, 91])
    parser.add_argument("--budgets", nargs="+", type=int, default=[24, 56, 88, 120, 168, 224])
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reference-degree", choices=(3, 5, 7), default=3, type=int)
    parser.add_argument("--novelty", default=1e-4, type=float)
    parser.add_argument("--methods", nargs="+", choices=("fixed_robin", "adaptive_robin", "coarse_robin", "precision_robin", *JOINT_METHODS, *SELECTION_CONTROLS),
                        default=("fixed_robin", "adaptive_robin"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    geom = {"ellipse": ellipse_boundary, "trilobe": trilobe_boundary}
    data = []
    for profile in args.profile:
        for name in args.geometry:
            for k in args.k:
                data.append(evaluate_case(k, geom[name], name, profile, args.budgets,
                                          args.seeds, args.audit, args.legacy, args.reference_degree, args.novelty,
                                          args.methods))
                pending = args.out.with_suffix(".tmp")
                pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
                pending.replace(args.out)


if __name__ == "__main__":
    main()
