"""Matched-budget Helmholtz scattering benchmark with a fitted Q3 FEM reference."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from se_rfm.helmholtz2d import (
    complex_cylindrical_hankel_atoms_2d,
    complex_planewave_atoms_2d,
    solve_complex_svd,
)


OUTER_RADIUS = 0.65
AXES = (0.25, 0.17)
DEGREE = 3
BUDGETS = (24, 40, 56, 72, 88, 104, 120)
METHODS = ("mfs", "uniform", "top_residual", "coverage", "correlation", "safeguarded")


def ellipse_boundary(theta):
    """Return the obstacle radius and its angular derivative."""
    ax, ay = AXES
    radius = (np.cos(theta) ** 2 / ax**2 + np.sin(theta) ** 2 / ay**2) ** -0.5
    derivative = radius**3 * np.sin(theta) * np.cos(theta) * (ax**-2 - ay**-2)
    return radius, derivative


def polar_geometry(t, theta, radial_boundary=ellipse_boundary):
    """Return radius and its two derivatives for a fitted obstacle-to-circle map."""
    inner_radius, derivative = radial_boundary(theta)
    radius_t = OUTER_RADIUS - inner_radius
    return inner_radius + t * radius_t, radius_t, (1 - t) * derivative


def lagrange(x, degree=DEGREE):
    nodes = np.linspace(0, 1, degree + 1)
    basis = []
    derivative = []
    for j, node in enumerate(nodes):
        other = np.delete(nodes, j)
        polynomial = Polynomial.fromroots(other) / np.prod(node - other)
        basis.append(polynomial(x))
        derivative.append(polynomial.deriv()(x))
    return np.stack(basis, axis=-1), np.stack(derivative, axis=-1)


def physical_derivatives(t_derivative, theta_derivative, radius, radius_t, radius_theta):
    radial = t_derivative / radius_t[..., None]
    angular = (theta_derivative - radius_theta[..., None] * radial) / radius[..., None]
    return radial, angular


def pressure(k, angle, x, y):
    return -np.exp(1j * k * (np.cos(angle) * x + np.sin(angle) * y))


def fitted_reference(k, angles, nr, nt, radial_boundary=ellipse_boundary, *, degree=DEGREE):
    """Solve the weak Helmholtz problem on the exact radial coordinate map."""
    started = perf_counter()
    ht, ha = 1 / nr, 2 * np.pi / nt
    side = degree + 1
    width = side**2
    q, w = leggauss(degree + 2)
    q = (q + 1) / 2
    w = w / 2
    l, dl = lagrange(q, degree)
    values = np.einsum("qi,sj->qsij", l, l).reshape(len(q)**2, width)
    deriv_t = np.einsum("qi,sj->qsij", dl / ht, l).reshape(len(q)**2, width)
    deriv_a = np.einsum("qi,sj->qsij", l, dl / ha).reshape(len(q)**2, width)
    wr = (w[:, None] * w[None, :] * ht * ha).ravel()
    # The last radial shape function is one at the impedance boundary.
    outer_mass = OUTER_RADIUS * ha * (l.T @ (w[:, None] * l))
    t_quad, a_quad = [v.ravel() for v in np.meshgrid(q, q, indexing="ij")]
    a = (np.arange(nt)[:, None] + a_quad) * ha
    ntheta = degree * nt
    ndof = (degree * nr + 1) * ntheta
    theta_nodes = ((degree * np.arange(nt)[:, None] + np.arange(side)) % ntheta)
    rows, cols, entries = [], [], []
    for ir in range(nr):
        t = (ir + t_quad) * ht
        rad, dr, da = polar_geometry(t, a, radial_boundary)
        grad_r, grad_a = physical_derivatives(deriv_t, deriv_a, rad, dr, da)
        weights = wr * rad * dr
        local = (
            np.einsum("eqi,eq,eqj->eij", grad_r, weights, grad_r)
            + np.einsum("eqi,eq,eqj->eij", grad_a, weights, grad_a)
            - k**2 * np.einsum("qi,eq,qj->eij", values, weights, values)
        ).astype(complex)
        if ir == nr - 1:
            local[:, -side:, -side:] -= 1j * k * outer_mass
        nodes = ((degree * ir + np.arange(side))[None, :, None] * ntheta
                 + theta_nodes[:, None, :]).reshape(nt, width)
        rows.append(np.repeat(nodes, width, axis=1).ravel())
        cols.append(np.tile(nodes, (1, width)).ravel())
        entries.append(local.ravel())
    matrix = coo_matrix(
        (np.concatenate(entries), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)
    ).tocsc()
    theta = np.arange(ntheta) * (2 * np.pi / ntheta)
    inner_radius, _, _ = polar_geometry(0, theta, radial_boundary)
    boundary = np.stack([
        pressure(k, angle, inner_radius * np.cos(theta), inner_radius * np.sin(theta))
        for angle in angles
    ], axis=1)
    factor = splu(matrix[ntheta:, ntheta:])
    solution = np.vstack([boundary, factor.solve(-matrix[ntheta:, :ntheta] @ boundary)])
    return solution, perf_counter() - started


def evaluate_reference(solution, nr, nt, t, theta, radial_boundary=ellipse_boundary, *, degree=DEGREE):
    rt = t * nr
    at = theta * nt / (2 * np.pi)
    ir, ia = rt.astype(int), at.astype(int)
    lv, dlv = lagrange(rt - ir, degree)
    la, dla = lagrange(at - ia, degree)
    ntheta = degree * nt
    nodes = (
        (degree * ir[:, None, None] + np.arange(degree + 1)[None, :, None]) * ntheta
        + (degree * ia[:, None, None] + np.arange(degree + 1)[None, None, :]) % ntheta
    )
    local = solution[nodes]
    u = np.einsum("qi,qj,qijm->qm", lv, la, local)
    ut = nr * np.einsum("qi,qj,qijm->qm", dlv, la, local)
    ua = nt / (2 * np.pi) * np.einsum("qi,qj,qijm->qm", lv, dla, local)
    return (u, *physical_derivatives(ut, ua, *polar_geometry(t, theta, radial_boundary)))


def weighted_errors(approx, ref, weights, k):
    norm = lambda z: float(np.dot(weights, abs(z)**2))
    delta = [norm(a - b) for a, b in zip(approx, ref)]
    base = [norm(b) for b in ref]
    return {
        "rel_l2": float(np.sqrt(delta[0] / base[0])),
        "rel_hk1": float(np.sqrt((k**2 * delta[0] + sum(delta[1:])) / (k**2 * base[0] + sum(base[1:])))),
    }


def on_boundary(count, outer, offset=0, radial_boundary=ellipse_boundary):
    theta = 2 * np.pi * (np.arange(count) + offset) / count
    radius, _, derivative = polar_geometry(int(outer), theta, radial_boundary)
    return theta, radius * np.cos(theta), radius * np.sin(theta), np.hypot(radius, derivative)


def coverage_indices(shortlist, score, centers, old, count):
    distance2 = np.min(np.sum((centers[shortlist, None] - centers[old][None, :])**2, axis=2), axis=1)
    normalized_score = score[shortlist] / max(float(np.max(score[shortlist])), 1e-15)
    chosen = []
    for _ in range(count):
        merit = (0.35 + distance2 / max(float(np.max(distance2)), 1e-15)) * (0.08 + normalized_score)
        merit[chosen] = -np.inf
        index = int(np.argmax(merit))
        chosen.append(index)
        distance2 = np.minimum(distance2, np.sum((centers[shortlist] - centers[shortlist[index]])**2, axis=1))
    return shortlist[chosen].copy()


def trial_experiment(k, angle, method, seed, sample, quick, first_batch_trace=None,
                     *, radial_boundary=ellipse_boundary, mfs_timing_repeats=1, audit=False):
    started = perf_counter()
    rng = np.random.default_rng(seed)
    if sample is not None:
        t, theta = sample[:2]
        rad, _, _ = polar_geometry(t, theta, radial_boundary)
    n = max(256, 8 * int(k))
    probe_n = 2 * n
    inner = on_boundary(n, False, radial_boundary=radial_boundary)
    outer = on_boundary(n, True, 0.25, radial_boundary)
    probe = on_boundary(probe_n, False, 0.5, radial_boundary)
    inner_eval = on_boundary(probe_n, False, 0.875, radial_boundary)
    outer_probe = on_boundary(probe_n, True, 0.625, radial_boundary)
    ns = 144
    fractions = np.array([0.55, 0.75, 0.91])
    phase = 2 * np.pi * (np.arange(ns) + 0.125) / ns
    theta_s = np.tile(phase, len(fractions))
    rad_s, _, _ = polar_geometry(0, theta_s, radial_boundary)
    radius = rad_s * np.repeat(fractions, ns)
    centers = np.column_stack((radius * np.cos(theta_s), radius * np.sin(theta_s)))
    source_weight = 0.60 + 0.40 * np.repeat(fractions, ns)
    probe_map = np.floor(theta_s / (2 * np.pi) * probe_n).astype(int) % probe_n
    nplane = 12
    uses_planes = method != "mfs"
    angles = 2 * np.pi * (np.arange(nplane) + rng.uniform()) / nplane
    directions = np.column_stack((np.cos(angles), np.sin(angles)))

    def atoms(x, y, indices):
        arrays = complex_cylindrical_hankel_atoms_2d(x, y, centers[indices], k)[:3]
        if uses_planes:
            waves = complex_planewave_atoms_2d(x, y, directions, np.full(nplane, k), (0., 0.))[:3]
            arrays = tuple(np.column_stack((w, h)) for w, h in zip(waves, arrays))
        return arrays

    def robin(grid, indices):
        ang, x, y, _ = grid
        v, vx, vy = atoms(x, y, indices)
        return np.cos(ang)[:, None] * vx + np.sin(ang)[:, None] * vy - 1j * k * v

    wi = np.sqrt(k * inner[3] * 2 * np.pi / n)
    wo = np.sqrt(outer[3] * 2 * np.pi / (k * n))
    rhs = np.concatenate((wi * pressure(k, angle, inner[1], inner[2]), np.zeros(n)))
    probe_rhs = pressure(k, angle, probe[1], probe[2])
    evaluation_rhs = pressure(k, angle, inner_eval[1], inner_eval[2])
    budgets = BUDGETS[:3] if quick else BUDGETS
    pending_pairs = []
    if method == "mfs":
        records = []
        setup_cost = perf_counter() - started
        for budget in budgets:
            indices = ns + np.floor(np.arange(budget) * ns / budget).astype(int)
            timings = []
            for _ in range(mfs_timing_repeats):
                single_started = perf_counter()
                matrix = np.vstack((wi[:, None] * atoms(inner[1], inner[2], indices)[0],
                                    wo[:, None] * robin(outer, indices)))
                coef, _ = solve_complex_svd(matrix, rhs)
                timings.append(perf_counter() - single_started)
            elapsed = setup_cost + float(np.median(timings))
            records.append((budget, indices, coef, elapsed, {}))
    else:
        all_indices = np.arange(len(centers))
        chosen = rng.permutation(ns)[:BUDGETS[0] - nplane]
        permutation = rng.permutation(np.setdiff1d(all_indices, chosen))
        if method == "uniform":
            indices = np.r_[chosen, permutation[:budgets[-1] - budgets[0]]]
        else:
            indices = all_indices
        matrix = np.vstack((wi[:, None] * atoms(inner[1], inner[2], indices)[0],
                            wo[:, None] * robin(outer, indices)))
        column_indices = np.zeros(len(all_indices), dtype=int)
        column_indices[indices] = nplane + np.arange(len(indices))
        columns = matrix[:, nplane:]
        norms = np.linalg.norm(columns, axis=0)
        probe_matrix = atoms(probe[1], probe[2], indices)[0] if method != "uniform" else None
        setup_end = perf_counter()
        fit_seconds = 0.0
        marking_seconds = 0.0
        rhs_norm = np.linalg.norm(rhs)
        records = []
        info = {}
        for budget in budgets:
            fit_start = perf_counter()
            active = np.r_[np.arange(nplane), column_indices[chosen]]
            if len(np.unique(active)) != budget:
                raise RuntimeError(f"{method} assembled {len(np.unique(active))} distinct columns at budget {budget}.")
            coef, _ = solve_complex_svd(matrix[:, active], rhs)
            residual = rhs - matrix[:, active] @ coef
            if "previous_norm" in info:
                info["actual_drop"] = float(1 - (np.linalg.norm(residual) / info.pop("previous_norm"))**2)
            fit_end = perf_counter()
            fit_seconds += fit_end - fit_start
            stage_info = info
            if audit:
                stage_info.update(
                    relative_fit_residual=float(np.linalg.norm(residual) / rhs_norm),
                    assembly_seconds=setup_end - started,
                    cumulative_marking_seconds=marking_seconds,
                    cumulative_fit_seconds=fit_seconds,
                )
            records.append((budget, chosen.copy(), coef, fit_end - started, stage_info))
            if budget == budgets[-1]:
                break
            marking_start = perf_counter()
            if method == "uniform":
                addition, permutation = permutation[:16], permutation[16:]
                info = {}
            else:
                available = np.setdiff1d(all_indices, chosen)
                probe_residual = abs(probe_rhs - probe_matrix[:, active] @ coef)
                score = probe_residual[probe_map] * source_weight
                shortlist = available[np.argsort(-score[available], kind="stable")[:64]]
                if method == "top_residual":
                    addition = shortlist[:16]
                elif method == "correlation":
                    correlation = abs(columns[:, available].conj().T @ residual) / norms[available]
                    addition = available[np.argsort(-correlation, kind="stable")[:16]]
                else:
                    addition = coverage_indices(shortlist, score, centers, chosen, 16)
                info = {}
                if method == "safeguarded":
                    correlations = abs(columns[:, shortlist].conj().T @ residual) / norms[shortlist]
                    score_by_index = dict(zip(shortlist, correlations))
                    selected_scores = np.array([score_by_index[j] for j in addition])
                    best = int(np.argmax(correlations))
                    normalized_max = float(correlations[best] / max(np.linalg.norm(residual), 1e-300))
                    replaced = bool(selected_scores.max() < 0.8 * correlations[best])
                    if replaced:
                        addition[np.argmin(selected_scores)] = shortlist[best]
                    info = {
                        "replaced": replaced, "previous_norm": float(np.linalg.norm(residual)),
                        "certificate": (0.8 * normalized_max)**2,
                    }
                if first_batch_trace is not None and budget == budgets[0]:
                    first_batch_trace.update(
                        source_centers=centers.tolist(),
                        probe_points=np.column_stack((probe[1], probe[2])).tolist(),
                        probe_residual=probe_residual.tolist(),
                        initial_indices=chosen.tolist(),
                        shortlist_indices=shortlist.tolist(),
                        added_indices=addition.tolist(),
                        safeguard_replaced=info.get("replaced"),
                        shortlist_certificate=info.get("certificate"),
                    )
            marking_seconds += perf_counter() - marking_start
            compare_this_stage = method == "top_residual" or (method == "coverage" and budget > budgets[0])
            if audit and sample is not None and compare_this_stage and budget in BUDGETS[:3]:
                pending_pairs.append((stage_info, chosen.copy(), shortlist.copy(), score.copy()))
            chosen = np.r_[chosen, addition]

    if sample is None:
        return [dict(dof=budget, seconds=elapsed, **info) for budget, _, _, elapsed, info in records]

    paired_records = []
    for stage, old, shortlist, score in pending_pairs:
        pair = {"source_ids_before": old.tolist(), "shortlist_ids": shortlist.tolist(), "outcomes": {}}
        alternatives = {
            "top_residual": shortlist[:16],
            "coverage": coverage_indices(shortlist, score, centers, old, 16),
        }
        for label, added in alternatives.items():
            active = np.r_[old, added]
            fit_columns = np.r_[np.arange(nplane), column_indices[active]]
            coef, _ = solve_complex_svd(matrix[:, fit_columns], rhs)
            angles = np.sort(np.unique(theta_s[added]))
            largest_gap = np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
            outcome = {"added_source_ids": added.tolist(),
                       "angular_span_deg": float(np.degrees(2 * np.pi - largest_gap))}
            pair["outcomes"][label] = outcome
            paired_records.append((active, coef, outcome))
        stage["paired_step"] = pair

    # Reuse evaluation values across budgets. This cache is built after the
    # solver clock has stopped, so it does not contribute to reported times.
    evaluation_indices = np.unique(np.concatenate(
        [active for _, active, _, _, _ in records] + [active for active, _, _ in paired_records]
    ))
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    v, vx, vy = atoms(rad * cos_theta, rad * sin_theta, evaluation_indices)
    inner_values = atoms(inner_eval[1], inner_eval[2], evaluation_indices)[0]
    outer_values = robin(outer_probe, evaluation_indices)
    def evaluate(active, coef):
        indices = np.searchsorted(evaluation_indices, active)
        if uses_planes:
            indices = np.r_[np.arange(nplane), nplane + indices]
        u = v[:, indices] @ coef
        gx, gy = vx[:, indices] @ coef, vy[:, indices] @ coef
        radial = cos_theta * gx + sin_theta * gy
        angular = -sin_theta * gx + cos_theta * gy
        errors = weighted_errors((u, radial, angular), sample[3], sample[2], k)
        inner_err = inner_values[:, indices] @ coef - evaluation_rhs
        outer_err = outer_values[:, indices] @ coef
        errors.update(inner_rms=float(np.sqrt(np.average(abs(inner_err)**2, weights=inner_eval[3]))),
                      outer_scaled_rms=float(np.sqrt(np.average(abs(outer_err / k)**2, weights=outer_probe[3]))))
        return errors

    for active, coef, outcome in paired_records:
        outcome.update(evaluate(active, coef))
    output = [dict(evaluate(active, coef), dof=budget, seconds=elapsed, **info)
              for budget, active, coef, elapsed, info in records]
    return output


def run_case(k, repeats, quick, methods=METHODS, first_batch_traces=None, *,
             radial_boundary=ellipse_boundary, evaluation_shape=(24, 192), reference_levels=None,
             mfs_timing_repeats=1, audit=False):
    angles = np.array([0.30, 1.05])
    eval_nr, eval_nt = evaluation_shape
    t, theta = np.meshgrid((np.arange(eval_nr) + 0.451) / eval_nr,
                           2 * np.pi * (np.arange(eval_nt) + 0.391) / eval_nt)
    t, theta = t.ravel(), theta.ravel()
    r, rt, _ = polar_geometry(t, theta, radial_boundary)
    weights = r * rt
    levels = [(8, 40), (12, 56)] if quick else [
        (max(12, int(0.40 * k)), max(64, int(2.6 * k))),
        (max(18, int(0.60 * k)), max(96, int(3.9 * k))),
    ]
    if reference_levels is not None:
        levels = reference_levels
    refs = []
    durations = []
    ref_dofs = []
    for nr, nt in levels:
        solution, elapsed = fitted_reference(k, angles, nr, nt, radial_boundary)
        refs.append(evaluate_reference(solution, nr, nt, t, theta, radial_boundary))
        durations.append(elapsed)
        ref_dofs.append(int((solution.shape[0] - DEGREE * nt)))
    output = []
    for i, angle in enumerate(angles):
        ref = tuple(field[:, i] for field in refs[-1])
        reference_gaps = [
            weighted_errors(tuple(field[:, i] for field in coarse),
                            tuple(field[:, i] for field in fine), weights, k)
            for coarse, fine in zip(refs, refs[1:])
        ]
        sample = t, theta, weights, ref
        runs = {}
        for method in methods:
            runs[method] = [
                trial_experiment(
                    k, angle, method, 2026940 + seed, sample, quick,
                    first_batch_trace=(
                        first_batch_traces.setdefault((float(angle), method, 2026940 + seed), {})
                        if first_batch_traces is not None else None
                    ),
                    radial_boundary=radial_boundary,
                    mfs_timing_repeats=mfs_timing_repeats,
                    audit=audit,
                )
                for seed in range(1 if method == "mfs" else repeats)
            ]
        record = {"angle": float(angle), "reference_gap": reference_gaps[-1], "runs": runs}
        if len(reference_gaps) > 1:
            record["reference_gaps"] = reference_gaps
        output.append(record)
    return {"k": k, "reference_levels": levels, "reference_dof": ref_dofs,
            "reference_seconds_two_rhs": durations, "angles": output}


if __name__ == "__main__":
    from cicp_entry import run_revised

    if run_revised("ellipse"):
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", nargs="+", type=int, default=[30, 45, 60])
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--output", type=Path, default=Path("results/exp5_impedance_ellipse.json"))
    options = parser.parse_args()
    options.output.parent.mkdir(exist_ok=True, parents=True)
    results = {"axes": AXES, "outer_radius": OUTER_RADIUS, "cases": []}
    for wave_number in options.k:
        print(f"k={wave_number}", flush=True)
        results["cases"].append(run_case(wave_number, options.seeds, options.quick, options.methods))
        options.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
