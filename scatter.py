"""Three-geometry scattering and the matched redundant-bank selection study."""

from dataclasses import dataclass
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len
from scipy.linalg import lstsq, svd, svdvals
from scipy.special import hankel1, h1vp, j0, j1, jv, y0, y1

from experiments.exp5_impedance_ellipse import coverage_indices
from experiments.exp_robin_scatter import ImpedanceSources, JointImpedanceDictionary, audit_scores, fft_columns, fft_weights
from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver

from .bench import FitClock, SEEDS, field_errors, peak_rss_mib, point_evidence, spectrum_metrics
from .scatter_fem import incident
from .scatter_geometry import RADIUS, domain, independent_domain_points, periodic_grid, radial_units, sample_bank, source_layer, validate_domain
from .scatter_linalg import RankOneScatteringSelector, ScatteringOrthogonalSelector


SCATTER_CASES = {"star": (45, 60, 80), "kite": (45, 60, 80, 100), "cluster": (45, 80)}
SCATTER_METHODS = ("outgoing", "fixed_corrected", "coverage", "coupled", "joint")
MECHANISM_METHODS = ("uniform", "maximum", "coverage", "sfrbe", "coupled")
INCIDENCES = (.30, 1.05)


def configurations():
    cases = []
    for geometry, wave in SCATTER_CASES.items():
        for k in wave:
            for angle in INCIDENCES:
                for method in SCATTER_METHODS:
                    seeds = SEEDS if method not in ("outgoing", "fixed_corrected") else (None,)
                    for seed in seeds:
                        item = dict(problem="plane", geometry=geometry, k=k, angle=angle, method=method, seed=seed,
                                    budgets=[120, 160, 180, 240, 320, 360], coarse_ratio=1.35, shortlist=96, novelty=1e-8)
                        if method == "joint":
                            item["balance"] = True
                            if k == 80 and angle == .30 and seed == 71:
                                item["artifacts"] = "results/cicp_validation/field"
                        cases.append(item)
    return cases


def mechanism_configurations():
    settings = [dict(problem="manufactured", geometry="star", k=60, angle=.30, method=m, seed=s,
                     budgets=[60, 120, 180], angular_clusters=4, novelty=1e-3, shortlist=256, batch=4)
                for s in SEEDS for m in MECHANISM_METHODS]
    scans = [(4, 48, 1e-4), (8, 48, 1e-4), (16, 48, 1e-4), (8, 24, 1e-4), (8, 96, 1e-4),
             (8, 48, 1e-3), (8, 48, 1e-5)]
    base = dict(problem="manufactured", geometry="star", k=60, angle=.30, method="coupled", budgets=[60, 120, 180],
                angular_clusters=4)
    settings.extend(dict(base, seed=seed, batch=q, shortlist=m, novelty=tau, audit=True)
                    for q, m, tau in scans for seed in SEEDS)
    settings.extend(dict(base, seed=s, batch=8, shortlist=48, novelty=1e-4, audit=True, bridge=ratio)
                    for s in SEEDS for ratio in (.25, .50, .80))
    return settings


def boundary_points(curves, n, shift):
    theta = periodic_grid(n, shift)
    return np.vstack([curve(theta) for curve in curves])


def manufacture(k, curve):
    rng = np.random.default_rng(1771)
    # Independent of both the candidate jitter and the preset depths.
    phases = np.sort(rng.uniform(0., 2 * np.pi, 8))
    depths = (.055, .078, .26, .20, .039, .104, .235, .061)
    centers = np.vstack([source_layer(curve, np.array([theta]), depth)[0] for theta, depth in zip(phases, depths)])
    coefficients = (rng.standard_normal(8) + 1j * rng.standard_normal(8)) / np.sqrt(16)
    return ImpedanceSources(k, int(np.ceil(k * RADIUS)) + 34), centers, coefficients


class SourceResponses:
    def __init__(self, k, points, n, method, *, fast_table=False, arc_lengths=None,
                 joint_cutoff=None, outer_scale=1., component_weights=None):
        self.k = k
        self.fit_points = points
        self.outer_scale = outer_scale
        counts = np.atleast_1d(n)
        self.fft_weights = fft_weights(int(counts[0]))
        self.trace_blocks = None
        if len(counts) > 1 or arc_lengths is not None or component_weights is not None:
            offset = np.r_[0, np.cumsum(counts)]
            lengths = np.full(len(counts), 2 * np.pi) if arc_lengths is None else arc_lengths
            multipliers = np.ones(len(counts)) if component_weights is None else component_weights
            self.trace_blocks = []
            for a, b, length, mult in zip(offset[:-1], offset[1:], lengths, multipliers):
                count = int(b - a)
                if arc_lengths is None:
                    weights = fft_weights(count)
                else:
                    frequencies = 2 * np.pi * np.fft.fftfreq(count, d=length / count)
                    weights = np.sqrt(length / count) * (1. + frequencies**2)**.75
                self.trace_blocks.append((slice(a, b), mult*weights))
        self.kind = method
        order = int(np.ceil(k * RADIUS)) + 24
        if method == "joint":
            cutoff = int(np.floor(.65*k*RADIUS)) if joint_cutoff is None else joint_cutoff
            self.model = JointImpedanceDictionary(k, cutoff, int(np.ceil(k*RADIUS))+30, fast_table=fast_table)
            self.fit_regular = self.model.regular.evaluate(*points.T)
            self.outer_rows = len(self.model.free_modes)
        elif method == "outgoing":
            self.orders = np.arange(-order, order + 1)
            a = k * RADIUS
            self.impedance = np.sqrt(2 * np.pi * RADIUS) * (h1vp(self.orders, a) - 1j * hankel1(self.orders, a))
            self.outer_rows = len(self.orders)
        else:
            self.model = ImpedanceSources(k, order, fast_table=fast_table)
            self.fit_regular = self.model.modes.evaluate(*points.T)
            self.outer_rows = 0

    def transform(self, traces):
        if self.trace_blocks is None:
            return fft_columns(traces, self.fft_weights)
        return np.vstack([fft_columns(traces[section], weights) for section, weights in self.trace_blocks])

    def point_residual(self, residual):
        if self.trace_blocks is None:
            return np.fft.ifft(residual.reshape(-1, len(self.fft_weights)) / self.fft_weights, norm="ortho").ravel()
        return np.concatenate([np.fft.ifft(residual[section] / weights, norm="ortho")
                               for section, weights in self.trace_blocks])

    def trace_adjoint(self, residual):
        """Map the weighted Fourier residual to its physical trace dual."""
        if self.trace_blocks is None:
            return np.fft.ifft(residual.reshape(-1, len(self.fft_weights)) * self.fft_weights, norm="ortho").ravel()
        return np.concatenate([np.fft.ifft(residual[section] * weights, norm="ortho")
                               for section, weights in self.trace_blocks])

    def rhs(self, data):
        inner = self.transform(data[:, None])[:, 0]
        return np.r_[inner, np.zeros(self.outer_rows)]

    def columns(self, atoms):
        pts, k = self.fit_points, self.k
        if self.kind == "joint":
            return self.model.fit(*pts.T, self.fit_regular, atoms, self.fft_weights,
                                  trace_transform=self.transform, outer_scale=self.outer_scale)
        if self.kind != "outgoing":
            return self.transform(self.model.traces(*pts.T, atoms, self.fit_regular))
        delta = pts[:, None, :] - atoms
        distance = k * np.linalg.norm(delta, axis=-1)
        trace = self.transform(j0(distance) + 1j * y0(distance))
        radius = k * np.linalg.norm(atoms, axis=1)
        angle = np.arctan2(atoms[:, 1], atoms[:, 0])
        orders = self.orders[:, None]
        outer = self.impedance[:, None] * jv(orders, radius) * np.exp(-1j * orders * angle)
        return np.vstack((trace, outer))

    def field(self, points, atoms, coefficients):
        if self.kind == "joint":
            regular = self.model.regular.evaluate(*points.T, gradient=True)
            result = self.model.fields(*points.T, atoms, coefficients, regular)
        elif self.kind == "outgoing":
            delta = points[:, None, :] - atoms
            dist = np.linalg.norm(delta, axis=-1)
            z = self.k * dist
            gradient = -self.k * (j1(z) + 1j * y1(z)) / dist
            result = [(j0(z) + 1j * y0(z)) @ coefficients]
            result.extend((gradient * delta[:, :, j]) @ coefficients for j in range(2))
        else:
            regular = self.model.modes.evaluate(*points.T, gradient=True)
            result = self.model.fields(*points.T, atoms, coefficients, regular)
        return result[0], np.column_stack(result[1:])


@dataclass
class Fitted:
    response: SourceResponses
    curves: tuple
    fit_points: np.ndarray
    snapshots: list
    truth: tuple | None


def source_counts(total, curves, relative_factors=None):
    lengths = np.asarray([np.linalg.norm(c.jet(periodic_grid(256))[1], axis=1).mean() for c in curves])
    if relative_factors is not None:
        factors = np.asarray(relative_factors, dtype=float)
        if factors.shape != lengths.shape or not np.all(factors > 0):
            raise ValueError("One positive allocation factor is required per boundary component")
        lengths *= factors
    fractions = lengths / lengths.sum()
    counts = np.floor(total * fractions).astype(int)
    counts[np.argsort(-(total * fractions - counts))[:total - counts.sum()]] += 1
    return counts


def compact_trace_grid(curves, desired_rows, arc_length=False, relative_factors=None):
    counts = np.array([next_fast_len(max(36, count)) for count in source_counts(desired_rows, curves, relative_factors)])
    grids = [periodic_grid(count) for count in counts]
    maps = []
    if arc_length:
        parameter = np.linspace(0., 2 * np.pi, 4097)
        for i, curve in enumerate(curves):
            speed = np.linalg.norm(curve.jet(parameter)[1], axis=1)
            s = np.r_[0., np.cumsum(.5 * (speed[1:] + speed[:-1]) * (parameter[1] - parameter[0]))]
            normalized = s / s[-1] * (2 * np.pi)
            grids[i] = np.interp(grids[i], normalized, parameter)
            maps.append((parameter, normalized, s[-1]))
    points = np.vstack([curve(grid) for curve, grid in zip(curves, grids)])
    return points, counts, maps


def fixed_ring(total, curves, depth, *, analytic_checks=False):
    return np.vstack([source_layer(c, periodic_grid(n, .17), depth, analytic_checks=analytic_checks)
                      for n, c in zip(source_counts(total, curves), curves)])


def ordinary_shortlist(residual_score, allowed, theta, obstacles, limit):
    active = np.flatnonzero(allowed)
    if len(active) <= limit:
        return active
    sectors = max(2, limit // (2 * (1 + int(obstacles.max()))))
    sector = (theta[active] * sectors / (2 * np.pi)).astype(int) + sectors * obstacles[active]
    ranked = np.lexsort((-residual_score[active], sector))
    first = np.unique(sector[ranked], return_index=True)[1]
    diverse = active[ranked[first]]
    rest = active[~np.isin(active, diverse)]
    return np.r_[diverse, rest[np.argsort(-residual_score[rest], kind="stable")[:limit - len(diverse)]]]


def screen_by_trace(response, residual, centers, shortlist, limit, sample_count, corrected):
    """Rank a broad shortlist with a sampled trace correlation before full-column assembly."""
    if len(shortlist) <= limit:
        return shortlist
    dual = response.trace_adjoint(residual)
    sampled = np.argpartition(np.abs(dual), -sample_count)[-sample_count:]
    points = response.fit_points[sampled]
    atoms = centers[shortlist]
    if corrected:
        trace = response.model.traces(*points.T, atoms, response.fit_regular[sampled])
    else:
        distance = response.k * np.hypot(points[:, None, 0] - atoms[:, 0], points[:, None, 1] - atoms[:, 1])
        trace = j0(distance) + 1j * y0(distance)
    score = np.abs(trace.conj().T @ dual[sampled]) / np.maximum(np.linalg.norm(trace, axis=0), 1e-14)
    # Keep some geometric marks to account for correlations the sampled rows can miss.
    reserved = min(len(shortlist), limit // 3)
    order = np.argsort(-score[reserved:], kind="stable") + reserved
    return np.r_[shortlist[:reserved], shortlist[order[:limit - reserved]]]


def conditioning(solver):
    r = solver.r[:solver.size, :solver.size]
    return spectrum_metrics(svdvals(r, check_finite=False), (len(solver.rhs), solver.size))


def fit(spec, stop=None):
    clock = FitClock()
    k = spec["k"]
    curves = domain(spec["geometry"])
    geom = validate_domain(curves)
    arc_maps = []
    with clock.measure("assemble"):
        n = {"manufactured": max(384, 8 * k), "certificate": max(512, 10 * k)}.get(spec["problem"], max(320, 7 * k))
        n = max(spec.get("min_rows", 0), int(np.ceil(n * spec.get("row_factor", 1.))))
        row_counts = np.full(len(curves), n)
        mode_cutoff = spec.get("cutoff_ratio")
        mode_cutoff = None if mode_cutoff is None else int(np.ceil(mode_cutoff*k*RADIUS))+spec.get("cutoff_padding",0)
        response_opts = dict(fast_table=spec.get("fast_table", False), joint_cutoff=mode_cutoff,
                             outer_scale=spec.get("outer_scale",1.))
        if spec.get("length_weights"):
            perimeters = np.array([2*np.pi*np.mean(np.linalg.norm(c.jet(periodic_grid(512))[1],axis=1)) for c in curves])
            response_opts["component_weights"] = np.sqrt(perimeters/np.mean(perimeters))
        compact = spec.get("trace_oversampling")
        if compact is not None:
            total_rows = int(np.ceil(compact * spec["budgets"][-1]))
            points, row_counts, arc_maps = compact_trace_grid(curves, total_rows, spec.get("arclength", False),
                                                             spec.get("trace_row_factors"))
            lengths = [length for _, _, length in arc_maps] if arc_maps else None
            response = SourceResponses(k, points, row_counts, spec["method"], arc_lengths=lengths, **response_opts)
        elif spec.get("reduce_rows") and len(curves) > 1:
            fractions = source_counts(n, curves) / n
            row_counts = np.maximum(80, np.rint(n * fractions / fractions.max())).astype(int)
            points = np.vstack([curve(periodic_grid(count)) for curve, count in zip(curves, row_counts)])
            response = SourceResponses(k, points, row_counts, spec["method"], **response_opts)
        else:
            points = boundary_points(curves, n, 0)
            counts = row_counts if spec.get("length_weights") else n
            response = SourceResponses(k, points, counts, spec["method"], **response_opts)
    truth = None
    if spec["problem"] in ("manufactured", "certificate"):
        if spec["problem"] == "certificate":
            truth = (ImpedanceSources(k, int(np.ceil(k * RADIUS)) + 24),
                     np.array([[.034, -.078], [-.064, .025], [.071, .063], [-.034, -.036]]),
                     np.array([.32 + .19j, -.41j, .5, .23 + .11j]))
        else:
            truth = manufacture(k, curves[0])
        model, centers, coefficients = truth
        with clock.measure("assemble"):
            target = model.traces(*points.T, centers, model.modes.evaluate(*points.T)) @ coefficients
    else:
        with clock.measure("assemble"):
            target = -incident(points, k, spec["angle"])[:, 0]
    with clock.measure("assemble"):
        rhs = response.rhs(target)
    budgets = spec["budgets"]
    snapshots = []
    if spec["method"] in ("outgoing", "fixed_corrected"):
        for budget in budgets:
            standalone = FitClock()
            standalone.elapsed.update(clock.elapsed)
            with standalone.measure("assemble"):
                atoms = fixed_ring(budget, curves, .15, analytic_checks=spec.get("analytic_source_checks", False))
                matrix = response.columns(atoms)
                norms = np.linalg.norm(matrix, axis=0)
                matrix /= norms
            with standalone.measure("solve"):
                coefficients = lstsq(matrix, rhs, cond=1e-12, lapack_driver="gelsd")[0] / norms
            rss = peak_rss_mib()
            stats = spectrum_metrics(svdvals(matrix, check_finite=False), matrix.shape)
            snapshots.append((atoms, coefficients, {"budget": budget, "dof": budget, "peak_rss_mib": rss,
                                                      **stats, **standalone.report(), **geom}))
        return Fitted(response, curves, points, snapshots, truth)

    with clock.measure("assemble"):
        rng = np.random.default_rng(spec["seed"])
        per_ring = spec.get("per_ring", 256 if spec["problem"] == "manufactured" else 144)
        centers, theta, obstacles, layers = sample_bank(
            curves, per_ring, spec["seed"], angular_clusters=spec.get("angular_clusters", 1),
            depths=spec.get("depths", (.035, .15, .32)), arc_fraction=spec.get("arc_fraction", 0.),
            gap_bias=spec.get("gap_bias", 0.), gap_depth=spec.get("gap_depth", 0.),
            analytic_checks=spec.get("analytic_source_checks", False))
        n_sources = len(theta)
        seed_limit = min(budgets[0], max(12, len(curves) * 8, int(np.ceil(spec.get("coarse_ratio", 0) * k))))
        # Identical starting columns for all matched rules, without using the data.
        column_seeds = []
        for i, count in enumerate(source_counts(seed_limit, curves)):
            ids = np.flatnonzero((obstacles == i) & (layers == spec.get("coarse_layer", 1)))
            count = min(count, len(ids))
            if not count:
                continue
            column_seeds.extend(ids[np.rint(np.arange(count) * per_ring / count).astype(int) % per_ring])
        atoms = response.model.bank(centers) if spec["method"] == "joint" else centers
        available = np.ones(len(atoms), dtype=bool)
        available[column_seeds] = False
        stored = {}
        dense_cache = spec.get("dense_trace_cache", False)
        if dense_cache:
            column_cache = np.empty((len(rhs), len(atoms)), dtype=np.complex128, order="F")
            assembled = np.zeros(len(atoms), dtype=bool)

    def matrix(ids):
        with clock.measure("assemble"):
            if dense_cache:
                ids = np.asarray(ids, dtype=int)
                needed = ids[~assembled[ids]]
                if needed.size:
                    column_cache[:, needed] = response.columns(atoms[needed])
                    assembled[needed] = True
                return column_cache[:, ids]
            needed = [j for j in ids if j not in stored]
            if needed:
                stored.update(zip(needed, response.columns(atoms[needed]).T.copy()))
            return np.column_stack([stored[j] for j in ids])

    method = spec["method"]
    adaptive = method in ("coupled", "joint")
    novelty = spec.get("novelty", 1e-7) if adaptive or spec.get("stable_coverage") else 5e-14
    solver = IncrementalQRSolver(rhs, budgets[-1], novelty)
    selector_type = (RankOneScatteringSelector if spec.get("rank_one_scoring") else
                     ScatteringOrthogonalSelector if spec.get("blas_scoring") else BatchOrthogonalSelector)
    selector = selector_type(solver)
    selected = list(column_seeds)
    initial = matrix(selected)
    with clock.measure("solve"):
        solver.refactor(initial)
    ring_rows = row_counts[obstacles]
    mark_angles = theta.copy()
    for i, (parameter, arclength, _) in enumerate(arc_maps):
        block = obstacles == i
        mark_angles[block] = np.interp(theta[block], parameter, arclength)
    marks = np.rint(mark_angles * ring_rows / (2 * np.pi)).astype(int) % ring_rows + np.r_[0, np.cumsum(row_counts)][obstacles]
    shortlist_groups = 3 * obstacles + layers if spec.get("depth_balanced") else obstacles
    energy_initial = np.vdot(solver.residual, solver.residual).real
    energy_defect = 0.
    audit_history = []
    full = None
    bridge_checks = 0
    bridge_ratios = []
    inner_rows = len(points)
    batch = spec.get("batch", 8 if spec["problem"] == "manufactured" else 12)
    width = spec.get("shortlist", 48 if spec["problem"] == "manufactured" else 72)
    screened_width = spec.get("screened_width")
    screened_rows = spec.get("screened_rows", 24)
    if screened_width is not None and (method != "coupled" or spec.get("audit") or spec.get("bridge")):
        raise ValueError("Trace screening supports the coupled-source comparison")
    if screened_width is not None and (screened_width < 1 or screened_rows < 1):
        raise ValueError("Trace screening requires positive row and shortlist counts")
    screened_batches = 0
    screened_expansions = 0
    used_points = points
    for budget in budgets:
        while solver.size < budget and np.any(available):
            outside_only = False
            with clock.measure("select"):
                count = min(batch, budget - solver.size)
                point_residual = response.point_residual(solver.residual[:inner_rows])
                residual_score = abs(point_residual[marks])
                all_ids = np.flatnonzero(available)
                if method == "uniform":
                    shortlist = rng.permutation(all_ids)[:max(batch * 2, count)]
                elif method in ("maximum", "coverage", "sfrbe"):
                    top = all_ids[np.argsort(-residual_score[all_ids], kind="stable")[:width]]
                    shortlist = top
                    if method == "coverage":
                        shortlist = coverage_indices(top, residual_score, centers, selected, len(top))
                else:
                    shortlist = ordinary_shortlist(residual_score, available[:n_sources], theta, shortlist_groups, width)
                    if method == "joint":
                        modal = abs(solver.residual[inner_rows:])
                        modes = np.flatnonzero(available[n_sources:] & (modal > spec.get("modal_floor",2e-14)))
                        mode_slots = spec.get("mode_slots",width//3)
                        modes = modes[np.argsort(-modal[modes], kind="stable")[:mode_slots]] + n_sources
                        cap = spec.get("mode_budget",0)
                        modes_used = sum(j>=n_sources for j in selected) if cap else 0
                        if not cap:
                            shortlist = np.r_[shortlist[:width - len(modes)], modes]
                        else:
                            all_ids = all_ids[all_ids<n_sources]
                        if (cap and modes_used<cap and len(modes) and solver.size>=spec.get("mode_start",0)
                                and np.linalg.norm(modal) > spec.get("outer_trigger",1e-8)):
                            # Give a resolvable exterior residual a bounded share
                            # of the joint space, keeping room for gap sources.
                            shortlist, count = modes, min(count, spec.get("mode_batch",2), cap-modes_used)
                            outside_only = True
                        elif spec.get("balance") and len(modes) and np.linalg.norm(modal) > (
                                np.sqrt(2 * np.pi * RADIUS) * max(1e-9, np.linalg.norm(point_residual) / (3 * np.sqrt(inner_rows)))):
                            shortlist, count = modes, 1
                            outside_only = True
            if spec.get("audit") or spec.get("bridge"):
                if full is None:
                    with clock.measure("assemble") if spec.get("bridge") else nullcontext():
                        full = response.columns(atoms)
                audit_history.append(audit_scores(solver, shortlist, full))
            broad = shortlist
            if screened_width is not None:
                with clock.measure("select"):
                    shortlist = screen_by_trace(response, solver.residual[:inner_rows], centers, broad,
                                                max(count, screened_width), min(inner_rows, screened_rows),
                                                spec.get("corrected_screen", False))
                    screened_batches += int(len(shortlist) < len(broad))
            before = np.vdot(solver.residual, solver.residual).real
            candidate_matrix = matrix(shortlist)
            accepted = []
            if spec.get("bridge"):
                fraction = spec["bridge"]
                id_map = {j: p for p, j in enumerate(all_ids)}
                local = np.array([id_map[j] for j in shortlist])
                with clock.measure("select"):
                    normalized = full[:, all_ids] / np.linalg.norm(full[:, all_ids], axis=0)
                    residual_before = solver.residual.copy()
                    choices, checks = selector.select_with_bridge(full[:, all_ids], local, 1, fraction)
                    bridge_checks += checks
                    if choices:
                        ix, gain, _ = choices[0]
                        correlations = abs(normalized.conj().T @ residual_before)
                        bridge_ratios.append(float(correlations[ix] / correlations.max()))
                        accepted = [(all_ids[ix], gain)]
            elif adaptive:
                with clock.measure("select"):
                    accepted = [(shortlist[j], gain) for j, gain, _ in selector.select(candidate_matrix, count)]
                if len(accepted) < count and len(shortlist) < len(broad):
                    remaining = broad[~np.isin(broad, shortlist)]
                    candidate_matrix = matrix(remaining)
                    with clock.measure("select"):
                        accepted.extend((remaining[j], gain) for j, gain, _ in
                                        selector.select(candidate_matrix, count - len(accepted)))
                    screened_expansions += 1
                if not accepted and outside_only:
                    with clock.measure("select"):
                        remaining = ordinary_shortlist(residual_score, available[:n_sources], theta, shortlist_groups, width)
                    if len(remaining):
                        shortlist = remaining
                        candidate_matrix = matrix(shortlist)
                        with clock.measure("select"):
                            accepted = [(shortlist[j], gain) for j, gain, _ in selector.select(candidate_matrix, 1)]
                if not accepted and not spec.get("audit") and len(shortlist) < len(all_ids):
                    candidate_matrix = matrix(all_ids)
                    with clock.measure("select"):
                        accepted = [(all_ids[j], gain) for j, gain, _ in selector.select(candidate_matrix, count)]
            else:
                with clock.measure("select"):
                    prioritized = np.arange(len(shortlist))
                    if method == "sfrbe":
                        spaces = [np.flatnonzero(layers[shortlist] == j)[:count] for j in range(3)]
                        spaces.append(prioritized[:count])
                        q = solver.q[:, :solver.size]

                        def block_capture(indices):
                            cols = candidate_matrix[:, indices]
                            orth = cols - q @ (q.conj().T @ cols)
                            orth -= q @ (q.conj().T @ orth)
                            u, sig, _ = svd(orth, full_matrices=False, check_finite=False)
                            capture = u[:, sig > sig[0] * 1e-10].conj().T @ solver.residual
                            return np.vdot(capture, capture).real

                        best = max((space for space in spaces if len(space)), key=block_capture)
                        prioritized = np.r_[best, prioritized[~np.isin(prioritized, best)]]
                    for j in prioritized:
                        one = selector.select(candidate_matrix[:, j:j + 1], 1)
                        accepted.extend((shortlist[j], gain) for _, gain, _ in one)
                        if len(accepted) == count:
                            break
            if not accepted:
                break
            all_selected = [j for j, _ in accepted]
            available[all_selected] = False
            selected.extend(all_selected)
            after = np.vdot(solver.residual, solver.residual).real
            energy_defect = max(energy_defect, abs(before - after - sum(g for _, g in accepted)) / energy_initial)
        refit_ratio = spec.get("refit_oversampling") if budget == budgets[-1] else None
        refit_rows = 0
        if refit_ratio is not None:
            with clock.measure("assemble"):
                refit_points, counts, refit_maps = compact_trace_grid(curves, int(np.ceil(refit_ratio * budget)),
                                                                     spec.get("arclength", False),
                                                                     spec.get("refit_row_factors"))
                lengths = [length for _, _, length in refit_maps] if refit_maps else None
                refit_response = SourceResponses(k, refit_points, counts, method, fast_table=spec.get("fast_table", False),
                                                 arc_lengths=lengths)
                refit_rhs = refit_response.rhs(-incident(refit_points, k, spec["angle"])[:, 0])
                accepted_columns = refit_response.columns(atoms[selected])
                refit_rows = len(refit_points)
                used_points = np.vstack((points, refit_points))
            with clock.measure("solve"):
                refit = IncrementalQRSolver(refit_rhs, budget, novelty)
                refit.refactor(accepted_columns)
                coefficients = refit.coefficients()
        elif spec.get("stable_coverage"):
            accepted_columns = matrix(selected)
            with clock.measure("solve"):
                scales = np.linalg.norm(accepted_columns,axis=0)
                coefficients = lstsq(accepted_columns/scales, rhs, cond=1e-11, lapack_driver="gelsd")[0]/scales
        else:
            with clock.measure("solve"):
                coefficients = solver.coefficients()
        rss = peak_rss_mib()
        assembled_count = int(np.count_nonzero(assembled)) if dense_cache else len(stored)
        stats = {"budget": budget, "dof": solver.size, "peak_rss_mib": rss, "columns_assembled": assembled_count,
                 "trace_rows": len(points), "refit_trace_rows": refit_rows,
                 "screened_batches": screened_batches, "screened_expansions": screened_expansions,
                 "independent_modes": sum(int(j >= n_sources) for j in selected),
                 "energy_identity_defect": float(energy_defect), "full_bank_checks": bridge_checks,
                 "min_enforced_ratio": min(bridge_ratios) if bridge_ratios else None,
                 "audit_history": audit_history.copy(), **conditioning(refit if refit_rows else solver), **clock.report(), **geom}
        snapshots.append((atoms[selected], coefficients, stats))
        if method == "joint":
            stats["modal_cutoff"] = response.model.cutoff
            stats["modal_order"] = response.model.order
        if stop is not None:
            decision = stop(response, truth, atoms[selected], coefficients)
            stats.update(decision)
            if decision["certified_stop"]:
                break
    return Fitted(response, curves, used_points, snapshots, truth)


def reference_data(spec, points):
    stored = Path(spec.get("reference_dir", "results/cicp_validation/reference"))
    prefix = f"{spec['geometry']}-{spec['k']}"
    with np.load(stored / f"{prefix}-q7-fine.npz") as fine, np.load(stored / f"{prefix}-q7-coarse.npz") as coarse:
        assert np.array_equal(points, fine["points"]) and np.array_equal(points, coarse["points"])
        slot = np.flatnonzero(np.isclose(fine["angles"], spec["angle"]))[0]
        result = fine["value"][:, slot], fine["gradient"][:, slot]
        return result, (coarse["value"][:, slot], coarse["gradient"][:, slot])


def evaluate(spec, fitted):
    k = spec["k"]
    model = fitted.response
    points, weights = independent_domain_points(fitted.curves)
    n = max(512, 10 * k)
    test = boundary_points(fitted.curves, n, .427)
    outer_direction = radial_units(periodic_grid(n, .731))
    outer = RADIUS * outer_direction
    if fitted.truth:
        exact, centers, coefficients = fitted.truth
        value, dx, dy = exact.fields(*points.T, centers, coefficients, exact.modes.evaluate(*points.T, gradient=True))
        data = exact.traces(*test.T, centers, exact.modes.evaluate(*test.T)) @ coefficients
        fine = value, np.column_stack((dx, dy))
        ref_diff = 0.
    else:
        fine, coarse = reference_data(spec, points)
        ref_diff = field_errors(*coarse, *fine, weights, k=k)["rel_hk1"]
        data = -incident(test, k, spec["angle"])[:, 0]
    diagnostics = point_evidence(fitted.fit_points, fitted.fit_points, points)
    assert not np.intersect1d(test.view('V16'), fitted.fit_points.view('V16')).size
    rows = []
    for atoms, coefficients, stats in fitted.snapshots:
        val, grad = model.field(points, atoms, coefficients)
        independent_trace = model.field(test, atoms, coefficients)[0]
        u_outer, grad_outer = model.field(outer, atoms, coefficients)
        impedance = np.sum(outer_direction * grad_outer, axis=1) / k - 1j * u_outer
        rows.append({**stats, **diagnostics, **field_errors(val, grad, *fine, weights, k=k), "ref_diff": ref_diff,
                     "inner_rms": float(np.sqrt(np.mean(abs(independent_trace - data)**2))),
                     "outer_rms_over_k": float(np.sqrt(np.mean(abs(impedance)**2)))})
    if spec.get("artifacts"):
        location = Path(spec["artifacts"])
        location.mkdir(parents=True, exist_ok=True)
        atoms, coefficients, _ = fitted.snapshots[-1]
        tag = f"{spec['geometry']}-{k}-{spec['angle']}-{spec['method']}-{spec['seed']}"
        np.savez_compressed(location / f"{tag}.npz", points=points, field=val, atoms=atoms,
                            coefficients=coefficients, incident=incident(points, k, spec["angle"])[:, 0])
    return rows
