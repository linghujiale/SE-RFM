"""End-to-end 3D RFM comparisons with probed orthogonal selection and a full-row solve."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import svdvals
from scipy.spatial import cKDTree

from se_rfm.poisson3d import sine_window
from se_rfm.solvers import BatchOrthogonalSelector, BlockQRFactor, IncrementalQRSolver, IncrementalSketchSolver

from .bench import FitClock, SEEDS, field_errors, peak_rss_mib, point_evidence, spectrum_metrics
from .poisson3d_problem import LEVELS, design, exact, patch_windows, patches, points, rhs


METHODS = ("uniform", "pou", "coverage", "adaptive")


def configurations():
    return [dict(method=method, seed=seed, n=n, m=m, level=level,
                 **({"trace_directory": "results/cicp_validation/poisson3d_trajectories"} if method == "adaptive" else {}))
            for level, (n, m) in enumerate(LEVELS, start=1) for seed in SEEDS for method in METHODS]


def log_widths(rng, size, lower=.028, upper=.25):
    return np.exp(rng.uniform(np.log(lower), np.log(upper), size))


def background(centers, widths, local):
    return np.vstack((np.zeros((1, 3)), centers)), np.r_[np.inf, widths], np.r_[0, local]


def ordinary_bank(spec, rng):
    n = spec["m"] - 1
    if spec["method"] == "uniform":
        return background(rng.uniform(0., 1., (n, 3)), log_widths(rng, n), np.zeros(n, dtype=int)), None
    subdivisions = 2 if spec["m"] <= 512 else 3
    patch_centers, support = patches(subdivisions)
    local = np.arange(n) % len(patch_centers)
    rng.shuffle(local)
    centers = patch_centers[local] + rng.uniform(-.76, .76, (n, 3)) * support
    return background(np.clip(centers, .01, .99), log_widths(rng, n, .028, .72 * support), local), (patch_centers, support)


def local_curvature(center, step):
    axis = np.eye(3) * step
    center_value = rhs(center[None, :])[0]
    plus, minus = rhs(center + axis), rhs(center - axis)
    gradient = (plus - minus) / (2 * step)
    hessian = np.diag((plus + minus - 2 * center_value) / step**2)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        offsets = np.array([axis[i] + axis[j], axis[i] - axis[j], -axis[i] + axis[j], -axis[i] - axis[j]])
        hessian[i, j] = hessian[j, i] = rhs(center + offsets) @ np.array([1., -1., -1., 1.]) / (4 * step**2)
    return center_value, gradient, hessian


def forcing_guides(sample, forcing):
    """Locate separated extrema using only measured forcing and estimate their local scales."""
    active = np.abs(forcing).copy()
    lower = .025 * active.max()
    guides = []
    widths = []
    for _ in range(10):
        index = int(active.argmax())
        if active[index] <= lower:
            break
        center = np.clip(sample[index], .026, .974)
        sign = np.sign(forcing[index])
        for _ in range(5):
            value, gradient, curvature = local_curvature(center, .004)
            if np.max(np.linalg.eigvalsh(sign * curvature)) >= 0:
                break
            change = -np.linalg.solve(curvature, gradient)
            change *= min(1., .035 / max(np.linalg.norm(change), 1e-12))
            trial = np.clip(center + change, .026, .974)
            if sign * rhs(trial[None, :])[0] <= sign * value:
                break
            center = trial
        value, _, curvature = local_curvature(center, .004)
        estimate = -5. * value / np.trace(curvature) if sign * np.trace(curvature) < 0 else .08**2
        width = np.clip(np.sqrt(max(estimate, .025**2)), .025, .17)
        guides.append(center)
        widths.append(width)
        active[np.linalg.norm(sample - center, axis=1) < max(.12, 1.45 * width)] = 0.
    return np.asarray(guides).reshape(-1, 3), np.asarray(widths)


def probe_sample(n, seed, guides, widths, local_fraction=.5, priority=None):
    if not len(guides):
        return points(n, seed), np.full(n, 1. / np.sqrt(n))
    lower = np.maximum(0., guides - 2.1 * widths[:, None])
    upper = np.minimum(1., guides + 2.1 * widths[:, None])
    box = upper - lower
    local_count = int(n * local_fraction)
    uniforms = n - local_count
    if priority is None:
        assigned = np.arange(local_count) % len(guides)
        counts = np.bincount(assigned, minlength=len(guides))
    else:
        allocation = local_count * priority / priority.sum()
        counts = np.floor(allocation).astype(int)
        priority_order = np.argsort(-(allocation - counts), kind="stable")
        counts[priority_order[:local_count - counts.sum()]] += 1
        assigned = np.repeat(np.arange(len(guides)), counts)
    if local_count == 0:
        return points(n, seed), np.full(n, 1. / np.sqrt(n))
    local = lower[assigned] + box[assigned] * points(len(assigned), seed + 871)
    probe = np.vstack((points(uniforms, seed), local))
    inside = ((probe[:, None, :] >= lower) & (probe[:, None, :] <= upper)).all(axis=2)
    density = uniforms / n + inside @ (counts / (n * np.prod(box, axis=1)))
    return probe, 1. / np.sqrt(n * density)


def adaptive_bank(spec, sample, forcing, guides, guide_widths, rng):
    count = 5 * spec["m"]
    guided_count = count // 2 if len(guides) else 0
    uniform_count = count // 4
    local_count = count - uniform_count - guided_count
    probability = abs(forcing)
    probability /= probability.sum()
    local = sample[rng.choice(len(sample), local_count, replace=True, p=probability)]
    local += rng.normal(0., .009, size=local.shape)
    initial = rng.uniform(0., 1., (uniform_count, 3))
    if guided_count:
        index = np.arange(guided_count) % len(guides)
        radius = rng.choice([.035, .09, .2, .42], guided_count)
        anchors = guides[index].copy()
        central = guides
        central_widths = guide_widths
        if spec.get("correct_windowed_centers"):
            window, gradient = sine_window(guides)
            displacement = guide_widths[:, None]**2 * np.column_stack(gradient) / window[:, None]
            extent = np.linalg.norm(displacement, axis=1)
            displacement *= np.minimum(1., .25 * guide_widths / np.maximum(extent, 1e-14))[:, None]
            # The sine window shifts a forcing extremum relative to its Gaussian center.
            corrected = np.clip(guides - displacement, .008, .992)
            anchors[::2] = corrected[index[::2]]
            central = np.vstack((guides, corrected))
            central_widths = np.r_[guide_widths, guide_widths]
        guided = anchors + rng.normal(size=(guided_count, 3)) * (radius * guide_widths[index])[:, None]
        guided_width = guide_widths[index] * np.exp(rng.normal(size=guided_count) * radius)
        centers = np.vstack((central, initial, np.clip(local, .008, .992), np.clip(guided, .008, .992)))
        widths = np.r_[central_widths, log_widths(rng, uniform_count + local_count), np.clip(guided_width, .024, .25)]
    else:
        centers = np.vstack((initial, np.clip(local, .008, .992)))
        widths = log_widths(rng, count)
    return background(centers, widths, np.zeros(len(centers), dtype=int))


def subset(atoms, indices):
    return tuple(x[indices] for x in atoms)


def shortlist(ids, score, tile, limit):
    order = np.argsort(-score[ids], kind="stable")
    ranked = ids[order]
    first = np.unique(tile[ranked], return_index=True)[1]
    leaders = ranked[np.sort(first)[:limit // 2]]
    remainder = ranked[~np.isin(ranked, leaders)]
    return np.r_[leaders, remainder[:limit - len(leaders)]]


@dataclass
class Fitted:
    atoms: tuple
    points: np.ndarray
    probe: np.ndarray
    patch: tuple | None
    snapshots: list


def fit(spec):
    n, capacity, method, seed = spec["n"], spec["m"], spec["method"], spec["seed"]
    clock = FitClock()
    evolved = method in ("adaptive", "coverage")
    local_fit = spec.get("local_fit_fraction", 0.)
    if not 0. <= local_fit < 1. or (local_fit and (not evolved or spec.get("trace_directory"))):
        raise ValueError("Local fit rows require an adaptive run outside the uniform-row solver replay")
    checkpoints = [m for m in (64, 128, 256, 300, 384, 512, 768, 1024, 1536, 2048) if m < capacity] + [capacity]
    with clock.measure("assemble"):
        sample = points(n, seed)
        scale = np.sqrt(n)
        fit_weights = None
        forcing = rhs(sample) / scale
        rng = np.random.default_rng(seed + 169)
        patch = None
        guide_sample = None
        if evolved:
            n_probe = max(1800, int(np.ceil(1.35 * capacity)))
            guides, guide_widths = forcing_guides(sample, forcing)
            if local_fit:
                guide_sample = sample
                priority = None
                if spec.get("local_fit_priority") and len(guides):
                    priority = np.abs(rhs(guides)) * guide_widths**1.5
                sample, fit_weights = probe_sample(n, seed + 38281, guides, guide_widths, local_fit, priority)
                forcing = rhs(sample) * fit_weights
            probe, probe_weights = probe_sample(n_probe, seed + 19813, guides, guide_widths)
            probe_forcing = rhs(probe) * probe_weights
            bank = adaptive_bank(spec, sample, forcing, guides, guide_widths, rng)
            centers, widths, _ = bank
            marks = cKDTree(probe).query(centers)[1]
            cubes = np.minimum(3, (centers * 4).astype(int))
            tile = (cubes[:, 0] * 16 + cubes[:, 1] * 4 + cubes[:, 2]) * 3 + np.digitize(widths, [.055, .115])
        else:
            bank, patch = ordinary_bank(spec, rng)
            probe = sample
        windows = patch_windows(sample, *patch) if patch else None
        matrix = np.empty((n, capacity), dtype=float, order="F")
        norms = np.empty(capacity)

    selected = [0]
    if evolved:
        probe_matrix = np.empty((len(probe), capacity), dtype=float, order="F")
        available = np.ones(len(bank[0]), dtype=bool)
        available[0] = False
        with clock.measure("assemble"):
            probe_matrix[:, :1] = design(probe, subset(bank, selected)) * probe_weights[:, None]
        with clock.measure("select"):
            probe_solver = IncrementalQRSolver(probe_forcing, capacity, spec.get("novelty", 1e-6))
            chooser = BatchOrthogonalSelector(probe_solver)
            probe_solver.refactor(probe_matrix[:, :1])
        distance = np.full(len(bank[0]), 0.15)
    snapshots = []
    prefitted = 0
    coefficient = None
    factor = None
    sketch = None
    for budget in checkpoints:
        if evolved:
            while len(selected) < budget and np.any(available):
                with clock.measure("select"):
                    mark_residual = (probe_forcing - probe_matrix[:, :prefitted] @ (coefficient / norms[:prefitted])
                                     if prefitted and len(selected) == prefitted else probe_solver.residual)
                    score = abs(mark_residual[marks] / probe_weights[marks])
                    ids = np.flatnonzero(available)
                    count = min(24, budget - len(selected))
                    if method == "coverage":
                        rank = score * (0.025 + distance)
                        candidates = ids[np.argsort(-rank[ids], kind="stable")[:max(64, 2 * count)]]
                    else:
                        candidates = shortlist(ids, score, tile, spec.get("shortlist", 96))
                with clock.measure("assemble"):
                    values = design(probe, subset(bank, candidates)) * probe_weights[:, None]
                with clock.measure("select"):
                    if method == "coverage":
                        picked = []
                        for j in range(len(candidates)):
                            choice = chooser.select(values[:, j:j + 1], 1)
                            if choice:
                                picked.append(j)
                            if len(picked) == count:
                                break
                    else:
                        picked = [j for j, _, _ in chooser.select(values, count)]
                    if not picked:
                        available[candidates] = False
                        continue
                    new = candidates[picked]
                    start = len(selected)
                    selected.extend(new)
                    available[new] = False
                    probe_matrix[:, start:len(selected)] = values[:, picked]
                    if method == "coverage":
                        for center in centers[new]:
                            distance = np.minimum(distance, np.linalg.norm(centers - center, axis=1))
            if len(selected) <= prefitted:
                break
        else:
            selected = list(range(budget))

        end = len(selected)
        if evolved and end == capacity and spec.get("release_probe_before_final"):
            del chooser, probe_solver, probe_matrix
        with clock.measure("assemble"):
            for start in range(prefitted, end, 24):
                stop = min(end, start + 24)
                raw_columns = design(sample, subset(bank, selected[start:stop]), windows)
                columns = raw_columns / scale if fit_weights is None else raw_columns * fit_weights[:, None]
                del raw_columns
                norms[start:stop] = np.linalg.norm(columns, axis=0)
                if np.any(norms[start:stop] == 0.):
                    raise ValueError("The sampled dictionary contains a zero column")
                matrix[:, start:stop] = columns / norms[start:stop]
        with clock.measure("solve"):
            if n >= 10000 and end >= 300:
                if sketch is None:
                    sketch = IncrementalSketchSolver(n, capacity, np.random.default_rng(seed + 8201), 3., "count")
                    factor = None
                for start in range(sketch.factor.size, end, 64):
                    sketch.append(matrix[:, start:min(end, start + 64)])
                coefficient, solver_data = sketch.solve(matrix[:, :end], forcing, max_iterations=200,
                                                        tolerance=2e-10, initial_coefficients=coefficient)
                triangular = sketch.factor.triangular
                estimate = "countsketch factor"
            else:
                if factor is None:
                    factor = BlockQRFactor(n, min(capacity, 299) if n >= 10000 else capacity)
                factor.append(matrix[:, prefitted:end])
                coefficient = factor.solve(forcing)
                solver_data = {}
                triangular = factor.triangular
                estimate = "full QR factor"
        rss = peak_rss_mib()
        spectrum = spectrum_metrics(svdvals(triangular, check_finite=False), (n, end))
        snapshots.append((coefficient / norms[:end], dict(
            budget=budget, dof=end, **clock.report(), peak_rss_mib=rss, **spectrum, cond2_method=estimate,
            cond_lsqr=solver_data.get("lsqr_acond"), iters=solver_data.get("iterations"),
            lsqr_stop=solver_data.get("stop"), sketch_rows=solver_data.get("sketch_rows"),
            forcing_guides=len(guides) if evolved else 0,
            relative_fit_residual=float(np.linalg.norm(matrix[:, :end] @ coefficient - forcing) / np.linalg.norm(forcing)))))
        prefitted = end

    chosen = subset(bank, selected)
    trace_directory = spec.get("trace_directory")
    if trace_directory:
        directory = Path(trace_directory)
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / f"level-{spec['level']}-seed-{seed}.npz"
        temporary = output.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, centers=chosen[0], widths=chosen[1], seed=seed, rows=n,
                            checkpoints=np.array([item[1]["dof"] for item in snapshots]))
        temporary.replace(output)
    all_probes = np.vstack((probe, guide_sample)) if guide_sample is not None else probe
    return Fitted(chosen, sample, all_probes, patch, snapshots)


def evaluate(spec, fitted):
    evaluation = points(8192, 763451)
    truth, truth_gradient = exact(evaluation)
    weights = np.full(len(evaluation), 1. / len(evaluation))
    evidence = point_evidence(fitted.points, fitted.probe, evaluation)
    windows = patch_windows(evaluation, *fitted.patch) if fitted.patch else None
    records = []
    for coefficients, stats in fitted.snapshots:
        value = np.zeros(len(evaluation))
        gradient = np.zeros((len(evaluation), 3))
        for start in range(0, len(coefficients), 48):
            stop = min(len(coefficients), start + 48)
            values, grads = design(evaluation, subset(fitted.atoms, slice(start, stop)), windows, gradient=True)
            value += values @ coefficients[start:stop]
            for axis, d in enumerate(grads):
                gradient[:, axis] += d @ coefficients[start:stop]
        records.append(dict(stats, **evidence, **field_errors(value, gradient, truth, truth_gradient, weights)))
    return records
