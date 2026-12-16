"""Matched local-diffusion baselines, weighted quadtree growth and frozen updates."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import qr, svdvals

from exp_rev2_helmholtz import square_grid, window
from se_rfm.rfm2d import MultiFamilyBlock2D, sample_sfrbe_block
from se_rfm.solvers import BatchOrthogonalSelector, IncrementalQRSolver, normalize_columns
from .bench import FitClock, SEEDS, field_errors, peak_rss_mib, point_evidence, spectrum_metrics
from .layers import normalized_fit
from .local_problem import apply_operator, evaluation_grid, exact, gaussian, material, rhs, windowed


METHODS = ("uniform", "pou", "static", "sfrbe", "coverage", "adaptive")
BUDGETS = (120, 184, 320)


def configurations():
    return [dict(method=method, seed=seed, artifacts="results/cicp_validation/local_trajectories")
            for method in METHODS for seed in SEEDS]


def gaussian_operator(points, metric, atoms, patches=None, weights=None):
    matrix = np.empty((len(points), len(atoms)), order="F")
    for start in range(0, len(points), 192):
        tile = slice(start, start + 192)
        derivatives = gaussian(points[tile], atoms, patches)[1:]
        values = apply_operator(tuple(part[tile] for part in metric), *derivatives)
        if weights is not None:
            values *= weights[tile, None]
        matrix[tile] = values
    return matrix


def forcing_guides(points, load):
    importance = np.abs(load).copy()
    directions = np.eye(2)
    guides, widths = [], []
    for _ in range(4):
        p = points[np.argmax(importance)]
        delta = .0035
        center = rhs(p[None])[0]
        side_pos = rhs(p[None]+delta*directions)
        side_neg = rhs(p[None]-delta*directions)
        curvature = (side_pos+side_neg-2*center)/delta**2
        slope = (side_pos-side_neg)/(2*delta)
        step = -slope/np.where(np.abs(curvature)>1e-12, curvature, np.inf)
        p = np.clip(p+np.clip(step, -.018, .018), .035, .965)
        width = np.clip(2*np.sqrt(np.abs(center)/max(abs(np.sum(curvature)), 1e-12)), .015, .145)
        w, wx, wy = (a.item() for a in window(*p))
        shift = np.clip(width**2*np.array([wx, wy])/w, -.25*width, .25*width)
        guides.extend((p, p-shift))
        widths.extend((width, width))
        importance[np.linalg.norm(points-p, axis=1) < max(.14, 1.7*width)] = 0.
    return np.asarray(guides), np.asarray(widths)


def candidate_batch(rng, points, load, method, residual, count, guides, guide_widths):
    centers = rng.uniform(.008, .992, (count, 2))
    widths = np.exp(rng.uniform(np.log(.013), np.log(.34), count))
    patch_ids = None
    if method == "pou":
        patch_ids = rng.integers(0, 3, (count, 2))
        centers = np.clip((patch_ids+.5)/3+rng.uniform(-.19, .19, (count, 2)), .008, .992)
    if method in ("static", "coverage", "adaptive"):
        mass = np.abs(load if method == "static" else residual)
        mass += .035*np.mean(mass) + np.finfo(float).tiny
        c = count//3 if method != "static" else count*3//4
        centers[:c] = points[rng.choice(len(points), c, p=mass/mass.sum())]
    if method in ("coverage", "adaptive"):
        group = count//2
        chosen = rng.integers(0, len(guides), group)
        scale = rng.choice([.03, .08, .16, .35], group)
        spread = guide_widths[chosen]*scale
        centers[-group:] = np.clip(guides[chosen]+spread[:, None]*rng.normal(size=(group, 2)), .008, .992)
        widths[-group:] = np.clip(guide_widths[chosen]*np.exp(scale*rng.normal(size=group)), .013, .34)
        return np.vstack((np.column_stack((guides, guide_widths)), np.column_stack((centers, widths)))), None
    return np.column_stack((centers, widths)), patch_ids


def refine(points, sizes, added):
    offsets = np.array([[-.25,-.25],[-.25,.25],[.25,-.25],[.25,.25]])
    while len(added):
        distance = np.linalg.norm(points[:, None, :]-added[None, :, :2], axis=2)
        widths = added[:, 2]
        split = np.any((sizes[:, None] > .78*widths) & (distance < 2.6*widths+sizes[:, None]), axis=1)
        if not np.any(split):
            break
        children = points[split, None, :]+offsets[None, :, :]*sizes[split, None, None]
        points = np.vstack((points[~split], children.reshape(-1, 2)))
        sizes = np.r_[sizes[~split], np.repeat(.5*sizes[split], 4)]
    return points, sizes


def coverage(atoms, known, probe, residual, count):
    nearby = np.argmin(np.sum((atoms[:, None, :2]-probe[None, :, :])**2, axis=2), axis=1)
    strength = np.abs(residual[nearby])/max(np.max(np.abs(residual)), 1e-14)
    distance = np.min(np.linalg.norm(atoms[:, None, :2]-known[None, :, :2], axis=2), axis=1)
    equal = np.all(abs(atoms[:, None, :2]-known[None, :, :2]) < 1e-12, axis=2)
    equal &= abs(atoms[:, 2:]-known[None, :, 2]) < 1e-12
    available = ~np.any(equal, axis=1)
    output = []
    for _ in range(count):
        score = (strength+.035)*(.06+distance)
        score[~available] = -np.inf
        selected = np.argmax(score)
        output.append(selected)
        available[selected] = False
        distance = np.minimum(distance, np.linalg.norm(atoms[:, :2]-atoms[selected, :2], axis=1))
    return np.asarray(output)


def ridge_design(points, block):
    return windowed(points, *block.derivatives(*points.T))


def phase_record(points, trial, patches, coefficient, r, residual, budget, clock, updates=0):
    return (points, trial, patches, coefficient.copy(), r.copy(), residual, budget, clock.report(),
            peak_rss_mib(), updates)


def fit_sfrbe(sp, rng, clock, points, sizes, probe, nmax):
    with clock.measure("assemble"):
        metric = material(points)
        probe_metric = material(probe)
        forcing = rhs(probe)
        weight = sizes[:, None]
        target = rhs(points)*sizes

    def design(coords, fields, block):
        return apply_operator(fields, *ridge_design(coords, block)[1:])

    with clock.measure("select"):
        q = 8
        anchors = rng.uniform(.03, .97, (q, 2))
        dirs = rng.uniform(-1., 1., (q, 2))
        trials = [MultiFamilyBlock2D("tanh", anchors, size*dirs) for size in (4., 8., 14., 22.)]
    best_error = np.inf
    for size, trial in zip((4., 8., 14., 22.), trials):
        with clock.measure("assemble"):
            a = weight*design(points, metric, trial)
        with clock.measure("select"):
            coef, _ = normalized_fit(a, target)
            error = np.linalg.norm(a @ coef-target)
            if error < best_error:
                best_block, best_scale, best_error = trial, size, error
                matrix, coefficient = a, coef
    with clock.measure("select"):
        residual = design(probe, probe_metric, best_block) @ coefficient-forcing
        active_centers = best_block.centers.copy()
        low = np.argsort(np.abs(coefficient)*np.linalg.norm(matrix, axis=0))[:q//4]
        peaks = np.argsort(abs(residual))[-len(probe)//4:]
        active_centers[low] = probe[rng.choice(peaks, len(low))]
        relocated = MultiFamilyBlock2D("tanh", active_centers, best_block.weights)
    with clock.measure("assemble"):
        moved = weight*design(points, metric, relocated)
    with clock.measure("select"):
        trial_coef, _ = normalized_fit(moved, target)
        if np.linalg.norm(moved @ trial_coef-target) < .98*best_error:
            best_block, matrix, coefficient = relocated, moved, trial_coef
        active = [best_block]
    with clock.measure("assemble"):
        marker_matrix = design(probe, probe_metric, best_block)
    with clock.measure("solve"):
        solver = IncrementalQRSolver(target, nmax, novelty=1e-10)
        solver.refactor(matrix)
        coefficient = solver.coefficients()
    history = []
    for budget in sp.get("budgets", BUDGETS):
        while solver.size < budget:
            with clock.measure("select"):
                r = marker_matrix @ coefficient-forcing
                ids = np.argsort(np.abs(r))[-len(probe)//4:]
                pool = np.vstack((probe[ids], probe[rng.choice(len(probe), len(ids))]))
                count = min(q, budget-solver.size)
                blocks = [sample_sfrbe_block(family, count, size*best_scale, pool, rng)
                          for family in ("tanh", "gauss", "sin", "cos") for size in (.8, 1.6)]
            with clock.measure("assemble"):
                matrices = [weight*design(points, metric, block) for block in blocks]
            with clock.measure("select"):
                scores = []
                basis = solver.q[:, :solver.size]
                for a in matrices:
                    normed, _ = normalize_columns(a)
                    z = normed-basis @ (basis.T @ normed)
                    z -= basis @ (basis.T @ z)
                    u, rr = qr(z, mode="economic", check_finite=False)
                    valid = np.abs(np.diag(rr)) > 1e-11
                    scores.append(np.linalg.norm(u[:, valid].T @ solver.residual))
                selected = np.argmax(scores)
                active.append(blocks[selected])
            with clock.measure("assemble"):
                marker_matrix = np.column_stack((marker_matrix, design(probe, probe_metric, blocks[selected])))
                matrix = np.column_stack((matrix, matrices[selected]))
            with clock.measure("solve"):
                solver.refactor(matrix)
                coefficient = solver.coefficients()
        history.append(phase_record(points, list(active), None, coefficient, solver.r[:solver.size, :solver.size],
                                    float(np.linalg.norm(solver.residual)), budget, clock))
    return history, []


def replay(matrix, target, stops, trial, points):
    models = []
    normalized, _ = normalize_columns(matrix)
    digest = hashlib.sha256(np.ascontiguousarray(trial).tobytes()+np.ascontiguousarray(points).tobytes()).hexdigest()
    for mode in ("frozen", "joint"):
        clock = FitClock()
        coefficient = np.empty(0)
        with clock.measure("solve"):
            for stop in stops:
                prior = len(coefficient)
                if mode == "frozen":
                    update, _ = normalized_fit(matrix[:, prior:stop], target-matrix[:, :prior] @ coefficient)
                    coefficient = np.r_[coefficient, update]
                else:
                    coefficient, _ = normalized_fit(matrix[:, :stop], target)
            residual = float(np.linalg.norm(matrix @ coefficient-target))
        models.append((mode, coefficient, normalized, residual, clock.report(), digest))
    return models


def fit(sp):
    method, rng = sp["method"], np.random.default_rng(sp["seed"])
    budgets = sp.get("budgets", BUDGETS)
    max_dof = max(budgets)
    clock = FitClock()
    with clock.measure("assemble"):
        n = 28 if method == "adaptive" else 46
        base = square_grid(n, .5)
        points, sizes = base, np.full(len(base), 1/n)
        probe = square_grid(47, .371)
        probe_load = rhs(probe)
    if method == "sfrbe":
        history, controls = fit_sfrbe(sp, rng, clock, points, sizes, probe, max_dof)
        return probe, history, controls
    with clock.measure("select"):
        active = np.array([[0., 0., np.inf]])
        guides, widths = forcing_guides(probe, probe_load) if method in ("coverage", "adaptive") else (None, None)
        active_patches = np.array([[1, 1]]) if method == "pou" else None
        if method == "pou":
            active = np.column_stack((np.zeros((9, 2)), np.full(9, np.inf)))
            active_patches = np.indices((3, 3)).reshape(2, -1).T
        rebuilds, history, controls = 0, [], []
        replay_inputs = None
    with clock.measure("assemble"):
        probe_metric = material(probe)
        metric = material(points)
        target = rhs(points)*sizes
        matrix = gaussian_operator(points, metric, active, active_patches, sizes)
        marker_matrix = gaussian_operator(probe, probe_metric, active, active_patches)
    with clock.measure("solve"):
        if method == "adaptive":
            solver = IncrementalQRSolver(target, max_dof, novelty=1e-7)
            solver.refactor(matrix)
            coefficient = solver.coefficients()
        else:
            coefficient, normalized = normalized_fit(matrix, target)
    stops = [len(active)]
    for budget in budgets:
        while len(active) < budget:
            add = min(12, budget-len(active))
            with clock.measure("select"):
                residual = marker_matrix @ coefficient-probe_load
                count = add*4 if method in ("adaptive", "coverage") else add
                trial, patches = candidate_batch(rng, probe, probe_load, method, residual, count, guides, widths)
            with clock.measure("assemble"):
                columns = gaussian_operator(points, metric, trial, patches, sizes)
            with clock.measure("select"):
                if method == "adaptive":
                    chosen = BatchOrthogonalSelector(solver).select(columns, add)
                    indices = np.array([i for i, _, _ in chosen], dtype=int)
                    if not len(indices):
                        raise ValueError(f"No admissible local atom at budget {budget}")
                elif method == "coverage":
                    indices = coverage(trial, active, probe, residual, add)
                else:
                    indices = np.arange(add)
                accepted = trial[indices]
                active = np.vstack((active, accepted))
                if patches is not None:
                    active_patches = np.vstack((active_patches, patches[indices]))
                new_points, new_sizes = refine(points, sizes, accepted) if method == "adaptive" else (points, sizes)
            with clock.measure("assemble"):
                new_patch = patches[indices] if patches is not None else None
                probe_columns = gaussian_operator(probe, probe_metric, accepted, new_patch)
                marker_matrix = np.column_stack((marker_matrix, probe_columns))
                if len(new_points) != len(points):
                    points, sizes = new_points, new_sizes
                    metric = material(points)
                    target = rhs(points)*sizes
                    matrix = gaussian_operator(points, metric, active, weights=sizes)
                    rebuilds += 1
                else:
                    matrix = np.column_stack((matrix, columns[:, indices]))
            with clock.measure("solve"):
                if method == "adaptive":
                    if solver.rhs.shape != target.shape:
                        solver = IncrementalQRSolver(target, max_dof, novelty=1e-7)
                        solver.refactor(matrix)
                    coefficient = solver.coefficients()
                else:
                    coefficient, normalized = normalized_fit(matrix, target)
            stops.append(len(active))
        r = solver.r[:solver.size, :solver.size] if method == "adaptive" else normalized
        residual = float(np.linalg.norm(matrix @ coefficient-target))
        history.append(phase_record(points, active, active_patches, coefficient, r, residual, budget, clock, rebuilds))
        if method == "adaptive" and budget == 184:
            replay_inputs = matrix, target, tuple(stops), active, points
    if replay_inputs is not None:
        active_184, points_184 = replay_inputs[-2:]
        controls = [(mode, points_184, active_184, coef, r, error, time, digest)
                    for mode, coef, r, error, time, digest in replay(*replay_inputs)]
    if method == "adaptive" and sp.get("artifacts"):
        directory = Path(sp["artifacts"])
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory/f'local_seed{sp["seed"]}.npz', atoms=active, points=points, sizes=sizes,
                            base=base, coefficients=coefficient)
    return probe, history, controls


def predict(points, trial, patches, coefficient):
    shape = (len(points), 4)
    output = np.empty(shape)
    metric = material(points)
    for first in range(0, len(points), 640):
        sl = slice(first, first+640)
        p = points[sl]
        if isinstance(trial, list):
            v, dx, dy, lap = (np.column_stack(group) for group in zip(*(ridge_design(p, b) for b in trial)))
        else:
            v, dx, dy, lap = gaussian(p, trial, patches)
        operator = apply_operator((metric[0][sl], metric[1][sl]), dx, dy, lap)
        output[sl] = np.column_stack((v @ coefficient, dx @ coefficient, dy @ coefficient, operator @ coefficient))
    return output


def evaluate(sp, fitted):
    probe, history, controls = fitted
    check = evaluation_grid()
    truth, truth_gradient, load = exact(check)
    weights = np.full(len(check), 1/len(check))
    rows = []
    for points, trial, patches, coefficient, r, residual, budget, time, rss, rebuilds in history:
        predicted = predict(check, trial, patches, coefficient)
        row = dict(time, **point_evidence(points, probe, check),
                   **field_errors(predicted[:, 0], predicted[:, 1:3], truth, truth_gradient, weights),
                   **spectrum_metrics(svdvals(r), (len(points), len(coefficient))), budget=budget, dof=len(coefficient),
                   peak_rss_mib=rss, n_fit=len(points), qr_rebuilds=rebuilds, fit_rms=residual,
                   independent_rms=float(np.sqrt(weights @ (predicted[:, 3]-load)**2)))
        if budget == 184 and controls:
            for mode, coords, active, coef, r_control, res, update, digest in controls:
                values = predict(check, active, None, coef)
                metrics = field_errors(values[:, 0], values[:, 1:3], truth, truth_gradient, weights)
                metrics.update(fit_rms=res, time_update_s=update["time_solve_s"], trajectory_sha256=digest)
                row.update({f"{mode}_{key}": value for key, value in metrics.items()})
        rows.append(row)
    return rows
