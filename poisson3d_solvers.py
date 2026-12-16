"""Replay the same accepted 3D feature sequence with five least-squares solvers."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import svd, svdvals
from scipy.sparse.linalg import lsqr

from se_rfm.poisson3d import sine_window
from se_rfm.solvers import BlockQRFactor, IncrementalSketchSolver

from .bench import FitClock, SEEDS, peak_rss_mib, spectrum_metrics
from .poisson3d_problem import LEVELS, design, points, rhs
from .poisson3d_rfm import Fitted, evaluate, subset


METHODS = ("svd", "qr", "lsqr", "srht", "count")
TRACE_DIRECTORY = "results/cicp_validation/poisson3d_trajectories"
STRESS_DIRECTORY = "results/cicp_validation/poisson3d_stress_trajectories"


def configurations():
    cases = []
    for level, profile in ((1,"1"),(2,"2"),(3,"3"),(3,"3S")):
        n,m = LEVELS[level-1]
        trace = STRESS_DIRECTORY if profile == "3S" else TRACE_DIRECTORY
        checkpoints = sorted({256,300,min(m,1024),m})
        for i,seed in enumerate(SEEDS):
            order = METHODS[i:]+METHODS[:i]
            for method in order:
                for ratio in (1.5,2.,3.,4.) if method=="count" else (3.,):
                    options = dict(prefix_qr=True,prefix_tolerance=1e-6) if method in ("srht","count") else {}
                    cases.append(dict(level=level, profile=profile, n=n, m=m, method=method, seed=seed,
                        oversampling=ratio, trace_directory=trace, fused_assembly=True,
                        solve_checkpoints=checkpoints, **options))
    return cases


def load_trajectory(spec):
    directory = Path(spec.get("trace_directory", TRACE_DIRECTORY))
    filename = directory / f"level-{spec['level']}-seed-{spec['seed']}.npz"
    checksum = hashlib.sha256(filename.read_bytes()).hexdigest()
    with np.load(filename) as records:
        n, seed = int(records["rows"]), int(records["seed"])
        centers = records["centers"]
        widths = records["widths"]
        checkpoints = np.unique(records["checkpoints"])
    if n != spec["n"] or seed != spec["seed"] or len(centers) != spec["m"] or checkpoints[-1] != spec["m"]:
        raise ValueError(f"Trajectory {filename} does not match the configured problem and budget")
    return (centers, widths, np.zeros(len(centers), dtype=int)), checkpoints, checksum


def fit(spec):
    n, capacity, method, seed = spec["n"], spec["m"], spec["method"], spec["seed"]
    atoms, stages, checksum = load_trajectory(spec)
    clock = FitClock()
    fused = spec.get("fused_assembly", False)
    if fused:
        from .poisson3d_kernel import assemble_columns
    with clock.measure("assemble"):
        sample = points(n, seed)
        scale = np.sqrt(n)
        forcing = rhs(sample) / scale
        matrix = np.empty((n, capacity), dtype=float, order="F")
        norms = np.empty(capacity)
        if fused:
            window, gradient = sine_window(sample)
            gradient = np.column_stack(gradient)
    coefficient = None
    snapshots = []
    previous_size = 0
    block_factor = None
    sketch = None
    sketched_rhs = None
    stages = stages[-1:] if method == "svd" else stages
    solve_checkpoints = spec.get("solve_checkpoints")
    if solve_checkpoints is not None:
        solve_checkpoints = set(solve_checkpoints)
        if capacity not in solve_checkpoints:
            raise ValueError("The replay must include a final solve")
    for end in stages:
        solve_now = method == "svd" or solve_checkpoints is None or end in solve_checkpoints
        with clock.measure("assemble"):
            for start in range(previous_size, end, 24):
                stop = min(end, start + 24)
                if fused:
                    centers, widths, _ = subset(atoms, slice(start, stop))
                    norms[start:stop] = assemble_columns(sample, centers, widths, window, gradient,
                                                         scale, matrix[:, start:stop])
                else:
                    block = design(sample, subset(atoms, slice(start, stop))) / scale
                    norms[start:stop] = np.linalg.norm(block, axis=0)
                    matrix[:, start:stop] = block / norms[start:stop]
        matrix_prefix = matrix[:, :end]
        solver_data = {}
        singular = None
        condition_kind = "same trajectory as SVD"
        with clock.measure("solve"):
            if method == "svd":
                u, singular, v = svd(matrix_prefix, full_matrices=False, check_finite=False, overwrite_a=True)
                cutoff = 1e-12 * singular[0]
                rank = int(np.count_nonzero(singular > cutoff))
                projected = u[:, :rank].T @ forcing
                coefficient = v[:rank].T @ (projected / singular[:rank])
                fitted_residual = np.linalg.norm(u[:, :rank] @ projected - forcing)
                condition_kind = "full SVD"
                solver_data["retained_svd_rank"] = rank
            elif method == "qr" or (method in ("count", "srht") and spec.get("prefix_qr")
                                     and (n < 10_000 or end < 300)):
                if block_factor is None:
                    prefix_capacity = min(capacity, 299) if n >= 10_000 and method != "qr" else capacity
                    block_factor = BlockQRFactor(n, prefix_capacity)
                for start in range(previous_size, end, 64):
                    block_factor.append(matrix[:, start:min(end, start + 64)])
                if solve_now:
                    coefficient = block_factor.solve(forcing)
                condition_kind = "full QR factor"
            elif method in ("count", "srht") and n >= 10_000 and end >= 300:
                if sketch is None:
                    sketch = IncrementalSketchSolver(n, capacity, np.random.default_rng(seed + 8201),
                                                     spec["oversampling"], method)
                    block_factor = None
                    if spec.get("sketch_tail_start"):
                        sketched_rhs = sketch.apply(forcing[:, None])[:, 0]
                for start in range(sketch.factor.size, end, 64):
                    sketch.append(matrix[:, start:min(end, start + 64)])
                if solve_now:
                    tolerance = spec.get("prefix_tolerance", 2e-10) if end < capacity else 2e-10
                    coefficient, solver_data = sketch.solve(matrix_prefix, forcing, tolerance=tolerance, max_iterations=200,
                                                            initial_coefficients=coefficient, sketched_rhs=sketched_rhs)
                    solver_data["lsqr_tolerance"] = tolerance
                condition_kind = "sketched QR estimate"
            elif solve_now:
                initial = None if coefficient is None else np.pad(coefficient, (0, end - len(coefficient)))
                out = lsqr(matrix_prefix, forcing, atol=2e-10, btol=2e-10, iter_lim=200, x0=initial)
                coefficient = out[0]
                solver_data = dict(iterations=int(out[2]), stop=int(out[1]), lsqr_acond=float(out[6]))
        previous_size = end
        if not solve_now:
            continue
        rss = peak_rss_mib()
        if method != "svd":
            fitted_residual = np.linalg.norm(matrix_prefix @ coefficient - forcing)
        if end == capacity and method == "qr":
            singular = svdvals(block_factor.triangular, check_finite=False)
        if end == capacity and sketch is not None:
            singular = svdvals(sketch.factor.triangular, check_finite=False)
        stats = spectrum_metrics(singular, (n, end)) if singular is not None else {}
        snapshots.append((coefficient / norms[:end], dict(
            budget=int(end), dof=int(end), **clock.report(), **stats, **solver_data,
            cond2_method=condition_kind, cond_lsqr=solver_data.get("lsqr_acond"), iters=solver_data.get("iterations"),
            trajectory_sha256=checksum, peak_rss_mib=rss,
            relative_fit_residual=float(fitted_residual / np.linalg.norm(forcing)))))
    return Fitted(atoms, sample, sample, None, snapshots)
