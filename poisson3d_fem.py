"""Sparse tensor-product Q2 baseline for the localized 3D Poisson problem."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, kron

from .bench import FitClock, field_errors, peak_rss_mib, point_evidence
from .poisson3d_problem import exact, points, rhs


def configurations():
    return [dict(method="q2_fem", cells=cells, seed=0) for cells in (12, 16, 24)]


def basis(t):
    return (np.stack(((1 - t) * (1 - 2*t), 4*t*(1 - t), t*(2*t - 1)), axis=-1),
            np.stack((4*t - 3, 4 - 8*t, 4*t - 1), axis=-1))


def component_matrices(cells, quadrature_order=5):
    locations, weights = leggauss(quadrature_order)
    t = (locations + 1) / 2.
    x = ((np.arange(cells)[:, None] + t) / cells).ravel()
    w = np.tile(weights / (2 * cells), cells)
    value, derivative = basis(t)
    evaluation = np.zeros((len(x), 2*cells + 1))
    gradient = np.zeros_like(evaluation)
    rows = np.arange(len(x))[:, None]
    nodes = (2 * np.repeat(np.arange(cells), quadrature_order))[:, None] + np.arange(3)
    evaluation[rows, nodes] = np.tile(value, (cells, 1))
    gradient[rows, nodes] = cells * np.tile(derivative, (cells, 1))
    evaluation = evaluation[:, 1:-1]
    gradient = gradient[:, 1:-1]
    weighted = evaluation.T * w
    mass = weighted @ evaluation
    stiffness = gradient.T @ (w[:, None] * gradient)
    return x, weighted, mass, stiffness


def axis_product(operator, tensor, axis):
    return np.moveaxis(np.tensordot(operator, tensor, axes=(1, axis)), 0, axis)


def tensor_product(operator, tensor):
    for axis in range(3):
        tensor = axis_product(operator, tensor, axis)
    return tensor


def fit(spec):
    cells = spec["cells"]
    clock = FitClock()
    with clock.measure("assemble"):
        x, weighted, mass, stiffness = component_matrices(cells, spec.get("quadrature", 5))
        quadrature_points = np.column_stack([v.ravel() for v in np.meshgrid(x, x, x, indexing="ij")])
        loads = rhs(quadrature_points).reshape((len(x),) * 3)
        load = tensor_product(weighted, loads)
        mass_sparse, stiff_sparse = csr_matrix(mass), csr_matrix(stiffness)
        matrix = (kron(stiff_sparse, kron(mass_sparse, mass_sparse, format="csr"), format="csr")
                  + kron(mass_sparse, kron(stiff_sparse, mass_sparse, format="csr"), format="csr")
                  + kron(mass_sparse, kron(mass_sparse, stiff_sparse, format="csr"), format="csr"))
    with clock.measure("solve"):
        eigenvalues, modes = eigh(stiffness, mass, check_finite=False)
        denominator = eigenvalues[:, None, None] + eigenvalues[None, :, None] + eigenvalues[None, None, :]

        def inverse(vector):
            weighted = tensor_product(modes.T, vector.reshape(load.shape))
            return tensor_product(modes, weighted / denominator)

        solution = inverse(load.ravel())
    return solution, load, matrix, inverse, quadrature_points, {**clock.report(), "peak_rss_mib": peak_rss_mib()}


def field(coefficients, x, cells):
    scaled = cells * x
    cell = np.minimum(scaled.astype(int), cells - 1)
    t = scaled - cell
    values, derivatives = basis(t)
    grid = np.pad(coefficients, 1)
    nodes = (2 * cell)[:, :, None] + np.arange(3)
    block = grid[nodes[:, 0, :, None, None], nodes[:, 1, None, :, None], nodes[:, 2, None, None, :]]
    factors = list(values.transpose(1, 0, 2))
    value = np.einsum("qi,qj,qk,qijk->q", *factors, block)
    gradient = np.empty((len(x), 3))
    for d in range(3):
        active = factors.copy()
        active[d] = cells * derivatives[:, d]
        gradient[:, d] = np.einsum("qi,qj,qk,qijk->q", *active, block)
    return value, gradient


def spd_radius(apply, vector, iterations=35):
    for _ in range(iterations):
        image = np.asarray(apply(vector)).ravel()
        vector = image / np.linalg.norm(image)
    return float(np.vdot(vector, np.asarray(apply(vector)).ravel()))


def evaluate(spec, fitted):
    coefficients, load, matrix, inverse, quadrature_points, stats = fitted
    evaluation = points(8192, 763451)
    truth, truth_gradient = exact(evaluation)
    value, gradient = field(coefficients, evaluation, spec["cells"])
    trial = np.random.default_rng(88511).standard_normal(matrix.shape[0])
    trial /= np.linalg.norm(trial)
    condition = spd_radius(matrix.dot, trial) * spd_radius(inverse, trial)
    relative_residual = np.linalg.norm(matrix @ coefficients.ravel() - load.ravel()) / np.linalg.norm(load)
    if relative_residual > 1e-9:
        raise ValueError(f"Q2 tensor solver failed the sparse residual check: {relative_residual:.3g}")
    dof = coefficients.size
    return [dict(stats, **point_evidence(quadrature_points, quadrature_points, evaluation),
                 **field_errors(value, gradient, truth, truth_gradient, np.full(len(evaluation), 1 / len(evaluation))),
                 budget=dof, dof=dof, eff_rank=dof, cond2=condition, cond2_method="sparse and inverse power estimate",
                 relative_residual=float(relative_residual), matrix_nonzeros=matrix.nnz)]
