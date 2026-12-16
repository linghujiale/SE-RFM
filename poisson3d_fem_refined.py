"""Sparse tensor-product Q2 baseline with slab-quadrature CG at 32 cells."""

import hashlib

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

from .bench import FitClock, field_errors, peak_rss_mib
from .poisson3d_fem import axis_product, component_matrices, field
from .poisson3d_problem import exact, points, rhs


def configurations():
    return [dict(method="q2_fem", cells=32, seed=0)]


def sparse_axis(operator, tensor, axis):
    leading = np.moveaxis(tensor, axis, 0)
    image = operator @ leading.reshape(leading.shape[0], -1)
    return np.moveaxis(image.reshape(leading.shape), 0, axis)


def load_vector(nodes, weighted, evaluation):
    load = np.zeros((weighted.shape[0],)*3)
    digest = hashlib.sha256()
    if np.any(np.all(np.isin(evaluation, nodes), axis=1)):
        raise ValueError("Evaluation grid intersects Q2 quadrature")
    for start in range(0, len(nodes), 8):
        slab = slice(start, start + 8)
        grid = np.column_stack([v.ravel() for v in np.meshgrid(nodes[slab], nodes, nodes, indexing="ij")])
        digest.update(grid.tobytes())
        values = rhs(grid).reshape((-1, len(nodes), len(nodes)))
        intermediate = axis_product(weighted, axis_product(weighted, values, 1), 2)
        load += axis_product(weighted[:, slab], intermediate, 0)
    return load, {"size": len(nodes)**3, "sha256_float64": digest.hexdigest()}


def fit(spec):
    clock = FitClock()
    evaluation = points(8192, 763451)
    with clock.measure("assemble"):
        nodes, weighted, mass, stiff = component_matrices(spec["cells"], spec.get("quadrature", 5))
        load, fit_grid = load_vector(nodes, weighted, evaluation)
        mass_diag, stiff_diag = mass.diagonal(), stiff.diagonal()
        masses = np.einsum("i,j,k->ijk", stiff_diag, mass_diag, mass_diag)
        diagonal = masses + masses.transpose(1, 0, 2) + masses.transpose(1, 2, 0)
        mass, stiff = csr_matrix(mass), csr_matrix(stiff)

        def apply(vector):
            tensor = vector.reshape(load.shape)
            mx = sparse_axis(mass, tensor, 0)
            mxy = sparse_axis(mass, mx, 1)
            first = sparse_axis(stiff, sparse_axis(mass, sparse_axis(mass, tensor, 1), 2), 0)
            second = sparse_axis(mass, sparse_axis(stiff, mx, 1), 2)
            third = sparse_axis(stiff, mxy, 2)
            return (first + second + third).ravel()

        matrix = LinearOperator((load.size, load.size), matvec=apply, dtype=np.float64)
        jacobi = LinearOperator(matrix.shape, matvec=lambda vector: vector / diagonal.ravel(), dtype=np.float64)
    iterations = 0

    def count(_iterate):
        nonlocal iterations
        iterations += 1

    with clock.measure("solve"):
        solution, info = cg(matrix, load.ravel(), M=jacobi, rtol=1e-11, atol=0., maxiter=4000, callback=count)
        relative_residual = np.linalg.norm(matrix @ solution - load.ravel()) / np.linalg.norm(load)
        if info != 0 or relative_residual > 1e-9:
            raise ValueError(f"Jacobi-preconditioned CG failed: info={info}, residual={relative_residual:.3g}")
    stats = dict(clock.report(), peak_rss_mib=peak_rss_mib(), relative_residual=float(relative_residual),
                 iters=iterations, solver="Jacobi-preconditioned tensor sparse CG")
    return solution.reshape(load.shape), evaluation, fit_grid, stats


def evaluate(spec, fitted):
    coefficients, evaluation, fit_grid, stats = fitted
    evaluation_grid = {"size": len(evaluation), "sha256_float64": hashlib.sha256(evaluation.tobytes()).hexdigest()}
    truth, truth_gradient = exact(evaluation)
    value, gradient = field(coefficients, evaluation, spec["cells"])
    return [dict(stats, fit_grid=fit_grid, probe_grid=fit_grid, evaluation_grid=evaluation_grid,
                 **field_errors(value, gradient, truth, truth_gradient, np.full(len(evaluation), 1 / len(evaluation))),
                 budget=coefficients.size, dof=coefficients.size, eff_rank=coefficients.size)]
