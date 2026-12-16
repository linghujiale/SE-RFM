"""Conforming Q2/Q3 FEM with a direct tensor solver for the layered medium."""

import hashlib

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, solve_banded
from scipy.sparse import csr_matrix, diags

from .bench import FitClock, peak_rss_mib, point_evidence
from .wave_problem import WAVENUMBERS, errors, evaluation_grid, exact, index


def configurations():
    return [dict(method=f"q{degree}", degree=degree, k=k, cells=cells, seed=0)
            for k in WAVENUMBERS for degree in (2, 3)
            for cells in ([max(12, k//3), k//2, k, int(1.5*k), 2*k, 3*k, 4*k, 6*k, 8*k]
                          if degree == 2 else [max(12, k//3), k//2, k, int(1.5*k), 2*k, 3*k])]


def lagrange(degree, t):
    polynomials = []
    nodes = np.linspace(0, 1, degree + 1)
    for position, node in enumerate(nodes):
        others = np.delete(nodes, position)
        polynomials.append(Polynomial.fromroots(others) / np.prod(node - others))
    return (np.stack([p(t) for p in polynomials], axis=-1),
            np.stack([p.deriv()(t) for p in polynomials], axis=-1))


def grids(cells, degree):
    t, weights = leggauss(9)
    t = (t + 1) / 2
    x = ((np.arange(cells)[:, None] + t) / cells).ravel()
    weights = np.tile(weights / (2*cells), cells)
    shape, gradient = lagrange(degree, t)
    nodes = degree * np.repeat(np.arange(cells), len(t))[:, None] + np.arange(degree + 1)
    rows = np.repeat(np.arange(len(x)), degree + 1)
    ind = (rows, nodes.ravel())
    size = (len(x), degree*cells + 1)
    value = csr_matrix((np.tile(shape, (cells, 1)).ravel(), ind), shape=size)[:, 1:-1]
    derivative = csr_matrix((cells*np.tile(gradient, (cells, 1)).ravel(), ind), shape=size)[:, 1:-1]
    weighted = value.T @ diags(weights)
    mass = weighted @ value
    stiffness = derivative.T @ diags(weights) @ derivative
    refractive_mass = value.T @ diags(weights * index(x)) @ value
    return x, weighted, mass.tocsr(), stiffness.tocsr(), refractive_mass.tocsr()


def band(matrix, degree):
    array = np.zeros((2*degree + 1, matrix.shape[0]))
    for offset in range(-degree, degree + 1):
        array[degree - offset, max(offset, 0): matrix.shape[0] + min(offset, 0)] = matrix.diagonal(offset)
    return array


def fit(spec):
    clock = FitClock()
    cells, degree, k = (spec[key] for key in ("cells", "degree", "k"))
    with clock.measure("assemble"):
        x, weighted, mass, stiffness, refractive_mass = grids(cells, degree)
        load = np.zeros(mass.shape)
        for first in range(0, len(x), 64):
            sl = slice(first, first+64)
            weights = weighted[:, sl].tocsr()
            rows = np.flatnonzero(weights.getnnz(axis=1))
            forcing = -exact(x[sl, None], x[None, :], k)[2]
            load[rows, :] += weights[rows] @ (weighted @ forcing.T).T
        a = stiffness - k**2 * refractive_mass
        a_band, m_band = band(a, degree), band(mass, degree)
    with clock.measure("solve"):
        eigenvalues, modes = eigh(stiffness.toarray(), mass.toarray(), check_finite=False)

        def inverse(values):
            modal_rhs = values @ modes
            transformed = np.empty_like(modal_rhs)
            for column, eigenvalue in enumerate(eigenvalues):
                transformed[:, column] = solve_banded(
                    (degree, degree), a_band + eigenvalue * m_band,
                    modal_rhs[:, column], check_finite=False)
            return transformed @ modes.T

        coefficients = inverse(load)
    return coefficients, load, a, mass, stiffness, inverse, x, clock.report(), peak_rss_mib()


def field(coefficients, points, cells, degree):
    cell_coords = cells * points
    cell = np.minimum(cell_coords.astype(int), cells - 1)
    shape, derivative = lagrange(degree, cell_coords - cell)
    grid = np.pad(coefficients, 1)
    nodes = (degree * cell)[:, :, None] + np.arange(degree + 1)
    block = grid[nodes[:, 0, :, None], nodes[:, 1, None, :]]
    i, j = shape.transpose(1, 0, 2)
    di, dj = cells * derivative.transpose(1, 0, 2)
    value = np.einsum("qi,qj,qij->q", i, j, block)
    gradient = np.column_stack((np.einsum("qi,qj,qij->q", di, j, block),
                                np.einsum("qi,qj,qij->q", i, dj, block)))
    return value, gradient


def estimate_radius(operator, shape, steps):
    trial = np.random.default_rng(81511).normal(size=shape)
    for _ in range(steps):
        trial /= np.linalg.norm(trial)
        trial = operator(trial)
    return float(np.linalg.norm(trial))


def grid_evidence(quadrature, check):
    if (np.intersect1d(quadrature, check[:, 0]).size and
            np.intersect1d(quadrature, check[:, 1]).size):
        raise ValueError("Evaluation points intersect quadrature points")
    evidence = point_evidence(np.empty((0, 2)), np.empty((0, 2)), check)
    digest = hashlib.sha256()
    for first in range(0, len(quadrature), 64):
        subset = quadrature[first:first+64]
        points = np.column_stack((np.repeat(subset, len(quadrature)), np.tile(quadrature, len(subset))))
        digest.update(points.tobytes())
    for label in ("fit_grid", "probe_grid"):
        evidence[label] = {"size": len(quadrature)**2, "sha256_float64": digest.hexdigest()}
    return evidence


def evaluate(spec, fitted):
    coefficients, load, a, mass, stiffness, inverse, x, timing, rss = fitted
    k, degree, cells = (spec[key] for key in ("k", "degree", "cells"))

    def matrix_apply(values):
        return (mass @ (a @ values).T).T + (stiffness @ (mass @ values).T).T

    relative_residual = float(np.linalg.norm(matrix_apply(coefficients) - load) / np.linalg.norm(load))
    if relative_residual > 1e-7:
        raise ValueError(f"Q{degree} algebraic residual {relative_residual:.3g} exceeds tolerance")
    condition = estimate_radius(matrix_apply, coefficients.shape, 9) * estimate_radius(inverse, coefficients.shape, 3)
    check = evaluation_grid(k)
    truth, true_gradient, _ = exact(*check.T, k)
    values, gradients = field(coefficients, check, cells, degree)
    return [dict(timing, **errors(values, gradients, truth, true_gradient, k),
                 **grid_evidence(x, check), peak_rss_mib=rss,
                 dof=coefficients.size, budget=coefficients.size, eff_rank=coefficients.size,
                 relative_residual=relative_residual, cond2=condition,
                 cond2_method="separable stiffness and inverse power estimate")]
