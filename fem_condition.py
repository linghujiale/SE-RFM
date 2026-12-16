"""Estimate the two-norm condition of each free sparse Q3/Q5 scattering matrix."""

import numpy as np
from scipy.sparse.linalg import splu

from . import fem_scatter
from .bench import FitClock
from .scatter_fem import assembled_mesh
from .scatter_geometry import domain


def configurations():
    # Incidence affects the right-hand side but never the system matrix.
    return [{key: value for key, value in row.items() if key != "angle"}
            for row in fem_scatter.configurations() if row["angle"] == .30]


def singular_estimate(action, adjoint, start, iterations=40, tolerance=1e-5):
    x = start.copy()
    previous = 0.
    relative_change = 1.
    for _ in range(iterations):
        y = action(x)
        norm = float(np.linalg.norm(y))
        if norm == 0:
            return norm, 0.
        z = adjoint(y / norm)
        x = z / np.linalg.norm(z)
        relative_change = abs(norm - previous) / norm
        if relative_change < tolerance:
            break
        previous = norm
    return norm, relative_change


def fit(spec):
    clock = FitClock()
    with clock.measure("assemble"):
        mesh, matrix, _, actual, attempts = assembled_mesh(domain(spec["geometry"]), spec["h"], spec["degree"], spec["k"])
        keep = np.ones(len(mesh.coordinates), dtype=bool)
        keep[mesh.inner_nodes] = False
        matrix = matrix[keep][:, keep].tocsc()
    with clock.measure("solve"):
        factor = splu(matrix, permc_spec="MMD_AT_PLUS_A")
        start = np.random.default_rng(941).standard_normal((2, matrix.shape[0]))
        start = start[0] + 1j * start[1]
        start /= np.linalg.norm(start)
        adjoint = matrix.conj().T
        max_estimate, direct_delta = singular_estimate(matrix.dot, adjoint.dot, start)
        inverse_estimate, inverse_delta = singular_estimate(factor.solve, lambda x: factor.solve(x, trans="H"), start)
    return {"budget": matrix.shape[0], "dof": matrix.shape[0], "cond2": max_estimate * inverse_estimate,
            "actual_mesh_size": actual, "mesh_attempts": attempts, "sigma_max_estimate": max_estimate,
            "sigma_min_estimate": 1. / inverse_estimate,
            "condition_estimate_relative_change": max(direct_delta, inverse_delta), **clock.report()}


def evaluate(spec, row):
    return [row]
