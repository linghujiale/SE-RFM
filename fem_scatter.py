"""Isolated Q3/Q5 comparison runs for all three scattering geometries."""

import numpy as np

from .bench import field_errors, point_evidence
from .scatter import INCIDENCES, SCATTER_CASES, boundary_points, reference_data
from .scatter_fem import boundary_field, field, fitted_reference, incident
from .scatter_geometry import RADIUS, domain, independent_domain_points, periodic_grid, radial_units


def configurations():
    return [dict(geometry=geometry, k=k, angle=angle, method=f"q{degree}", degree=degree, h=size, seed=None)
            for geometry, wave in SCATTER_CASES.items() for k in wave for angle in INCIDENCES
            for degree in (3, 5) for size in (.13, .09, .065)]


def fit(spec):
    return fitted_reference(spec["geometry"], spec["k"], [spec["angle"]], spec["degree"], spec["h"])


def evaluate(spec, fitted):
    mesh, coefficients, stats = fitted
    curves = domain(spec["geometry"])
    points, weights = independent_domain_points(curves)
    fine, coarse = reference_data(spec, points)
    value, gradient = field(mesh, coefficients, points)
    n = max(512, 10 * spec["k"])
    inner = boundary_points(curves, n, .427)
    directions = radial_units(periodic_grid(n, .731))
    outer = RADIUS * directions
    value_inner, _, inner_projection = boundary_field(mesh, coefficients, inner, outer=False)
    trace = value_inner[:, 0] + incident(inner, spec["k"], spec["angle"])[:, 0]
    value_outer, grad_outer, outer_projection = boundary_field(mesh, coefficients, outer, outer=True)
    impedance = np.sum(directions * grad_outer[:, 0], axis=1) / spec["k"] - 1j * value_outer[:, 0]
    return [{**stats, "budget": stats["dof"], **point_evidence(mesh.coordinates, mesh.coordinates, points),
             **field_errors(value[:, 0], gradient[:, 0], *fine, weights, k=spec["k"]),
             "ref_diff": field_errors(*coarse, *fine, weights, k=spec["k"])["rel_hk1"],
             "max_boundary_projection": max(inner_projection, outer_projection),
             "inner_rms": float(np.sqrt(np.mean(abs(trace)**2))),
             "outer_rms_over_k": float(np.sqrt(np.mean(abs(impedance)**2)))}]
