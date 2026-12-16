"""Body-fitted quadrilateral FEM for the bounded impedance scattering problem."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from experiments.exp5_impedance_ellipse import lagrange

from .bench import FitClock, peak_rss_mib
from .scatter_geometry import Curve, RADIUS, domain, independent_domain_points, periodic_grid, validate_domain


class InvalidCurvedElement(ValueError):
    """A projected high-order element lost its positive Jacobian."""


def incident(points, k, angles):
    angles = np.atleast_1d(angles)
    direction = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    return np.exp(1j * k * (points @ direction.T))


def tensor_basis(xi, eta, degree, indices):
    a, da = lagrange((xi + 1) / 2, degree)
    b, db = lagrange((eta + 1) / 2, degree)
    i, j = indices.T
    return a[:, i] * b[:, j], np.stack((.5 * da[:, i] * b[:, j], .5 * a[:, i] * db[:, j]), axis=-1)


def jacobians(basis_derivatives, coordinates):
    return np.einsum("qaj,eai->eqij", basis_derivatives, coordinates, optimize=True)


@dataclass
class Mesh:
    coordinates: np.ndarray
    cells: np.ndarray
    inner_nodes: np.ndarray
    inner_edges: np.ndarray
    outer_edges: np.ndarray
    indices: np.ndarray
    edge_indices: np.ndarray
    degree: int


def make_mesh(curves, size, degree):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size * .20)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 42)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.model.add("scattering")
        geo = gmsh.model.geo

        def loop(curve):
            if curve.shape == "circle":
                origin = geo.addPoint(*curve.center, 0., size)
                corners = [geo.addPoint(*p, 0., size) for p in curve(periodic_grid(4))]
                edges = [geo.addCircleArc(corners[i], origin, corners[(i + 1) % 4]) for i in range(4)]
            else:
                vertices = [geo.addPoint(*p, 0., size) for p in curve(periodic_grid(280))]
                edges = [geo.addSpline(vertices + vertices[:1])]
            return geo.addCurveLoop(edges), edges

        exterior = Curve("circle", RADIUS)
        outer_loop, outer = loop(exterior)
        holes = [loop(curve) for curve in curves]
        geo.addPlaneSurface([outer_loop, *(l for l, _ in holes)])
        geo.synchronize()
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(degree)
        gmsh.model.mesh.optimize("HighOrderFastCurving")
        grid = gmsh.model.mesh
        cell_type = grid.getElementType("Quadrangle", degree)
        edge_type = grid.getElementType("Line", degree)
        element_types, _, cell_tags = grid.getElements(2)
        if list(element_types) != [cell_type]:
            raise ValueError(f"Expected complete order-{degree} quadrilaterals; got {element_types}")
        _, _, _, nloc, local_coords, _ = grid.getElementProperties(cell_type)
        _, _, _, nedge, edge_coords, _ = grid.getElementProperties(edge_type)
        tags, xy, _ = grid.getNodes()
        sorting = np.argsort(tags)
        xyz = xy.reshape(-1, 3)[sorting]
        tags = tags[sorting]
        cells = np.searchsorted(tags, cell_tags[0].reshape(-1, nloc))
        outer_cells = np.vstack([grid.getElementsByType(edge_type, tag)[1].reshape(-1, nedge) for tag in outer])
        outer_edges = np.searchsorted(tags, outer_cells)
        inner_nodes, inner_edges = [], []
        for curve, (_, edges) in zip(curves, holes):
            edge_nodes = np.vstack([grid.getElementsByType(edge_type, tag)[1].reshape(-1, nedge) for tag in edges])
            boundary_tags = np.unique(edge_nodes)
            idx = np.searchsorted(tags, boundary_tags)
            xyz[idx, :2] = curve.project(xyz[idx, :2])
            inner_nodes.extend(idx)
            inner_edges.extend(np.searchsorted(tags, edge_nodes))
        used = np.unique(cells)
        return Mesh(xyz[used, :2].copy(), np.searchsorted(used, cells), np.searchsorted(used, inner_nodes),
                    np.searchsorted(used, inner_edges),
                    np.searchsorted(used, outer_edges),
                    np.rint((np.asarray(local_coords).reshape(-1, 2) + 1) * degree / 2).astype(int),
                    np.rint((np.asarray(edge_coords) + 1) * degree / 2).astype(int), degree)
    finally:
        gmsh.finalize()


def assemble(mesh, k):
    dim, count = mesh.cells.shape
    gauss, weights = leggauss(mesh.degree + 4)
    rr, ss = np.meshgrid(gauss, gauss, indexing="ij")
    weights2 = np.outer(weights, weights).ravel()
    phi, derivative = tensor_basis(rr.ravel(), ss.ravel(), mesh.degree, mesh.indices)
    total_entries = dim * count * count
    rows = np.empty(total_entries, dtype=np.int32)
    cols = np.empty_like(rows)
    data = np.empty(total_entries)
    for begin in range(0, dim, 80):
        stop = min(begin + 80, dim)
        cells = mesh.cells[begin:stop]
        jac = jacobians(derivative, mesh.coordinates[cells])
        det = jac[:, :, 0, 0] * jac[:, :, 1, 1] - jac[:, :, 1, 0] * jac[:, :, 0, 1]
        if np.min(det) <= 0:
            raise InvalidCurvedElement(f"Invalid curved element with Jacobian {np.min(det):.3e}")
        gx = (jac[:, :, 1, 1, None] * derivative[None, :, :, 0] -
              jac[:, :, 1, 0, None] * derivative[None, :, :, 1]) / det[:, :, None]
        gy = (-jac[:, :, 0, 1, None] * derivative[None, :, :, 0] +
              jac[:, :, 0, 0, None] * derivative[None, :, :, 1]) / det[:, :, None]
        weight = (det * weights2)[:, :, None]
        local = gx.transpose(0, 2, 1) @ (gx * weight) + gy.transpose(0, 2, 1) @ (gy * weight)
        local -= k**2 * (phi.T @ (phi * weight))
        dest = slice(begin * count**2, stop * count**2)
        rows[dest] = np.broadcast_to(cells[:, :, None], local.shape).reshape(-1)
        cols[dest] = np.broadcast_to(cells[:, None, :], local.shape).reshape(-1)
        data[dest] = local.reshape(-1)
    n = len(mesh.coordinates)
    matrix = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsc()
    ephi, ediff = lagrange((gauss + 1) / 2, mesh.degree)
    ephi, ediff = ephi[:, mesh.edge_indices], .5 * ediff[:, mesh.edge_indices]
    edges = mesh.outer_edges
    length = np.linalg.norm(ediff @ mesh.coordinates[edges], axis=-1)
    mass = ephi.T @ ((length * weights)[:, :, None] * ephi)
    row = np.broadcast_to(edges[:, :, None], mass.shape).ravel()
    col = np.broadcast_to(edges[:, None, :], mass.shape).ravel()
    return matrix + coo_matrix((-1j * k * mass.ravel(), (row, col)), shape=(n, n)).tocsc()


def solve(mesh, matrix, k, angles):
    values = np.zeros((len(mesh.coordinates), len(angles)), dtype=np.complex128)
    boundary = mesh.inner_nodes
    values[boundary] = -incident(mesh.coordinates[boundary], k, angles)
    mask = np.ones(len(values), dtype=bool)
    mask[boundary] = False
    rhs = -(matrix[mask][:, boundary] @ values[boundary])
    factor = splu(matrix[mask][:, mask], permc_spec="MMD_AT_PLUS_A")
    values[mask] = factor.solve(rhs)
    return values, int(np.count_nonzero(mask))


def assembled_mesh(curves, size, degree, k):
    mesh_seconds = 0.
    last_error = None
    for attempt, factor in enumerate((1., .94, .88, .81), start=1):
        actual = size * factor
        mesh_start = perf_counter()
        mesh = make_mesh(curves, actual, degree)
        mesh_seconds += perf_counter() - mesh_start
        try:
            matrix = assemble(mesh, k)
        except InvalidCurvedElement as error:
            last_error = error
            continue
        return mesh, matrix, mesh_seconds, actual, attempt
    raise InvalidCurvedElement(f"No positive-Jacobian mesh at nominal size {size:g}") from last_error


def field(mesh, nodal, points):
    cell_centers = mesh.coordinates[mesh.cells[:, :4]].mean(axis=1)
    candidates = cKDTree(cell_centers).query(points, k=min(36, len(cell_centers)))[1]
    unchecked = np.arange(len(points))
    result = np.empty((len(points), nodal.shape[1]), dtype=nodal.dtype)
    gradient = np.empty((*result.shape, 2), dtype=nodal.dtype)
    for rank in range(candidates.shape[1]):
        if not len(unchecked):
            return result, gradient
        cells = mesh.cells[candidates[unchecked, rank]]
        xy = mesh.coordinates[cells]
        uv = np.zeros_like(points[unchecked])
        for _ in range(11):
            phi, derivative = tensor_basis(*uv.T, mesh.degree, mesh.indices)
            difference = np.einsum("qa,qai->qi", phi, xy) - points[unchecked]
            jac = np.einsum("qaj,qai->qij", derivative, xy)
            try:
                delta = np.linalg.solve(jac, difference[..., None])[..., 0]
            except np.linalg.LinAlgError:
                delta = (np.linalg.pinv(jac) @ difference[..., None])[..., 0]
            uv = np.clip(uv - delta, -1.40, 1.40)
        phi, derivative = tensor_basis(*uv.T, mesh.degree, mesh.indices)
        arrived = (abs(uv).max(axis=1) <= 1 + 1e-8) & (
            np.linalg.norm(np.einsum("qa,qai->qi", phi, xy) - points[unchecked], axis=1) < 1e-10)
        locally = nodal[cells[arrived]]
        target = unchecked[arrived]
        result[target] = np.einsum("qa,qal->ql", phi[arrived], locally)
        jac = np.einsum("qaj,qai->qij", derivative[arrived], xy[arrived])
        transform = np.linalg.inv(jac)
        deriv = np.einsum("qaj,qji->qai", derivative[arrived], transform)
        gradient[target] = np.einsum("qai,qal->qli", deriv, locally)
        unchecked = unchecked[~arrived]
    if len(unchecked):
        raise ValueError(f"{len(unchecked)} independent points could not be assigned a curved cell")
    return result, gradient


def boundary_field(mesh, nodal, points, *, outer):
    """Evaluate the one-sided trace at projected, off-node mesh-edge points."""
    edges = mesh.outer_edges if outer else mesh.inner_edges
    locations = mesh.coordinates[edges]
    centers = locations[:, :2].mean(axis=1)
    nearest = cKDTree(centers).query(points, k=min(12, len(edges)))[1]
    geometry = locations[nearest]
    eta = np.full(nearest.shape, .5)
    for _ in range(9):
        basis, derivative = lagrange(eta.ravel(), mesh.degree)
        shape = (*eta.shape, len(mesh.edge_indices))
        n = basis[:, mesh.edge_indices].reshape(shape)
        dn = derivative[:, mesh.edge_indices].reshape(shape)
        coordinates = np.einsum("qki,qkid->qkd", n, geometry)
        tangent = np.einsum("qki,qkid->qkd", dn, geometry)
        eta = np.clip(eta - np.sum((coordinates - points[:, None]) * tangent, axis=-1)
                      / np.sum(tangent**2, axis=-1), 0., 1.)
    basis = lagrange(eta.ravel(), mesh.degree)[0][:, mesh.edge_indices].reshape(shape)
    across = np.einsum("qki,qkid->qkd", basis, geometry) - points[:, None]
    best = np.linalg.norm(across, axis=2).argmin(axis=1)
    row = np.arange(len(points))
    nodes = edges[nearest[row, best], :2]
    t = eta[row, best]
    edge_map = {}
    for cell in range(len(mesh.cells)):
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            v, w = mesh.cells[cell, [a, b]]
            edge_map[(v, w)] = (cell, a, b)
            edge_map[(w, v)] = (cell, b, a)
    cell, a, b = np.asarray([edge_map[tuple(pair)] for pair in nodes]).T
    uv = (2. / mesh.degree) * ((1 - t[:, None]) * mesh.indices[a] + t[:, None] * mesh.indices[b]) - 1.
    phi, diff = tensor_basis(*uv.T, mesh.degree, mesh.indices)
    cell_xyz = mesh.coordinates[mesh.cells[cell]]
    jac = np.einsum("qaj,qai->qij", diff, cell_xyz)
    grad = np.einsum("qaj,qji->qai", diff, np.linalg.inv(jac))
    coefficient = nodal[mesh.cells[cell]]
    return (np.einsum("qa,qal->ql", phi, coefficient), np.einsum("qai,qal->qli", grad, coefficient),
            float(np.linalg.norm(across[row, best], axis=1).max()))


def fitted_reference(geometry, k, angles, degree, size):
    curves = domain(geometry)
    geom = validate_domain(curves)
    clock = FitClock()
    with clock.measure("assemble"):
        mesh, matrix, mesh_seconds, actual, attempts = assembled_mesh(curves, size, degree, k)
    with clock.measure("solve"):
        nodal, free = solve(mesh, matrix, k, angles)
    rss = peak_rss_mib()
    stats = {"dof": free, "eff_rank": free, "mesh_time_s": mesh_seconds, "actual_mesh_size": actual,
             "mesh_attempts": attempts, "peak_rss_mib": rss,
             "cells": len(mesh.cells), **clock.report(), **geom}
    return mesh, nodal, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=("star", "kite", "cluster"))
    parser.add_argument("k", type=int)
    parser.add_argument("--degree", type=int, default=7)
    parser.add_argument("--size", type=float, required=True)
    parser.add_argument("--angles", nargs="+", type=float, default=[.30, 1.05])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mesh, nodal, stats = fitted_reference(args.geometry, args.k, args.angles, args.degree, args.size)
    points, weights = independent_domain_points(domain(args.geometry))
    value, gradient = field(mesh, nodal, points)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, points=points, weights=weights, value=value, gradient=gradient,
                        angles=args.angles, degree=args.degree, size=args.size, **stats)
    temporary.replace(args.out)
    print(args.geometry, args.k, args.degree, args.size, stats, flush=True)


if __name__ == "__main__":
    main()
