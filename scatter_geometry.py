"""Analytic obstacle boundaries and validated inward-normal source layers."""

from dataclasses import dataclass

from matplotlib.path import Path
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.stats import qmc


RADIUS = .65
TAU = 2 * np.pi


def periodic_grid(n, shift=0.0):
    return (np.arange(n, dtype=np.float64) + shift) * (TAU / n)


def radial_units(theta):
    return np.column_stack((np.cos(theta), np.sin(theta)))


@dataclass(frozen=True)
class Curve:
    shape: str
    scale: float = 1.0
    center: tuple = (0.0, 0.0)

    def jet(self, theta):
        theta = np.atleast_1d(theta)
        direction = radial_units(theta)
        tangent = np.column_stack((-direction[:, 1], direction[:, 0]))
        if self.shape == "kite":
            x = .16 * (np.cos(theta) + .65 * np.cos(2 * theta) - .65) + .05
            y = .24 * np.sin(theta)
            position = np.column_stack((x, y))
            derivative = np.column_stack((-.16 * (np.sin(theta) + 1.30 * np.sin(2 * theta)), .24 * np.cos(theta)))
            second = np.column_stack((-.16 * (np.cos(theta) + 2.60 * np.cos(2 * theta)), -.24 * np.sin(theta)))
        else:
            if self.shape == "star":
                radius = .22 * (1 + .38 * np.cos(5 * theta))
                first = -.22 * .38 * 5 * np.sin(5 * theta)
                second_radius = -.22 * .38 * 25 * np.cos(5 * theta)
            else:
                radius = np.ones_like(theta)
                first = second_radius = np.zeros_like(theta)
            position = radius[:, None] * direction
            derivative = first[:, None] * direction + radius[:, None] * tangent
            second = (second_radius - radius)[:, None] * direction + 2 * first[:, None] * tangent
        return position * self.scale + self.center, derivative * self.scale, second * self.scale

    def __call__(self, theta):
        return self.jet(theta)[0]

    def contains(self, points):
        """Test strict interior membership using each analytic parametrization."""
        xy = (points - self.center) / self.scale
        if self.shape == "kite":
            y = xy[:, 1] / .24
            cosine_squared = np.maximum(0., 1. - y**2)
            half_width = .16 * np.sqrt(cosine_squared)
            midpoint = .05 + .16 * .65 * (2 * cosine_squared - 2.)
            return (np.abs(y) < 1.) & (np.abs(xy[:, 0] - midpoint) < half_width)
        radius = np.hypot(*xy.T)
        if self.shape == "star":
            theta = np.arctan2(xy[:, 1], xy[:, 0])
            return radius < .22 * (1 + .38 * np.cos(5 * theta))
        return radius < 1.

    def project(self, points):
        dense_theta = periodic_grid(2048)
        closest = cKDTree(self(dense_theta)).query(points)[1]
        theta = dense_theta[closest]
        for _ in range(5):
            xy, tangent, second = self.jet(theta)
            away = xy - points
            theta -= np.sum(away * tangent, axis=1) / np.sum(tangent**2 + away * second, axis=1)
        return self(theta)


def segment_crossing(polygon):
    start = polygon
    end = np.roll(polygon, -1, axis=0)
    vector = end - start

    def side(points):
        difference = points[None, :, :] - start[:, None, :]
        return vector[:, None, 0] * difference[:, :, 1] - vector[:, None, 1] * difference[:, :, 0]

    straddling = (side(start) * side(end)) < 0
    return bool(np.any(straddling & straddling.T))


def domain(name):
    if name in ("star", "kite"):
        return (Curve(name),)
    if name != "cluster":
        raise ValueError(f"Unknown scattering geometry: {name}")
    star = Curve("star", .56, (-.074, .035))
    boundary = cKDTree(star(periodic_grid(8192)))
    circles = []
    for angle, radius in ((.13, .06), (4.0, .10)):
        direction = radial_units(np.array([angle]))[0]

        def clearance(distance):
            return boundary.query(star.center + distance * direction)[0] - radius - .0175

        distance = brentq(clearance, .19, .47)
        circles.append(Curve("circle", radius, tuple(star.center + distance * direction)))
    return (star, *circles)


def validate_domain(curves):
    outlines = [curve(periodic_grid(1024)) for curve in curves]
    max_radius = max(np.max(np.linalg.norm(p, axis=1)) for p in outlines)
    if max_radius >= .45 or any(segment_crossing(p) for p in outlines):
        raise ValueError("The obstacle curves are invalid or outside the required radius")
    minimum_gap = None
    paths = [Path(np.vstack((p, p[0]))) for p in outlines]
    for i, p in enumerate(outlines):
        for j, q in enumerate(outlines[:i]):
            if paths[j].contains_points(p).any() or paths[i].contains_points(q).any():
                raise ValueError("Overlapping obstacles")
            gap = float(cKDTree(q).query(p)[0].min())
            minimum_gap = gap if minimum_gap is None else min(gap, minimum_gap)
    if minimum_gap is not None and not .015 <= minimum_gap <= .020:
        raise ValueError(f"The minimum gap {minimum_gap:g} misses the benchmark interval")
    return {"maximum_obstacle_radius": float(max_radius), "minimum_gap": minimum_gap}


def simple_radial_polygon(points, center):
    """Certify disjoint angular sectors for a polygon winding once around its pole."""
    if len(points) < 3:
        return False
    xy = points - center
    if not np.all(np.any(xy != 0, axis=1)):
        return False
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    steps = np.mod(np.roll(angle, -1) - angle, TAU)
    return bool(np.all((steps > 0.) & (steps < np.pi)) and abs(steps.sum() - TAU) < 1e-12)


def source_layer(curve, theta, fraction, *, analytic_checks=False):
    xy, derivative, second = curve.jet(theta)
    speed = np.linalg.norm(derivative, axis=1)
    inward = np.column_stack((-derivative[:, 1], derivative[:, 0])) / speed[:, None]
    bend = (derivative[:, 0] * second[:, 1] - derivative[:, 1] * second[:, 0]) / speed**3
    scale = curve.scale * ({"star": .22, "kite": .19}.get(curve.shape, 1.0))
    length = np.minimum(fraction * scale, .48 / np.maximum(bend, 1e-14))
    if analytic_checks:
        contains = curve.contains
    else:
        outline = curve(periodic_grid(4096))
        contains = Path(np.vstack((outline, outline[0]))).contains_points
    for _ in range(9):
        ring = xy + length[:, None] * inward
        if contains(ring).all():
            if analytic_checks and simple_radial_polygon(ring, curve.center):
                return ring
            if not segment_crossing(ring):
                return ring
        length *= .72
    raise ValueError("Unable to construct a simple inward source ring")


def sample_bank(curves, per_layer, seed, *, angular_clusters=1, depths=(.035, .15, .32), arc_fraction=0.,
                gap_bias=0., gap_depth=0., analytic_checks=False):
    rng = np.random.default_rng(seed)
    centers, theta, obstacle, layers = [], [], [], []
    gap_aware = len(curves) > 1 and bool(gap_bias or gap_depth)
    if gap_aware:
        boundary_trees = [cKDTree(curve(periodic_grid(2048))) for curve in curves]
    for i, curve in enumerate(curves):
        if arc_fraction or gap_aware:
            parameter = np.linspace(0., TAU, 4097)
            outline, tangent, _ = curve.jet(parameter)
            speed = np.linalg.norm(tangent, axis=1)
            if gap_aware:
                clearance = np.min([tree.query(outline)[0] for j, tree in enumerate(boundary_trees) if j != i], axis=0)
                gap_proximity = np.exp(-clearance / .035)
                density = ((1 - arc_fraction) + arc_fraction * speed / speed.mean()) * (1. + gap_bias * gap_proximity)
                cumulative = np.r_[0., np.cumsum(.5 * (density[:-1] + density[1:]))]
                cumulative *= TAU / cumulative[-1]
            else:
                length = np.r_[0., np.cumsum(.5 * (speed[:-1] + speed[1:]))]
                cumulative = (1 - arc_fraction) * parameter + arc_fraction * TAU * length / length[-1]
        for layer, depth in enumerate(depths):
            angles = periodic_grid(per_layer if angular_clusters == 1 else per_layer // 2, rng.uniform(.05, .95))
            if arc_fraction or gap_aware:
                angles = np.interp(angles, cumulative, parameter)
            if angular_clusters > 1:
                copies = per_layer - len(angles)
                anchors = rng.choice(len(angles), size=copies // (angular_clusters - 1) + 1, replace=False)
                separation = rng.uniform(1.5e-8, 2.5e-8) * np.arange(1, angular_clusters)
                nearby = (angles[anchors, None] + separation).ravel()[:copies]
                angles = np.sort(np.r_[angles, nearby])
            fraction = depth
            if gap_aware and gap_depth:
                fraction = depth * (1. + gap_depth * np.interp(angles, parameter, gap_proximity))
            centers.append(source_layer(curve, angles, fraction, analytic_checks=analytic_checks))
            theta.extend(angles)
            obstacle.extend([i] * per_layer)
            layers.extend([layer] * per_layer)
    return np.vstack(centers), np.asarray(theta), np.asarray(obstacle), np.asarray(layers)


def independent_domain_points(curves, seed=2027, power=13):
    radii = qmc.Sobol(2, scramble=True, seed=seed).random_base2(power)
    points = RADIUS * np.sqrt(radii[:, :1]) * radial_units(TAU * radii[:, 1])
    keep = np.ones(len(points), dtype=bool)
    for curve in curves:
        contour = curve(periodic_grid(4096))
        # Keep an explicit clearance so the evaluation points belong to both
        # exact and curved-mesh domains at the configured reference levels.
        path = Path(np.vstack((contour, contour[0])))
        keep &= ~path.contains_points(points, radius=.0004)
    points = points[keep]
    return points, np.ones(len(points), dtype=np.float64) / len(points)
