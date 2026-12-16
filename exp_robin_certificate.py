"""Rellich--Morawetz indicator with explicit Fourier-aliasing bounds."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import jv, jvp

from exp5_impedance_ellipse import AXES, OUTER_RADIUS, ellipse_boundary, on_boundary, polar_geometry
from exp6_impedance_trilobe import LOBING, MEAN_RADIUS, trilobe_boundary
from exp_robin_scatter import ImpedanceSources, JointImpedanceDictionary, fft_weights, polar_derivatives, run


def radial_bounds(geometry, strip):
    if geometry == "ellipse":
        a, b = AXES
        mean = (a**-2 + b**-2) / 2.
        fluctuation = abs(a**-2 - b**-2) / 2.
        lower = mean - fluctuation * np.cosh(2. * strip)
        slope = fluctuation * np.cosh(2. * strip) * lower**-1.5
        second = 2. * fluctuation * np.cosh(2. * strip) * lower**-1.5 + 3. * fluctuation**2 * np.cosh(2. * strip)**2 * lower**-2.5
        return b, lower**-0.5, slope, second
    radius, lobing, harmonics = (.22, .38, 5) if geometry == "star" else (MEAN_RADIUS, LOBING, 3)
    upper = lobing * np.cosh(harmonics * strip)
    return (radius * (1. - lobing), radius * (1. + upper),
            harmonics * radius * upper, harmonics**2 * radius * upper)


def lifting_constants(k, geometry, *, legacy=False):
    r0, r1, b1, b2 = radial_bounds(geometry, 0.)
    h = OUTER_RADIUS - r1
    beta = b1 / h
    jacobian_factor = np.sqrt(OUTER_RADIUS * (OUTER_RADIUS - r0) / 2.)
    # Fourier lift (1-s)^3 exp(-sqrt(1+m^2)s). The legacy constants
    # are kept for a paired audit of the earlier cutoff (1-2s)_+^3.
    first, second = (7., 37.) if legacy else (4., 13.)
    gx = first / h + (1. + first * beta) / r0
    lu = second / h**2 + first / (h * r0)
    lu += (1. + 2. * first * beta + second * beta**2 + first * (b2 / h + 2. * beta**2)) / r0**2
    physical = jacobian_factor * (k + gx)
    forcing = jacobian_factor * (k**2 + lu)
    lam = 3. * OUTER_RADIUS + 1. / k
    return physical + 2. * np.hypot(lam, OUTER_RADIUS) * forcing, 2. * np.sqrt(lam)


def hankel_bounds(z_low, z_high):
    log_bound = max(abs(np.log(z_low / 2.)), abs(np.log(z_high / 2.))) + np.pi / 2. + 1.
    fact = np.exp(z_high)
    h0 = fact * (1. + 2. / np.pi * (log_bound + z_high / 2.))
    h1 = fact * (1. + 2. / np.pi * (1. / z_low + log_bound + z_high / 2.))
    return h0, h1


def trace_envelopes(model, geometry, boundary, coeff, centers, data_coeff, data_centers, trial):
    radius = OUTER_RADIUS
    if trial is None:
        basis = model.modes
        inner_wave = basis.source_coefficients(centers) @ coeff
    else:
        basis = trial.regular
        source = np.isnan(centers[:, 2])
        inner_wave = np.zeros(len(basis.modes), dtype=complex)
        start = trial.order - trial.cutoff
        inner_wave[start:-start] = trial.sources.modes.source_coefficients(centers[source, :2]) @ coeff[source]
        inner_wave[centers[~source, 2].astype(int) + trial.order] += coeff[~source]
        centers, coeff = centers[source, :2], coeff[source]
    start = (len(basis.modes) - len(model.modes.modes)) // 2
    inner_wave[start:start + len(model.modes.modes)] -= model.modes.source_coefficients(data_centers) @ data_coeff
    x0 = np.vstack((centers, data_centers))
    c = np.r_[coeff, -data_coeff]
    rho = np.max(np.linalg.norm(x0, axis=1))
    n = 2048
    _, x, y, _ = on_boundary(n, False, radial_boundary=boundary)
    real_distance = np.hypot(x[:, None] - x0[:, 0], y[:, None] - x0[:, 1])
    _, mx0, slope0, _ = radial_bounds(geometry, 0.)
    lower = np.min(real_distance) - (mx0 + slope0) * np.pi / n
    if lower <= 0.:
        raise ValueError("The trace clearance estimate could not be made positive")
    nominal = 0.12
    _, mx, slope, _ = radial_bounds(geometry, nominal)
    bound = np.exp(nominal) * (mx + slope)
    inner_strip = min(nominal, lower / (3. * bound))
    inner_h, _ = hankel_bounds(model.k * (lower - bound * inner_strip),
                               model.k * (mx0 + rho + bound * inner_strip))
    amps = abs(inner_wave)
    m = basis.modes
    inner_max = np.linalg.norm(c, 1) * inner_h
    inner_max += np.sum(amps * np.exp(inner_strip * (abs(m) + slope * model.k)))

    clear = radius - rho
    outer_strip = min(nominal, clear / (3. * radius * np.exp(nominal)))
    deviation = radius * np.exp(nominal) * outer_strip
    outside_h, outside_d = hankel_bounds(model.k * (clear - deviation), model.k * (radius + rho + deviation))
    derivative = (radius + rho * np.cosh(outer_strip)) / (clear - deviation)
    outer_max = model.k * np.linalg.norm(c, 1) * (outside_h + derivative * outside_d)
    z = model.k * radius
    outer_coeff = model.k * (jvp(m, z) - 1j * jv(m, z)) * inner_wave
    outer_max += np.sum(abs(outer_coeff) * np.exp(outer_strip * abs(m)))
    return ((inner_strip, float(inner_max)), (outer_strip, float(outer_max)))


def aliasing_bound(n, norm_order, strip, maximum):
    j = n // 2
    q = np.exp(-strip)
    p = -np.expm1(-strip)
    factor = 1. / p + 2. * q / (j * p**2) + q * (1. + q) / (j**2 * p**3)
    return 4. * np.sqrt(2. * np.pi) * maximum * (1. + j**2)**(norm_order / 2.) * np.exp(-strip * j) * factor


def certificate(model, geometry, boundary, coeff, centers, exact_coeff, exact_centers, bound_target, trial=None,
                *, legacy_lift=False):
    envelopes = trace_envelopes(model, geometry, boundary, coeff, centers, exact_coeff, exact_centers, trial)
    factors = lifting_constants(model.k, geometry, legacy=legacy_lift)
    basis = model.modes if trial is None else trial.regular
    fields = model.fields if trial is None else trial.fields
    norms, tails, samplings = [], [], []
    for i, (order, (strip, majorant), factor) in enumerate(zip((1.5, 0.), envelopes, factors)):
        n = 256
        tail = aliasing_bound(n, order, strip, majorant)
        while factor * tail > bound_target / 30. and n < 131072:
            n *= 2
            tail = aliasing_bound(n, order, strip, majorant)
        theta, x, y, _ = on_boundary(n, i == 1, radial_boundary=boundary)
        sampled = np.empty(n, dtype=complex)
        for start in range(0, n, 2048):
            ids = slice(start, min(n, start + 2048))
            xi, yi = x[ids], y[ids]
            if trial is None and i == 0:
                reg = model.modes.evaluate(xi, yi)
                sampled[ids] = (model.traces(xi, yi, centers, reg) @ coeff
                                - model.traces(xi, yi, exact_centers, reg) @ exact_coeff)
                continue
            phi = basis.evaluate(xi, yi, gradient=True)
            estimate = fields(xi, yi, centers, coeff, phi)
            shift = (len(basis.modes) - len(model.modes.modes)) // 2
            reference_basis = tuple(value[:, shift:shift + len(model.modes.modes)] for value in phi)
            exact = model.fields(xi, yi, exact_centers, exact_coeff, reference_basis)
            if i == 0:
                sampled[ids] = estimate[0] - exact[0]
            else:
                error = tuple(a - b for a, b in zip(estimate, exact))
                v, derivative, _ = polar_derivatives(error, theta[ids])
                sampled[ids] = np.sqrt(OUTER_RADIUS) * (derivative - 1j * model.k * v)
        if i == 0:
            norm = np.linalg.norm(np.fft.fft(sampled, norm="ortho") * fft_weights(n))
        else:
            norm = np.linalg.norm(sampled) * np.sqrt(2. * np.pi / n)
            tail *= np.sqrt(OUTER_RADIUS)
        norms.append(float(norm))
        tails.append(float(tail))
        samplings.append(n)
    eta = sum(f * (a + b) for f, a, b in zip(factors, norms, tails))
    return {"eta": float(eta), "norms": norms, "aliasing_bounds": tails, "samples": samplings,
            "analytic_strips": [float(a) for a, _ in envelopes], "stability_factors": factors}


def audit(name, geometry, k, budgets, target, joint=False):
    centers = np.array([[0.029, -0.077], [-0.072, 0.027], [0.071, 0.077]])
    coeff = np.array([0.31 + 0.2j, -0.43j, 0.52])
    model = ImpedanceSources(k, int(np.ceil(k * OUTER_RADIUS)) + 24)
    trial = None
    if joint:
        trial = JointImpedanceDictionary(k, int(0.44 * k * OUTER_RADIUS), int(np.ceil(k * OUTER_RADIUS)) + 30)
    t, angle = np.meshgrid((np.arange(18) + 0.321) / 18, (np.arange(140) + 0.391) * 2 * np.pi / 140)
    t, angle = t.ravel(), angle.ravel()
    r, rt, _ = polar_geometry(t, angle, geometry)
    x, y = r * np.cos(angle), r * np.sin(angle)
    exact = model.fields(x, y, centers, coeff, model.modes.evaluate(x, y, gradient=True))
    truth = polar_derivatives(exact, angle)
    weights = r * rt * (2. * np.pi / len(r))
    truth_norm = np.sqrt(sum(np.dot(weights, abs(v)**2) * (k**2 if j == 0 else 1.)
                             for j, v in enumerate(truth)))

    def boundary_data(x, y):
        return model.traces(x, y, centers, model.modes.evaluate(x, y)) @ coeff

    def stop(trial_centers, trial_coeff):
        return certificate(model, name, geometry, trial_coeff, trial_centers, coeff, centers, target, trial)

    row = run(k, geometry, 0., (angle, r, weights, truth), boundary_data, 71, budgets,
              "joint_partial" if joint else "adaptive_robin", novelty=1e-8 if joint else 1e-5,
              error_indicator=stop, certified_tolerance=target)
    for data in row["history"]:
        e = data["rel_hk1"] * truth_norm
        data["absolute_error"] = float(e)
        data["effectivity"] = float(data["eta"] / e)
    return {"geometry": name, "k": k, "tolerance": target, "history": row["history"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tol", type=float, default=0.05)
    parser.add_argument("--k", type=int, default=60)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = []
    for name, boundary in (("ellipse", ellipse_boundary), ("trilobe", trilobe_boundary)):
        started = perf_counter()
        budgets = (64, 88, 120, 168, 224, 280) if args.joint else (24, 56, 88, 120, 168)
        item = audit(name, boundary, args.k, budgets, args.tol, args.joint)
        print(name, [row["effectivity"] for row in item["history"]], perf_counter() - started, flush=True)
        data.append(item)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
