"""Independent four-peak Poisson benchmark and compact partition-of-unity features."""

import numpy as np
from scipy.stats import qmc

from se_rfm.poisson3d import gaussian_operators, sine_window


LEVELS = ((21952, 512), (54872, 1024), (97336, 2496))
CENTERS = np.array([[.29, .62, .37], [.72, .28, .66], [.77, .74, .25], [.33, .25, .76]])
WIDTHS = np.array([.04, .055, .075, .11])
AMPLITUDES = np.array([1.20, -.87, .73, -.54])


def points(n, seed):
    return qmc.Sobol(3, scramble=True, seed=seed).random_base2((n - 1).bit_length())[:n]


def rhs(x):
    window, _ = sine_window(x)
    return (1.5 * np.pi**2) * window + gaussian_operators(x, CENTERS, WIDTHS) @ AMPLITUDES


def exact(x):
    window, grad = sine_window(x)
    v, dv = gaussian_operators(x, CENTERS, WIDTHS, gradient=True)
    return .5 * window + v @ AMPLITUDES, .5 * np.column_stack(grad) + np.column_stack([g @ AMPLITUDES for g in dv])


def patches(subdivisions):
    axis = (np.arange(subdivisions) + .5) / subdivisions
    centers = np.column_stack([x.ravel() for x in np.meshgrid(axis, axis, axis, indexing="ij")])
    return centers, .84 / subdivisions


def patch_windows(x, centers, half_width):
    relative = (x[:, None, :] - centers) / half_width
    support = np.maximum(0., 1. - relative**2)
    bump = support**4
    slope = -8. * relative * support**3 / half_width
    curve = (48. * relative**2 * support**2 - 8. * support**3) / half_width**2
    numerator = np.prod(bump, axis=2)
    dn = np.empty((*numerator.shape, 3))
    lap = np.zeros_like(numerator)
    for d in range(3):
        others = bump[:, :, (d + 1) % 3] * bump[:, :, (d + 2) % 3]
        dn[:, :, d] = slope[:, :, d] * others
        lap += curve[:, :, d] * others
    denominator = numerator.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0.):
        raise ValueError("Partition of unity does not cover the sample")
    value = numerator / denominator
    derivative = (dn - value[:, :, None] * dn.sum(axis=1, keepdims=True)) / denominator[:, :, None]
    laplace = (lap - value * lap.sum(axis=1, keepdims=True)
               - 2. * np.sum(derivative * dn.sum(axis=1, keepdims=True), axis=2)) / denominator
    return value, derivative, laplace


def design(x, atoms, patch_data=None, *, gradient=False):
    centers, widths, local = atoms
    if patch_data is None:
        return gaussian_operators(x, centers, widths, gradient=gradient)
    w, dw, lw = patch_data
    entries = gaussian_operators(x, centers, widths, gradient=True, include_forcing=not gradient)
    value, derivative = entries[:2]
    weight, weight_g = w[:, local], dw[:, local]
    global_columns = np.isinf(widths)
    weight[:, global_columns] = 1.
    weight_g[:, global_columns] = 0.
    if gradient:
        return weight * value, tuple(weight * d + weight_g[:, :, j] * value for j, d in enumerate(derivative))
    weight_laplace = lw[:, local]
    weight_laplace[:, global_columns] = 0.
    return (weight * entries[2] - weight_laplace * value
            - 2. * sum(d * weight_g[:, :, j] for j, d in enumerate(derivative)))
