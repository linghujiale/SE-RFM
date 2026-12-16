"""Manufactured layered-index problem and one common independent test grid."""

import numpy as np
from numpy.polynomial.legendre import leggauss

from exp_rev2_helmholtz import index, square_grid, window


WAVENUMBERS = (40, 80, 120, 160, 200)
SEEDS = (11, 23, 37, 71, 91)
REFERENCE_COMPONENTS = ((.24, .43, 1., .35, .35, .60, 8.),
                        (-.33, -.72, 0., .70, .70, .35, 6.))
REFERENCE_NODES, REFERENCE_WEIGHTS = leggauss(72)


def index_derivative(x):
    return -1.4*np.pi*np.sin(2*np.pi*x)*(1+.35*np.cos(2*np.pi*x))


def phase_profile(x, beta, k, nodes, weights):
    sample = x[..., None] * (1+nodes) / 2
    integral = x / 2 * (np.sqrt(index(sample)-beta*beta) @ weights)
    slope = np.sqrt(index(x)-beta*beta)
    return k*integral, k*slope, k*index_derivative(x)/(2*slope)


def exact(x, y, k):
    w, wx, wy = window(x, y)
    unique, inverse = np.unique(x, return_inverse=True)
    value, dx, dy, load = (np.zeros_like(w) for _ in range(4))
    for beta, shift, base, amplitude, cx, cy, alpha in REFERENCE_COMPONENTS:
        phase_x, px, pxx = phase_profile(unique, beta, k, REFERENCE_NODES, REFERENCE_WEIGHTS)
        phase_x, px, pxx = (t[inverse].reshape(x.shape) for t in (phase_x, px, pxx))
        py = k*beta
        c, s = np.cos(phase_x+py*y+shift), np.sin(phase_x+py*y+shift)
        xx, yy = x-cx, y-cy
        radius2 = xx*xx+yy*yy
        gaussian = amplitude*np.exp(-alpha*radius2)
        env = base+gaussian
        ex, ey = -2*alpha*xx*gaussian, -2*alpha*yy*gaussian
        lap = (4*alpha**2*radius2-4*alpha)*gaussian
        v, vx, vy = w*env, wx*env+w*ex, wy*env+w*ey
        lap = w*(lap-2*np.pi**2*env)+2*(wx*ex+wy*ey)
        value += v*c
        dx += vx*c-v*px*s
        dy += vy*c-v*py*s
        load += lap*c-(2*(vx*px+vy*py)+v*pxx)*s
    return value, np.stack((dx, dy), axis=-1), load


def evaluation_grid(k):
    return square_grid(max(181, 2*k + 1), 0.297)


def errors(pred, gradient, truth, truth_gradient, k):
    value_defect = np.linalg.norm(pred - truth)
    energy_defect = np.hypot(np.linalg.norm(gradient - truth_gradient), k * value_defect)
    value_norm = np.linalg.norm(truth)
    energy_norm = np.hypot(np.linalg.norm(truth_gradient), k * value_norm)
    return dict(rel_l2=float(value_defect / value_norm), rel_hk1=float(energy_defect / energy_norm))
