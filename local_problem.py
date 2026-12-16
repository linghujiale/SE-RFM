"""Smooth four-to-one inclusion with three off-center manufactured peaks."""

import numpy as np

from exp_rev2_helmholtz import square_grid, window
from .wave_rfm import patch_factors


def material(points):
    scaled = (points-np.array([.61, .66]))/np.array([.075, .15])
    inclusion = 3*np.exp(-.5*np.sum(scaled**2, axis=1))
    gradient = -inclusion[:, None]*scaled/np.array([.075, .15])
    return 1.+inclusion, gradient


def windowed(points, phi, dx, dy, lap):
    w, wx, wy = (v[:, None] for v in window(*points.T))
    return (w*phi, wx*phi+w*dx, wy*phi+w*dy,
            w*(lap-2*np.pi**2*phi)+2*(wx*dx+wy*dy))


def gaussian(points, atoms, patches=None):
    displacement = points[:, None, :]-atoms[None, :, :2]
    inv_variance = 1/atoms[:, 2]**2
    slope = -displacement*inv_variance[None, :, None]
    v = np.exp(-.5*np.sum(displacement**2, axis=2)*inv_variance)
    dx, dy = (v*dw for dw in slope.transpose(2, 0, 1))
    lap = (np.sum(slope**2, axis=2)-2*inv_variance)*v
    if patches is not None:
        weight, prime, second = patch_factors(points)
        ix, iy = patches.T
        x, y = weight[:, 0, ix], weight[:, 1, iy]
        xp, yp = prime[:, 0, ix], prime[:, 1, iy]
        pp = x*y
        lap = pp*lap+2*(xp*y*dx+x*yp*dy)+(second[:, 0, ix]*y+x*second[:, 1, iy])*v
        dx, dy = pp*dx+xp*y*v, pp*dy+x*yp*v
        v = pp*v
    return windowed(points, v, dx, dy, lap)


def apply_operator(data, dx, dy, lap):
    a, grad = data
    return -(a[:, None]*lap+grad[:, :1]*dx+grad[:, 1:]*dy)


def exact(points):
    atoms = np.array([[0., 0., np.inf], [.233, .713, .023], [.731, .323, .039], [.474, .551, .061]])
    amplitudes = np.array([.5, .9, -.82, .61])
    value, dx, dy, lap = gaussian(points, atoms)
    load = apply_operator(material(points), dx, dy, lap) @ amplitudes
    return value @ amplitudes, np.column_stack((dx @ amplitudes, dy @ amplitudes)), load


def rhs(points):
    return exact(points)[2]


def evaluation_grid():
    return square_grid(151, .293)
