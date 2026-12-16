"""Single-threaded fused assembly for real, sine-windowed Gaussian Poisson columns."""

from math import exp, pi, sqrt

import numpy as np
from numba import njit


@njit(cache=True)
def assemble_columns(points, centers, widths, window, gradient, scale, output):
    norms = np.empty(len(centers))
    for j in range(len(centers)):
        cx, cy, cz = centers[j]
        inverse = widths[j]**-2
        squared = 0.
        for i in range(len(points)):
            dx = points[i, 0] - cx
            dy = points[i, 1] - cy
            dz = points[i, 2] - cz
            distance = dx**2 + dy**2 + dz**2
            laplace = window[i] * (distance * inverse**2 - 3. * inverse - 3. * pi**2)
            laplace -= 2. * inverse * (gradient[i, 0] * dx + gradient[i, 1] * dy + gradient[i, 2] * dz)
            value = -exp(-.5 * distance * inverse) * laplace / scale
            output[i, j] = value
            squared += value * value
        norm = sqrt(squared)
        norms[j] = norm
        if norm != 0.:
            for i in range(len(points)):
                output[i, j] /= norm
    return norms


if __name__ == "__main__":
    grid = np.full((12,3),.25)
    centers = np.full((3,3),.45)
    widths = np.full(3,.2)
    result = np.empty((len(grid),len(centers)),order="F")
    assemble_columns(grid,centers,widths,np.ones(len(grid)),np.ones_like(grid),1.,result)
