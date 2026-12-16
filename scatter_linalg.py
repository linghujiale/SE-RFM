"""BLAS updates for exact orthogonal scoring on complex scattering shortlists."""

import numpy as np
from scipy.linalg.blas import zgemm, zgemv, zgerc

from se_rfm.solvers import BatchOrthogonalSelector


class ScatteringOrthogonalSelector(BatchOrthogonalSelector):
    """Reuse each shortlist projection and update it in column-major storage."""

    def select(self, columns, count, *, correlation_floor=0.):
        solver = self.solver
        scales = np.linalg.norm(columns, axis=0)
        available = np.isfinite(scales) & (scales > 0.)
        normalized = np.zeros(columns.shape, dtype=np.complex128, order="F")
        normalized[:, available] = columns[:, available] / scales[available]
        projected = normalized.copy(order="F")
        basis = solver.q[:, :solver.size]
        if basis.shape[1]:
            for _ in range(2):
                projection = zgemm(1., basis, projected, trans_a=2)
                projected = zgemm(-1., basis, projection, beta=1., c=projected, overwrite_c=1)

        accepted = []
        roundoff_floor = np.finfo(float).eps * np.linalg.norm(solver.rhs)
        while len(accepted) < count and solver.size < solver.q.shape[1]:
            norms = np.linalg.norm(projected, axis=0)
            correlations = abs(zgemv(1., projected, solver.residual, trans=2))
            eligible = available & (norms >= solver.novelty) & (correlations >= correlation_floor)
            ids = np.flatnonzero(eligible)
            if not len(ids):
                break
            scores = correlations[ids] / norms[ids]
            best = scores.argmax()
            if scores[best] <= roundoff_floor:
                break
            index = ids[best]
            available[index] = False

            size = solver.size
            basis = solver.q[:, :size]
            vector = normalized[:, index].copy()
            if size:
                projection = zgemv(1., basis, vector, trans=2)
                vector = zgemv(-1., basis, projection, beta=1., y=vector, overwrite_y=1)
                correction = zgemv(1., basis, vector, trans=2)
                vector = zgemv(-1., basis, correction, beta=1., y=vector, overwrite_y=1)
                solver.r[:size, size] = projection + correction
            diagonal = np.linalg.norm(vector)
            if diagonal < solver.novelty:
                continue
            unit = vector / diagonal
            coefficient = np.vdot(unit, solver.residual)
            solver.q[:, size] = unit
            solver.r[size, size] = diagonal
            solver.projected_rhs[size] = np.vdot(unit, solver.rhs)
            solver.scales[size] = scales[index]
            solver.residual -= unit * coefficient
            solver.size += 1
            for _ in range(2):
                projection = zgemv(1., projected, unit, trans=2)
                projected = zgerc(-1., unit, projection, a=projected, overwrite_a=1)
            accepted.append((int(index), float(abs(coefficient)**2), float(diagonal)))
        return accepted


class RankOneScatteringSelector(BatchOrthogonalSelector):
    """Batched projections with rank-one updates of columns and scalar scores."""

    def select(self, columns, count, *, correlation_floor=0.):
        solver = self.solver
        scales = np.linalg.norm(columns, axis=0)
        available = np.isfinite(scales) & (scales > 0.)
        normalized = np.asarray(columns / np.where(available, scales, 1.), order="F")
        projected = normalized.copy(order="F")
        basis = solver.q[:, :solver.size]
        if basis.shape[1]:
            projection = zgemm(1., basis, projected, trans_a=2)
            projected = zgemm(-1., basis, projection, beta=1., c=projected, overwrite_c=1)
            near = np.flatnonzero(np.linalg.norm(projected, axis=0) < max(24*solver.novelty,1.e-5))
            if len(near):
                edge = projected[:, near]
                correction = zgemm(1., basis, edge, trans_a=2)
                projected[:, near] = zgemm(-1., basis, correction, beta=1., c=edge, overwrite_c=1)
        squared = np.linalg.norm(projected, axis=0)**2
        correlation = zgemv(1., projected, solver.residual, trans=2)
        accepted = []
        floor = np.finfo(float).eps*np.linalg.norm(solver.rhs)
        tau2 = solver.novelty**2
        while len(accepted) < count and solver.size < solver.q.shape[1]:
            ids = np.flatnonzero(available & (squared >= tau2) & (abs(correlation) >= correlation_floor))
            if not len(ids):
                break
            j = ids[np.argmax(abs(correlation[ids])**2 / squared[ids])]
            if abs(correlation[j]) <= floor*np.sqrt(squared[j]):
                break
            available[j] = False
            size = solver.size
            basis = solver.q[:, :size]
            vector = normalized[:, j].copy()
            if size:
                projection = zgemv(1., basis, vector, trans=2)
                vector = zgemv(-1., basis, projection, beta=1., y=vector, overwrite_y=1)
                correction = zgemv(1., basis, vector, trans=2)
                vector = zgemv(-1., basis, correction, beta=1., y=vector, overwrite_y=1)
                solver.r[:size, size] = projection + correction
            diagonal = np.linalg.norm(vector)
            if diagonal < solver.novelty:
                continue
            unit = vector / diagonal
            coef = np.vdot(unit, solver.residual)
            solver.q[:, size] = unit
            solver.r[size, size] = diagonal
            solver.projected_rhs[size] = np.vdot(unit, solver.rhs)
            solver.scales[size] = scales[j]
            solver.residual -= unit*coef
            solver.size += 1
            coupling = zgemv(1., projected, unit, trans=2)
            projected = zgerc(-1., unit, coupling, a=projected, overwrite_a=1)
            updated = squared-abs(coupling)**2
            correlation -= coupling*coef
            # Recover scores directly when subtracting nearly equal energies.
            cancellation = np.flatnonzero(available & ((updated < .04*squared) | (updated < 16*tau2)))
            if len(cancellation):
                corrected = projected[:, cancellation]
                updated[cancellation] = np.linalg.norm(corrected, axis=0)**2
                correlation[cancellation] = corrected.conj().T @ solver.residual
                available[cancellation] &= updated[cancellation] >= tau2*(1.-1e-7)
            squared = updated
            accepted.append((int(j), float(abs(coef)**2), float(diagonal)))
        return accepted
