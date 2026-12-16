"""Shared measurements for the new CiCP numerical experiments."""

from contextlib import contextmanager
import hashlib
import platform
from time import perf_counter

import numpy as np


SEEDS = (11, 23, 37, 71, 91)
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
PHASES = ("assemble", "select", "solve")


class FitClock:
    def __init__(self):
        self.elapsed = dict.fromkeys(PHASES, 0.0)

    @contextmanager
    def measure(self, phase):
        start = perf_counter()
        try:
            yield
        finally:
            self.elapsed[phase] += perf_counter() - start

    def report(self):
        return {"time_total_s": sum(self.elapsed.values()),
                **{f"time_{phase}_s": self.elapsed[phase] for phase in PHASES}}


def peak_rss_mib():
    system = platform.system()
    if system != "Windows":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1048576 if system == "Darwin" else 1024)

    from ctypes import POINTER, Structure, byref, sizeof, windll
    from ctypes.wintypes import DWORD, HANDLE
    from ctypes import c_size_t

    class MemoryCounters(Structure):
        _fields_ = [("size", DWORD), ("faults", DWORD)] + [
            (field, c_size_t) for field in ("peak", "rss", "peak_paged", "paged", "peak_nonpaged",
                                           "nonpaged", "pagefile", "peak_pagefile")]

    windll.kernel32.GetCurrentProcess.restype = HANDLE
    get_info = windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [HANDLE, POINTER(MemoryCounters), DWORD]
    counters = MemoryCounters()
    counters.size = sizeof(counters)
    if not get_info(windll.kernel32.GetCurrentProcess(), byref(counters), counters.size):
        raise OSError("GetProcessMemoryInfo failed")
    return counters.peak / 1048576


def spectrum_metrics(singular_values, shape):
    values = np.asarray(singular_values, dtype=np.float64)
    cutoff = np.finfo(np.float64).eps * max(shape) * values[0]
    return {"eff_rank": int(np.count_nonzero(values > cutoff)),
            "cond2": float(values[0] / values[-1]) if values[-1] > 0 else None,
            "rank_cutoff": float(cutoff)}


def field_errors(value, gradient, reference, reference_gradient, weights, *, k=None):
    error_sq = weights @ abs(value - reference)**2
    reference_sq = weights @ abs(reference)**2
    gradient_error_sq = weights @ np.sum(abs(gradient - reference_gradient)**2, axis=-1)
    gradient_reference_sq = weights @ np.sum(abs(reference_gradient)**2, axis=-1)
    scale = 1.0 if k is None else k**2
    derivative_norm = "rel_h1" if k is None else "rel_hk1"
    return {"rel_l2": float(np.sqrt(error_sq / reference_sq)), derivative_norm: float(np.sqrt(
        (scale * error_sq + gradient_error_sq) / (scale * reference_sq + gradient_reference_sq)))}


def point_evidence(fit, probe, evaluation):
    points = [np.ascontiguousarray(p, dtype=np.float64) for p in (fit, probe, evaluation)]
    rows = [p.view(np.dtype((np.void, p.dtype.itemsize * p.shape[1]))).ravel() for p in points]
    for a, b in ((0, 2), (1, 2)):
        if np.intersect1d(rows[a], rows[b]).size:
            raise ValueError("Evaluation points intersect fitting or marking points")
    return {label: {"size": len(p), "sha256_float64": hashlib.sha256(p.tobytes()).hexdigest()}
            for label, p in zip(("fit_grid", "probe_grid", "evaluation_grid"), points)}
