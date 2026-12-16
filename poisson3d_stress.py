"""Prepare a separately labeled ill-conditioned trajectory of physical Gaussian columns."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import qr

from .bench import SEEDS
from .poisson3d_problem import design, points
from .poisson3d_rfm import subset


def column(sample, center, width):
    data = design(sample, (center[None, :], np.array([width]), np.zeros(1, dtype=int)))[:, 0]
    return data / np.linalg.norm(data)


def spectral_peak(triangular):
    vector = np.random.default_rng(907).standard_normal(triangular.shape[1])
    vector /= np.linalg.norm(vector)
    for _ in range(22):
        image = triangular.T @ (triangular @ vector)
        vector = image / np.linalg.norm(image)
    return np.linalg.norm(triangular @ vector)


def construct(source, output, target_condition):
    with np.load(source) as raw:
        centers = raw["centers"].copy()
        widths = raw["widths"].copy()
        checkpoints = raw["checkpoints"].copy()
        seed = int(raw["seed"])
        n = int(raw["rows"])
    m = len(widths)
    rng = np.random.default_rng(seed + 7378)
    sample = points(n, seed)[rng.choice(n, min(n, 3 * m + 64), replace=False)]
    full = np.empty((len(sample), m - 1), order="F")
    atoms = centers, widths, np.zeros(m, dtype=int)
    for i in range(0, m - 1, 32):
        j = min(m - 1, i + 32)
        block = design(sample, subset(atoms, slice(i, j)))
        full[:, i:j] = block / np.linalg.norm(block, axis=0)
    basis, triangular = qr(full, mode="economic", check_finite=False, overwrite_a=True)
    peak = spectral_peak(triangular)

    def residual(vector):
        first = vector - basis @ (basis.T @ vector)
        return first - basis @ (basis.T @ first)

    derivatives = []
    for index in np.unique(np.linspace(1, m - 2, min(18, m - 2), dtype=int)):
        for axis, unit in enumerate(np.eye(3)):
            delta = unit * widths[index] * 1e-4
            if not np.all((centers[index] + delta < 1.) & (centers[index] - delta > 0.)):
                continue
            derivative = (column(sample, centers[index] + delta, widths[index])
                          - column(sample, centers[index] - delta, widths[index])) / 2e-4
            derivatives.append((np.linalg.norm(residual(derivative)), int(index), axis))
    gain, index, axis = max(derivatives)
    step = np.sqrt(2.) * peak / (target_condition * gain)
    if not 1e-14 <= step <= 2e-5:
        raise ValueError(f"Cannot construct an accurately controlled near neighbor at the given scale: shift {step:g}")
    centers[-1] = centers[index]
    centers[-1, axis] += step * widths[index]
    widths[-1] = widths[index]
    novelty = np.linalg.norm(residual(column(sample, centers[-1], widths[-1])))
    estimated = np.sqrt(2.) * peak / novelty
    metadata = {"original_trace_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "condition_target": target_condition, "probe_condition_estimate": float(estimated),
                "relative_center_shift": float(step), "anchor_index": index, "coordinate": axis,
                "normalized_probe_novelty": float(novelty), "unchanged_prefix": m - 1}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, centers=centers, widths=widths, checkpoints=checkpoints, rows=n, seed=seed, **metadata)
    temporary.replace(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(output, metadata, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--seed", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--condition", type=float, default=6e11)
    args = parser.parse_args()
    for seed in args.seed:
        name = f"level-{args.level}-seed-{seed}.npz"
        construct(args.original / name, args.output / name, args.condition)
