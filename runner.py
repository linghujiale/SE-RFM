"""Run one independently measured process per configuration and archive raw and aggregate data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory


THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def worker(module_name, specification, output):
    if any(os.environ.get(name) != "1" for name in THREAD_ENV):
        raise RuntimeError("All numerical thread limits must be set before importing NumPy")
    module = importlib.import_module(module_name)
    fitted = module.fit(specification)
    from .bench import peak_rss_mib
    fit_peak = peak_rss_mib()
    records = module.evaluate(specification, fitted)
    for row in records:
        row.setdefault("peak_rss_mib", fit_peak)
        row.setdefault("eff_rank", None)
        row.setdefault("cond2", None)
        row.setdefault("cond_lsqr", None)
        row.setdefault("iters", None)
        if not math.isclose(row["time_total_s"], sum(row[f"time_{stage}_s"] for stage in ("assemble", "select", "solve")),
                            rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Fit time differs from its measured phases")
    write_json(output, {"configuration": specification, "hostname": platform.node(),
                        "pid": os.getpid(), "thread_limits": {name: os.environ[name] for name in THREAD_ENV},
                        "precision": "float64/complex128", "measurements": records})


def flatten(runs):
    for run in runs:
        keys = {k: v for k, v in run["configuration"].items() if isinstance(v, (str, int, float, bool, type(None)))}
        for row in run["measurements"]:
            values = {}
            for key, value in row.items():
                if isinstance(value, dict):
                    values.update({f"{key}_{subkey}": metric for subkey, metric in value.items()})
                else:
                    values[key] = value
            yield {**keys, **values, "hostname": run["hostname"]}


def aggregate(runs):
    import numpy as np

    groups = {}
    for run in runs:
        key = {k: v for k, v in run["configuration"].items() if k not in ("seed", "artifacts")}
        for row in run["measurements"]:
            group = {**key, "budget": row.get("budget")}
            groups.setdefault(json.dumps(group, sort_keys=True), []).append((run["configuration"].get("seed"), row))

    for key, samples in groups.items():
        common = set.intersection(*(set(row) for _, row in samples))
        statistics = {}
        for field in sorted(common):
            values = [row[field] for _, row in samples]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                low, q1, median, q3, high = np.quantile(values, (0, .25, .5, .75, 1))
                statistics[field] = {"min": float(low), "q25": float(q1), "median": float(median),
                                     "q75": float(q3), "max": float(high), "mean": float(np.mean(values))}
        yield {"configuration": json.loads(key), "seeds": [seed for seed, _ in samples], "statistics": statistics}


def write_csv(output, rows):
    rows = list(rows)
    columns = sorted(set().union(*(row.keys() for row in rows)))
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_all(module, configurations, output, jobs, scratch=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict.fromkeys(THREAD_ENV, "1")
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    staging = TemporaryDirectory(prefix="cicp-workers-", dir=output.parent) if scratch is None else nullcontext(scratch)
    with staging as tmp:
        directory = Path(tmp)

        def run_case(pair):
            index, configuration = pair
            identity = json.dumps(configuration, sort_keys=True, allow_nan=False)
            digest = hashlib.sha256(f"{module}\n{identity}".encode()).hexdigest()[:12]
            path = directory / f"case-{index:04}-{digest}.json"
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
            argv = [sys.executable, "-m", __spec__.name, module, "--worker",
                    json.dumps(configuration, allow_nan=False), "--output", str(path)]
            subprocess.run(argv, env=env, check=True)
            result = json.loads(path.read_text(encoding="utf-8"))
            print(json.dumps(configuration, sort_keys=True), flush=True)
            return result

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            runs = list(pool.map(run_case, enumerate(configurations)))
    summaries = list(aggregate(runs))
    write_json(output, {"runs": runs, "aggregate": summaries})
    write_csv(output.with_suffix(".csv"), flatten(runs))
    write_csv(output.with_name(f"{output.stem}_statistics.csv"), (
        {**group["configuration"], "replicates": len(group["seeds"]), "metric": metric, **values}
        for group in summaries for metric, values in group["statistics"].items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--scratch", type=Path, help="Retain successful worker records so interrupted suites can resume")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="JSON array overriding the default experiment configurations")
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.module, json.loads(args.worker), args.output)
        return
    configurations = (json.loads(args.config.read_text(encoding="utf-8")) if args.config else
                      importlib.import_module(args.module).configurations())
    run_all(args.module, configurations, args.output, args.jobs, args.scratch)


if __name__ == "__main__":
    main()
