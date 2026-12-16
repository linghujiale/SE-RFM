"""Combine verified replay batches without dropping any configuration."""

import argparse
import json
from pathlib import Path

from .runner import aggregate, flatten, write_csv, write_json


def export(path, runs):
    statistics = list(aggregate(runs))
    write_json(path, {"runs": runs, "aggregate": statistics})
    write_csv(path.with_suffix(".csv"), flatten(runs))
    write_csv(path.with_name(f"{path.stem}_statistics.csv"), (
        {**group["configuration"], "replicates": len(group["seeds"]), "metric": metric, **quantiles}
        for group in statistics for metric, quantiles in group["statistics"].items()))


def key(run, fields):
    settings = run["configuration"]
    return tuple(settings[f] for f in fields)


def read(directory, stem):
    return json.loads((directory/f"{stem}.json").read_text(encoding="utf-8"))["runs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    folder=args.results
    fields=("geometry","k","angle","method","seed")
    initial = {key(r,fields):r for r in read(folder,"exp_scatter_polished")}
    revised = {key(r,fields):r for r in read(folder,"exp_scatter_polished_update")}
    expected={k for k in initial if k[3] in ("coverage","coupled","joint")}
    if set(revised)!=expected:
        raise ValueError("Incomplete set of updated adaptive and coverage fits")
    export(folder/"exp_scatter_final.json", list((initial|revised).values()))
    prior=read(folder,"exp_fem_scatter")
    finer=read(folder,"exp_fem_scatter_kite_refined")
    fem_fields=(*fields,"h")
    if set(key(r,fem_fields) for r in prior)&set(key(r,fem_fields) for r in finer):
        raise ValueError("Duplicate finite element refinement")
    export(folder/"exp_fem_scatter_final.json",prior+finer)


if __name__=="__main__":
    main()
