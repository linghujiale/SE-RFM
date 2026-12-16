"""Generate the bilingual Helmholtz tables, Pareto figure, and numerical gate."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .wave_multiphase import BUDGETS, SLOWNESS_GRID
from .wave_problem import REFERENCE_COMPONENTS, SEEDS, WAVENUMBERS


FIELDS = ("dof", "rel_l2", "rel_hk1", "time_total_s", "peak_rss_mib")
METHODS = ("uniform", "pou", "guided", "index", "q2", "q3")
BOUNDARY = ("constant", "scaled", "tangential", "window")
LABELS = ("Uniform Gabor", "PoU-RFM", "Wavevector-guided Gabor", "Phase-adapted SE-RFM", "$Q_2$ FEM", "$Q_3$ FEM")
COLORS = ("#626a77", "#8773af", "#d0712b", "#087c74", "#4675ad", "#941d4b")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def aggregations(data):
    output = {}
    for group in data["aggregate"]:
        cfg = group["configuration"]
        if cfg["method"] == "index_sketch":
            continue
        expected = {0} if cfg["method"] in ("q2", "q3") else set(SEEDS)
        if set(group["seeds"]) != expected or len(group["seeds"]) != len(expected):
            raise ValueError(f"Wrong seed set for {cfg}")
        row = {metric: values["median"] for metric, values in group["statistics"].items()}
        output.setdefault((cfg["k"], cfg["method"]), []).append(row)
    for rows in output.values():
        rows.sort(key=lambda row: row["dof"])
    return output


def validate(rfm, fem, boundary_data, data):
    expected = {(k, method) for k in WAVENUMBERS for method in METHODS}
    if (set(data) != expected or set(aggregations(boundary_data)) !=
            {(k, method) for k in WAVENUMBERS for method in BOUNDARY}):
        raise ValueError("The wave and boundary comparisons must cover every wavenumber")
    true_speeds = [r[0] for r in REFERENCE_COMPONENTS]
    if any(beta in SLOWNESS_GRID for beta in true_speeds):
        raise ValueError("The generic initial bank contains given reference frequencies")
    grid_by_k, fit_by_seed, probe_by_seed = {}, {}, {}
    pairs = {}
    for part in (rfm, fem, boundary_data):
        for run in part["runs"]:
            cfg = run["configuration"]
            if set(run["thread_limits"].values()) != {"1"} or run["precision"] != "float64/complex128":
                raise ValueError("Inconsistent thread or precision evidence")
            rows = run["measurements"]
            k, method = cfg["k"], cfg["method"]
            for r in rows:
                evaluation = r["evaluation_grid"]["sha256_float64"]
                if (evaluation != grid_by_k.setdefault(k, evaluation) or
                        evaluation in (r["fit_grid"]["sha256_float64"], r["probe_grid"]["sha256_float64"])):
                    raise ValueError(f"Unmatched test points for {cfg}")
            if method in ("uniform", "pou", "guided", "index", "index_sketch"):
                seed = cfg["seed"]
                if tuple(r["dof"] for r in rows) != BUDGETS:
                    raise ValueError(f"Incomplete nested path for {cfg}")
                fit_grid = rows[0]["fit_grid"]["sha256_float64"]
                probe_grid = rows[0]["probe_grid"]["sha256_float64"]
                if (fit_by_seed.setdefault((k,seed), fit_grid) != fit_grid or
                        probe_by_seed.setdefault((k,seed), probe_grid) != probe_grid):
                    raise ValueError(f"Unmatched grid at {k=}, {seed=}")
                pairs[k, method, seed] = {r["dof"]: r for r in rows}
                if method.startswith("index") and any(
                        any(beta in true_speeds for beta in r["accepted_slownesses"]) or r["reservoir_size"] < 4000
                        for r in rows):
                    raise ValueError(f"Invalid phase pool for {cfg}")
    details = {}
    for k in WAVENUMBERS:
        gains = {method: [pairs[k, method, s][480]["rel_hk1"]/pairs[k, "guided", s][480]["rel_hk1"]
                          for s in SEEDS] for method in ("uniform", "pou")}
        qualifying = [row for row in data[k, "q3"] if row["rel_hk1"] <= 1e-4]
        phase = data[k, "index"]
        qualified_phase = [r for r in phase if max(pairs[k,"index",s][r["dof"]]["rel_hk1"] for s in SEEDS) <= 1e-4]
        phase_point = min(qualified_phase, key=lambda row: row["time_total_s"], default=None)
        fem_point = min(qualifying, key=lambda row: row["time_total_s"], default=None)
        ratios = {name: fem_point[name]/phase_point[name] if phase_point and fem_point else None
                  for name in ("dof", "time_total_s", "peak_rss_mib")}
        details[str(k)] = dict(guided_gain_median={m: float(np.median(g)) for m,g in gains.items()},
                               guided_wins={m: int(sum(v > 1 for v in g)) for m,g in gains.items()},
                               guided_pairwise_gains=gains, phase_curve=[{f: r[f] for f in FIELDS} for r in phase],
                               index_max_error=max(pairs[k,"index",s][480]["rel_hk1"] for s in SEEDS),
                               q3_to_index_cost_ratios=ratios,
                               index_costs_at_1e4={f: phase_point[f] for f in FIELDS} if phase_point else {},
                               best_q3_costs_at_1e4={f: fem_point[f] for f in FIELDS} if fem_point else {})
    checks = dict(guided_every_wavenumber=all(min(r["guided_wins"].values()) >= 4 for r in details.values()),
                  nested_accuracy=all(r["index_max_error"] <= 1e-5 and all(
                      b["rel_hk1"] <= a["rel_hk1"] for a,b in zip(r["phase_curve"], r["phase_curve"][1:]))
                      for r in details.values()),
                  index_vs_q3_at_1e4=all(all(v is not None and v >= limit for v,limit in
                                           zip(details[str(k)]["q3_to_index_cost_ratios"].values(),(1000,3,1.001)))
                                         for k in (120,160,200)),
                  countsketch_option=all(pairs[k,"index_sketch",s][480].get("iters",0) > 0 and
                                         pairs[k,"index_sketch",s][480]["rel_hk1"] < 1e-5
                                         for k in (160,200) for s in SEEDS))
    return dict(passes=all(checks.values()), checks=checks, wavenumbers=details)


def scientific(value):
    if value == 0:
        return "$0$"
    stem, exponent = f"{value:.2e}".split("e")
    return rf"${stem}\times10^{{{int(exponent)}}}$"


def table(path, caption, label, layout, header, sections):
    lines = [r"\begin{table}[!htbp]", r"\centering\small\setlength{\tabcolsep}{3pt}",
             rf"\caption{{{caption}}}\label{{{label}}}", rf"\begin{{cicptabular}}{{{layout}}}",
             r"\hline", " & ".join(header) + r" \\ \hline"]
    for section in sections:
        lines.extend(" & ".join(row) + r" \\" for row in section)
        lines.append(r"\hline")
    lines.extend([r"\end{cicptabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def target_cost(rows, goal):
    best = min((r for r in rows if r["rel_hk1"] <= goal), key=lambda row: row["time_total_s"], default=None)
    return (f'{best["dof"]:.0f}/{best["time_total_s"]:.2g}' if best else "--")


def tables(directory, data, boundary_data):
    for lang in ("en", "cn"):
        en = lang == "en"
        titles = (("Constant", "$k^{3/2}$", "$k^{3/2}$ + tangential", "Sine window") if en else
                  ("常数罚权", "$k^{3/2}$ 罚权", "$k^{3/2}$ 加切导", "精确正弦窗"))
        sections = []
        for k in (80, 120, 160):
            sections.append([(str(k) if i == 0 else "", title, scientific(r["rel_hk1"]), scientific(r["trace_rms"]),
                              scientific(r["trace_tangential_rms"]), scientific(r["cond2"]))
                             for i, (method, title) in enumerate(zip(BOUNDARY, titles))
                             for r in [boundary_data[k, method][0]]])
        table(directory / f"exp_wave_boundary_{lang}.tex",
              "Comparison of Dirichlet treatments on the same 384 carriers. Trace errors use independent boundary points." if en else
              "使用相同 384 个载波的 Dirichlet 边界处理对照。边界迹误差由独立边界点计算。",
              "tab:wave-boundary", "rlrrrr", ["$k$", "Boundary treatment" if en else "边界处理", "$e_{H_k^1}$",
                                            "Trace RMS" if en else "迹 RMS", r"$\partial_t$ RMS", r"$\kappa_2$"], sections)
        names = (("Uniform", "PoU-RFM", "Guided", "Phase SE-RFM", "$Q_2$", "$Q_3$") if en else
                 ("均匀 Gabor", "PoU-RFM", "波矢导向", "相位适配 SE-RFM", "$Q_2$", "$Q_3$"))
        sections = []
        for k in WAVENUMBERS:
            block = []
            for i, (method, name) in enumerate(zip(METHODS, names)):
                rows = data[k, method]
                row = rows[-1]
                block.append((str(k) if i == 0 else "", name, f'{row["dof"]:.0f}', scientific(row["rel_hk1"]),
                              f'{row["time_total_s"]:.3g}', f'{row["peak_rss_mib"]:.0f}', target_cost(rows, 1e-3),
                              target_cost(rows, 1e-4)))
            sections.append(block)
        table(directory / f"exp_wave_main_{lang}.tex",
              "Layered-index Helmholtz benchmark. Rows show final budgets; threshold columns give DOF/time (s) for the fastest tested fit." if en else
              "分层变折射率 Helmholtz 对照。各行给出最终预算，阈值列给出达到相应精度的最快实测配置的自由度与耗时（秒）。",
              "tab:wave-main", "rlrrrrrr", ["$k$", "Method" if en else "方法", "DOF", "$e_{H_k^1}$", "$T$ (s)",
                                            "RSS (MiB)", "$10^{-3}$", "$10^{-4}$"], sections)


def plot(path, data):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(6.2, 6.4), sharey=True)
    for row, k in enumerate((120, 160, 200)):
        for col, (metric, label) in enumerate((("dof", "Degrees of freedom"), ("time_total_s", "Fitting time (s)"))):
            ax = axes[row, col]
            for method, title, color, mark in zip(METHODS, LABELS, COLORS, ("x", "v", "^", "*", "s", "o")):
                rows = data[k, method]
                ax.loglog([r[metric] for r in rows], [r["rel_hk1"] for r in rows], marker=mark, color=color,
                          lw=1., ms=7 if mark == "*" else 3, label=title)
            for threshold in (1e-3, 1e-4):
                ax.axhline(threshold, color=".55", lw=.6, ls="--", zorder=-1)
            ax.set_title(f"$k={k}$", loc="left")
            ax.grid(which="major", lw=.35, alpha=.30)
            if row == 2:
                ax.set_xlabel(label)
            if col == 0:
                ax.set_ylabel(r"Relative $H_k^1$ error")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(path, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--rfm", default="exp_wave_rfm_validated")
    parser.add_argument("--fem", default="exp_wave_fem_multiphase")
    parser.add_argument("--boundary", default="exp_wave_boundary_multiphase")
    args = parser.parse_args()
    results = [load(args.results / f"{stem}.json") for stem in (args.rfm, args.fem, args.boundary)]
    rfm, fem, boundary = results
    data = aggregations(rfm) | aggregations(fem)
    gate = validate(*results, data)
    (args.qa / "phase3-gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    args.figures.mkdir(parents=True, exist_ok=True)
    tables(args.figures, data, aggregations(boundary))
    plot(args.figures / "fig_exp_wave.pdf", data)
    return 0 if gate["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
