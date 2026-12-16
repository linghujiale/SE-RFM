"""Check the thin-layer and local-feature experiments and generate manuscript artifacts."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np

from exp_rev2_helmholtz import square_grid
from .bench import SEEDS
from .layers import PROBLEMS
from .local_problem import rhs
from .local_rfm import BUDGETS, METHODS, predict
from .phase3_report import load, scientific, table


COMMON = ("dof", "rel_l2", "rel_h1", "time_total_s", "peak_rss_mib")
THIN_METHODS = ("uniform", "pou", "residual", "adaptive")
LABELS = {"uniform": "Uniform RFM", "pou": "PoU-RFM", "residual": "Residual Gaussian", "static": "Static source",
          "sfrbe": "SFRBE-RaNN", "coverage": "Coverage", "adaptive": "SE-RFM"}
STYLES = {key: (color, marker) for key, color, marker in zip(LABELS,
    ("#006da8", "#995524", "#c57b18", "#638e5c", "#4675ad", "#078374", "#7a487d"),
    ("o", "s", "P", "x", "D", "^", "*"))}


def group_rows(records):
    samples = {}
    fingerprints = {}
    for run in records["runs"]:
        cfg = run["configuration"]
        if (set(run["thread_limits"].values()) != {"1"} or run["precision"] != "float64/complex128"):
            raise ValueError("Inconsistent benchmark precision or thread configuration")
        family = (cfg.get("dimension", 2), cfg.get("eps", 0.))
        for row in run["measurements"]:
            expected = row["evaluation_grid"]["sha256_float64"]
            if (fingerprints.setdefault(family, expected) != expected or
                    expected in (row["fit_grid"]["sha256_float64"], row["probe_grid"]["sha256_float64"])):
                raise ValueError(f"Evaluation point mismatch for {cfg}")
            key = (*family, cfg["method"], row["budget"])
            by_seed = samples.setdefault(key, {})
            if cfg["seed"] in by_seed:
                raise ValueError(f"Duplicate paired seed for {key}")
            by_seed[cfg["seed"]] = row
    output = {}
    for key, values in samples.items():
        if set(values) != set(SEEDS):
            raise ValueError(f"Incomplete paired seeds for {key}")
        fields = set.intersection(*(set(r) for r in values.values()))
        output[key] = {field: float(np.median([row[field] for row in values.values()])) for field in fields
                       if all(isinstance(r[field], (int, float)) for r in values.values())}
    return output, samples


def screened_gains(samples, dim, eps, budget, methods):
    adaptive = samples[dim, eps, "adaptive", budget]
    return {method: {"wins": int(sum(gain > 1 for gain in gains)), "median_gain": float(np.median(gains)),
                     "paired_gains": gains} for method in methods if method != "adaptive"
            for gains in [[samples[dim, eps, method, budget][s]["rel_h1"]/adaptive[s]["rel_h1"] for s in SEEDS]]}


def validate(layers, local, layer_samples, local_samples, old_diffusion):
    thin = {f"{dim}d_eps{eps:g}": screened_gains(layer_samples, dim, eps, 72 if dim == 1 else 180, THIN_METHODS)
            for dim, eps in PROBLEMS}
    diffusion = {str(budget): screened_gains(local_samples, 2, 0., budget, METHODS) for budget in BUDGETS}
    ablation = {m: [layer_samples[1, .0005, m, 7][s]["residual_ratio"] for s in SEEDS]
                for m in ("coarse_cells", "refined_cells")}
    replay = local_samples[2, 0., "adaptive", 184]
    if any(row["joint_trajectory_sha256"] != row["frozen_trajectory_sha256"] for row in replay.values()):
        raise ValueError("Frozen and joint updates did not use an identical training problem")
    ratios = [row["frozen_rel_h1"]/row["joint_rel_h1"] for row in replay.values()]
    layer_stops = {str(eps): {str(seed): {key: row[key] for key in
                    ("dof", "attempted_dof", "stop_reason", "probe_relative", "rel_h1")}
                   for seed, row in layer_samples[2, eps, "adaptive", 180].items()} for eps in (.001, .0001)}
    old_rss = old_diffusion[2, 0., "adaptive", 320]["peak_rss_mib"]
    new_rss = local[2, 0., "adaptive", 320]["peak_rss_mib"]
    checks = {"adaptive_leads_all_local_baselines": all(row["wins"] >= 4 and row["median_gain"] > 1
                                                        for case in diffusion.values() for row in case.values()),
              "adaptive_leads_all_layer_baselines": all(row["wins"] >= 4 and row["median_gain"] > 1
                                                        for case in thin.values() for row in case.values()),
              "coadaptive_residual_ratio": min(ablation["coarse_cells"]) > 1e5 and
                  all(1. <= v <= 1.5 for v in ablation["refined_cells"]),
              "full_refit_improves_field": min(ratios) > 1 and
                  all(r["joint_fit_rms"] < r["frozen_fit_rms"] for r in replay.values()),
              "thin_layers_stop_before_cap": all(row["attempted_dof"] < 180 and row["stop_reason"]
                                               for rows in layer_stops.values() for row in rows.values()),
              "thin_layer_median_does_not_rebound": all(
                  [layers[2, eps, "adaptive", cap]["rel_h1"] for cap in (60, 120, 180)] ==
                  sorted((layers[2, eps, "adaptive", cap]["rel_h1"] for cap in (60, 120, 180)), reverse=True)
                  for eps in (.001, .0001)),
              "blocked_diffusion_decreases_peak_rss": new_rss < old_rss}
    return dict(passes=all(checks.values()), checks=checks, layer_gains=thin, local_gains=diffusion,
                residual_ratio=ablation, refit_h1_gain=ratios, layer_stops=layer_stops,
                diffusion_peak_rss_mib={"before": old_rss, "after": new_rss},
                coarse_collocation=layers[1, .0005, "coarse_cells", 7],
                refined_collocation=layers[1, .0005, "refined_cells", 7],
                refit_medians={k: v for k, v in local[2, 0., "adaptive", 184].items() if k.startswith(("joint_", "frozen_"))})


def tables(directory, layers, local):
    for lang in ("en", "cn"):
        en = lang == "en"
        names = LABELS if en else dict(zip(LABELS, ("均匀 RFM", "PoU-RFM", "残差高斯", "静态源项标记",
                                                     "SFRBE-RaNN", "覆盖标记", "SE-RFM")))

        def row(name, method, data):
            return (name, names[method], f'{data["dof"]:.0f}', scientific(data["rel_l2"]), scientific(data["rel_h1"]),
                    f'{data["time_total_s"]:.3g}', f'{data["peak_rss_mib"]:.0f}')

        sections = []
        for dim, eps in PROBLEMS:
            label = (rf"${dim}$D, " if en else rf"${dim}$ 维，") + (rf"$\mathrm{{Pe}}={1/eps:.0f}$" if dim == 1 else scientific(eps))
            sections.append([row(label if i == 0 else "", method, layers[dim, eps, method, 72 if dim == 1 else 180])
                             for i, method in enumerate(THIN_METHODS)])
        sections.append([row(("Local diffusion" if en else "局部扩散") if i == 0 else "", method, local[2, 0., method, 320])
                         for i, method in enumerate(METHODS)])
        table(directory/f"exp_local_main_{lang}.tex",
              "Outflow layers and localized diffusion. DOF counts the returned columns. Costs include the early-stop checks. Entries are paired medians." if en else
              "出流层与局部扩散。自由度为返回列数，成本包含早停检查。各行给出配对中位数。", "tab:local-main", "llrrrrr",
              ["Problem" if en else "问题", "Method" if en else "方法", "DOF", "$e_{L^2}$", "$e_{H^1}$", "$T$ (s)", "RSS (MiB)"],
              sections)
        replay = local[2, 0., "adaptive", 184]
        colloc_rows = []
        for m, name in zip(("coarse_cells", "refined_cells"), ("Coarse", "Refined") if en else ("固定粗配点", "协同细化")):
            d = layers[1, .0005, m, 7]
            colloc_rows.append((name, f'{d["n_fit"]:.0f}', "7", scientific(d["fit_rms"]),
                                scientific(d["independent_rms"]), scientific(d["residual_ratio"]), scientific(d["rel_h1"]), "--"))
        replay_rows = []
        for mode, name in zip(("frozen", "joint"), ("Frozen", "Joint") if en else ("冻结旧系数", "全保留重拟合")):
            replay_rows.append((name, f'{replay["n_fit"]:.0f}', "184", scientific(replay[f"{mode}_fit_rms"]), "--", "--",
                                scientific(replay[f"{mode}_rel_h1"]), f'{replay[f"{mode}_time_update_s"]:.3g}'))
        table(directory/f"exp_local_ablation_{lang}.tex",
              "Collocation control for the $\\mathrm{Pe}=2000$ layer and coefficient updates on the same 184-column diffusion trajectory." if en else
              "上两行为 $\\mathrm{Pe}=2000$ 出流层配点消融，下两行为局部扩散同一 184 列轨迹的系数更新对照。",
              "tab:local-ablation", "lrrrrrrr", ["Treatment" if en else "处理", "$N$", "$M$", "$R_f$", "$R_v$", "$R_v/R_f$",
                                                "$e_{H^1}$", "$T_u$ (s)"], [colloc_rows, replay_rows])


def plot(path, layers, local, snapshot):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(6.65, 8.7), gridspec_kw={"height_ratios": [1, 1, 1.28]})
    for r, (data, eps, methods, title) in enumerate(((layers, .0001, THIN_METHODS, r"Outflow layer, $\varepsilon=10^{-4}$"),
                                                     (local, 0., METHODS, "Localized variable-coefficient diffusion"))):
        for j, (metric, xlabel) in enumerate((("dof", "Degrees of freedom"), ("time_total_s", "Fit time (s)"))):
            ax = axes[r, j]
            for m in methods:
                color, marker = STYLES[m]
                rows = [d for key, d in sorted(data.items()) if key[:3] == (2, eps, m)]
                rows = list({row["dof"]: row for row in rows}.values())
                ax.loglog([d[metric] for d in rows], [d["rel_h1"] for d in rows], color=color, marker=marker,
                          lw=1, ms=5 if m == "adaptive" else 3.3, label=LABELS[m])
            ax.set_title(title, loc="left")
            ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(r"Relative $H^1$ error")
                ticks = (60, 72, 120, 180) if r == 0 else (120, 184, 320)
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            else:
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(1.5, 3, 4, 6, 7, 8, 9)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 4, 6, 8)))
            ax.tick_params(which="minor", length=2, width=.5)
            ax.grid(alpha=.25, lw=.35, which="major")
    with np.load(snapshot) as case:
        check = square_grid(87, .5)
        val = predict(check, case["atoms"], None, case["coefficients"])
        residual = np.abs(val[:, -1]-rhs(check)).reshape(87, 87).T
        xy = np.linspace(0, 1, 88)
        lo, hi = np.quantile(residual, [.025, .99])
        col = axes[2, 0].pcolormesh(xy, xy, residual, cmap="magma", norm=LogNorm(max(lo, 1e-16), hi))
        colorbar = fig.colorbar(col, ax=axes[2, 0], shrink=.75, label="Absolute PDE residual", pad=.03)
        colorbar.solids.set_rasterized(False)
        fit, sizes, atoms = (case[key] for key in ("points", "sizes", "atoms"))
        extra = fit[sizes < sizes.max()]
        axes[2, 1].scatter(*case["base"].T, s=.55, color=".72", label="Coarse points")
        axes[2, 1].scatter(*extra.T, s=1.5, color=STYLES["coverage"][0], label="Refined points")
        axes[2, 1].scatter(*atoms[np.isfinite(atoms[:, 2]), :2].T, s=5.5, marker="x",
                           color=STYLES["adaptive"][0], label="Feature centers")
    axes[2, 0].set_title("Independent-grid residual", loc="left")
    axes[2, 1].set_title("Refinement and accepted centers", loc="left")
    axes[2, 1].legend(loc="upper right", frameon=True, fontsize=6.4)
    for ax in axes[2]:
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="$x$", ylabel="$y$", aspect="equal")
    for axes_row, methods in zip(axes[:2], (THIN_METHODS, METHODS)):
        handles = {line.get_label(): line for line in axes_row[0].lines}
        labels = [LABELS[method] for method in methods]
        axes_row[1].legend([handles[label] for label in labels], labels, ncol=2, fontsize=6.2,
                           frameon=False, loc="upper center", bbox_to_anchor=(.5, -.26), columnspacing=.9)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    fig.savefig(path, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    args = parser.parse_args()
    layers, layer_samples = group_rows(load(args.results/"exp_layers_polished.json"))
    local, local_samples = group_rows(load(args.results/"exp_local_rfm_polished.json"))
    old_diffusion, _ = group_rows(load(args.results/"exp_local_rfm.json"))
    gate = validate(layers, local, layer_samples, local_samples, old_diffusion)
    (args.qa/"phase4-gate.json").write_text(json.dumps(gate, indent=2)+"\n", encoding="utf-8")
    args.figures.mkdir(parents=True, exist_ok=True)
    tables(args.figures, layers, local)
    plot(args.figures/"fig_exp_local.pdf", layers, local, args.results/"cicp_validation/local_trajectories/local_seed37.npz")
    return 0 if gate["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
