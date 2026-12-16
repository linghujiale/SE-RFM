"""Regenerate the mechanism and scattering tables and figures from raw results."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .reporting import STYLES, bilingual_table, draw_pareto, load_results, median_value, number


MECHANISM_NAMES = {
    "en": {"uniform": "Uniform random", "maximum": "Max residual", "coverage": "Coverage",
           "sfrbe": "SFRBE--RaNN block", "coupled": "Orthogonal novelty"},
    "cn": {"uniform": "均匀随机", "maximum": "最大残差", "coverage": "覆盖标记",
           "sfrbe": "SFRBE--RaNN 选块", "coupled": "正交新颖度"},
}
SCATTER_NAMES = {
    "en": {"outgoing": "Outgoing MFS", "fixed_corrected": "Fixed corrected MFS", "coverage": "Corrected coverage",
           "coupled": "Coupled adaptive", "joint": "Joint adaptive", "q3": "$Q_3$ FEM", "q5": "$Q_5$ FEM"},
    "cn": {"outgoing": "外向 MFS", "fixed_corrected": "固定修正 MFS", "coverage": "修正覆盖",
           "coupled": "随源修正增广", "joint": "双边界增广", "q3": "$Q_3$ 有限元", "q5": "$Q_5$ 有限元"},
}
GEOMETRIES = {"en": {"star": "Five-lobed star", "kite": "Kite", "cluster": "Narrow-gap cluster"},
              "cn": {"star": "深五星", "kite": "风筝", "cluster": "窄缝群"}}


def fmt(group, *metrics):
    return tuple(number(median_value(group, key)) if key in group["statistics"] else "---" for key in metrics)


def mechanisms(data, out):
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter

    all_groups = data["aggregate"]
    main = [g for g in all_groups if not g["configuration"].get("audit")]
    table = {lang: [] for lang in ("en", "cn")}
    for budget in (120, 180):
        for key in MECHANISM_NAMES["en"]:
            g = next(g for g in main if (g["configuration"]["method"], g["configuration"]["budget"]) == (key, budget))
            for lang, rows in table.items():
                rows.append((MECHANISM_NAMES[lang][key], str(budget),
                             *fmt(g, "eff_rank", "cond2", "inner_rms", "rel_hk1", "time_total_s")))
    bilingual_table(out, "mechanisms", {
        "en": "Selection on the same 768 candidate columns and fitting points for a five-lobed obstacle. Medians over five paired seeds.",
        "cn": "五叶星形障碍物上的选基对照。各方法使用相同的 768 个候选列和拟合点，结果取五组配对种子的中位数。"}, {
        "en": ("Rule", "Cap", "Rank", "$\\kappa_2$", "Trace RMS", "Rel. $H_k^1$", "Fit (s)"),
        "cn": ("规则", "预算", "秩", "$\\kappa_2$", "内迹 RMS", "相对 $H_k^1$", "拟合 (s)")}, table)

    audits = [g for g in all_groups if g["configuration"].get("audit") and g["configuration"]["budget"] == 180]
    rows = []
    for g in audits:
        c, stats = g["configuration"], g["statistics"]
        safeguard = c.get("bridge")
        relevant = [r for r in data["runs"] if r["configuration"].get("bridge") == safeguard
                    and r["configuration"].get("audit") and r["configuration"].get("batch") == c["batch"]
                    and r["configuration"].get("shortlist") == c["shortlist"]
                    and r["configuration"].get("novelty") == c["novelty"]]
        scores = []
        for r in relevant:
            end = r["measurements"][-1]
            scores.extend(event["ratio"] for event in end["audit_history"]
                          if 5 * event["columns_before_batch"] < 4 * end["dof"])
        rows.append((str(c["batch"]), str(c["shortlist"]), number(c["novelty"]), number(safeguard) if safeguard else "---",
                     number(min(scores)) if scores else "---", number(stats["energy_identity_defect"]["max"]),
                     number(stats["min_enforced_ratio"]["min"]) if "min_enforced_ratio" in stats else "---",
                     *fmt(g, "full_bank_checks", "rel_hk1")))
    bilingual_table(out, "mechanism_audit", {
        "en": r"One-at-a-time sensitivity and full-bank safeguard. The prefix ends at 80\% of the attained dimension. The defect in the decrease identity is normalized by the squared norm of the initial residual.",
        "cn": r"单参数敏感性与全候选集相关性检验。统计前 80\% 的增广步，残差下降恒等式的偏差以初始残差的平方范数归一化。"}, {
        "en": ("Batch", "List", "$\\tau$", "Target", "Prefix min.", "Defect max.", "Enforced min.", "Expands", "Field error"),
        "cn": ("批量", "短名单", "$\\tau$", "目标", "前段最小", "能量差", "保障最小", "全池检查", "场误差")},
        {lang: rows for lang in ("en", "cn")}, column_sep=2)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), layout="constrained")
    for i, (key, label) in enumerate(MECHANISM_NAMES["en"].items()):
        curve = sorted((g for g in main if g["configuration"]["method"] == key), key=lambda g: g["configuration"]["budget"])
        color, mark = STYLES[i]
        for ax, metric, ylabel in ((axes[0, 0], "rel_hk1", r"Relative $H_k^1$ error"), (axes[0, 1], "cond2", r"Condition number")):
            ax.semilogy([g["configuration"]["budget"] for g in curve], [median_value(g, metric) for g in curve],
                        marker=mark, color=color, label=label, lw=1.15, ms=4)
            ax.set(xlabel="Column budget", ylabel=ylabel)
            ax.set_xticks([60, 120, 180])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=8)
    for ax, key, xlabel in ((axes[1, 0], "shortlist", "Shortlist length"), (axes[1, 1], "novelty", "Novelty threshold")):
        defaults = {"batch": 8, "shortlist": 48, "novelty": 1e-4}
        subset = sorted((g for g in audits if not g["configuration"].get("bridge") and all(
            g["configuration"][name] == value for name, value in defaults.items() if name != key)),
                        key=lambda g: g["configuration"][key])
        ax.semilogy([g["configuration"][key] for g in subset], [median_value(g, "rel_hk1") for g in subset], "o-", color=STYLES[0][0])
        if key == "novelty":
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3]))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 4, 6, 8)))
        else:
            ax.set_xticks([24, 48, 96])
        ax.set(xlabel=xlabel, ylabel=r"Relative $H_k^1$ error")
    for ax in axes.flat:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="minor", length=2, width=.5)
        ax.grid(which="major", color="#dddddd", linewidth=.6)
    axes[0, 1].yaxis.set_major_locator(LogLocator(base=10, numticks=14))
    axes[0, 1].yaxis.set_major_formatter(LogFormatterMathtext())
    fig.savefig(out / "fig_exp_mechanisms.pdf")
    plt.close(fig)


def scattering(data, precision, fem, certificate, accelerated, field_directory, out):
    original = [g for g in data["aggregate"] if g["configuration"]["method"] != "coupled"]
    groups = original + precision["aggregate"] + fem["aggregate"]
    rows = {lang: [] for lang in ("en", "cn")}
    compact_shapes = dict(star="Star", kite="Kite", cluster="Cluster")
    compact_methods = {"fixed_corrected": "Fixed corr. MFS", "coverage": "Coverage"}
    gaps = []
    angles = {"star": .30, "kite": 1.05, "cluster": .30}
    chosen_variants = {"star": "accuracy", "kite": "speed-and-accuracy", "cluster": "speed-and-accuracy"}

    def compact_profile(geometry, variant):
        return next(g for g in accelerated["aggregate"] if g["configuration"]["geometry"] == geometry
                    and g["configuration"]["angle"] == angles[geometry] and g["configuration"]["variant"] == variant
                    and g["configuration"]["budget"] == 180)

    def cost_rows(geometry, rows):
        profile = [compact_profile(geometry, variant) for variant in
                   ("standard-fixed", "matched-fixed", chosen_variants[geometry])]
        return [g for g in rows if (g["configuration"]["method"], g["configuration"]["budget"])
                != ("fixed_corrected", 180)] + profile

    for geom in ("star", "kite", "cluster"):
        block = cost_rows(geom, [g for g in groups if g["configuration"]["k"] == 80 and
                                g["configuration"]["angle"] == angles[geom] and g["configuration"]["geometry"] == geom])
        gap = median_value(block[0], "ref_diff")
        gaps.append(number(gap))
        for method in SCATTER_NAMES["en"]:
            options = [g for g in block if g["configuration"]["method"] == method]
            if method in ("q3", "q5"):
                options = [min(options, key=lambda g: g["configuration"]["h"])]
            else:
                caps = (180,) if method in ("outgoing", "coverage") else (180, 360)
                options = [g for g in options if g["configuration"]["budget"] in caps]
                options.sort(key=lambda g: g["configuration"]["budget"])
            for g in options:
                error = number(median_value(g, "rel_hk1"))
                if median_value(g, "rel_hk1") <= gap:
                    error += r"$^{\dagger}$"
                for lang, local in rows.items():
                    shape = compact_shapes[geom] if lang == "en" else GEOMETRIES[lang][geom]
                    label = SCATTER_NAMES[lang][method]
                    if lang == "en":
                        label = compact_methods.get(method, label)
                    variant = g["configuration"].get("variant", "")
                    if variant == "matched-fixed":
                        label = "Fixed corr. (compact)" if lang == "en" else "固定修正（紧凑）"
                    if variant == chosen_variants[geom]:
                        label = "Coupled (compact)" if lang == "en" else "随源修正（紧凑）"
                    local.append((shape, label, number(median_value(g, "dof")), error,
                                  *fmt(g, "inner_rms", "outer_rms_over_k", "time_total_s", "peak_rss_mib")))
    en_gaps = ", ".join(gaps)
    cn_gaps = "、".join(gaps)
    bilingual_table(out, "scatter",
                    {"en": (r"Scattering at $k=80$. Incidences for star, kite and cluster are $0.30$, $1.05$ and $0.30$. FEM uses the finest mesh by degree. "
                             rf"The $Q_7$ mesh gaps for star, kite and cluster are {en_gaps}, respectively. "
                             r"$\dagger$ marks errors within the reference gap."),
                     "cn": (r"三个复杂障碍物在 $k=80$ 时的散射，入射角依次为 $0.30$、$1.05$、$0.30$。有限元取各阶最细网格。"
                            rf"两级 $Q_7$ 网格差依次为 {cn_gaps}。$\dagger$ 表示误差处于参考网格差以内。")},
                    {"en": ("Shape", "Method", "DOF", "Rel. $H_k^1$", "Inner RMS", "Outer RMS/$k$", "Fit (s)", "RSS (MiB)"),
                     "cn": ("区域", "方法", "自由度", "相对 $H_k^1$", "内迹 RMS", "外 RMS/$k$", "拟合 (s)", "RSS (MiB)")},
                    rows, column_sep=1.25)

    fig, axes = plt.subplots(2, 3, figsize=(8.5, 5.1), layout="constrained")
    specimens = [np.load(next(field_directory.glob(f"{g}-80-0.3-joint-71.npz"))) for g in ("star", "kite", "cluster")]
    limit = max(np.max(abs(s["field"] + s["incident"])) for s in specimens)
    for col, (geom, s) in enumerate(zip(("star", "kite", "cluster"), specimens)):
        image = axes[0, col].scatter(*s["points"].T, s=2, c=abs(s["field"] + s["incident"]),
                                     cmap="viridis", vmin=0, vmax=limit)
        axes[0, col].set_title(GEOMETRIES["en"][geom])
        from .scatter_geometry import domain, periodic_grid
        for curve in domain(geom):
            xy = curve(periodic_grid(420))
            axes[1, col].plot(*np.vstack((xy, xy[0])).T, color="#222222", lw=.75)
        atoms = s["atoms"]
        source = np.isnan(atoms[:, 2]) if atoms.shape[1] > 2 else np.ones(len(atoms), dtype=bool)
        axes[1, col].scatter(*atoms[source, :2].T, s=7, color=STYLES[0][0], alpha=.7)
        for ax in axes[:, col]:
            ax.set_aspect("equal")
            ax.set(xlim=(-.65, .65), ylim=(-.65, .65), xlabel="$x$")
        s.close()
    axes[0, 0].set_ylabel("$y$")
    axes[1, 0].set_ylabel("$y$")
    colorbar = fig.colorbar(image, ax=axes[0].tolist(), label="Total field magnitude", shrink=.85)
    colorbar.solids.set_rasterized(False)
    fig.savefig(out / "fig_exp_scatter_fields.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(7.8, 9.6), layout="constrained", height_ratios=[1, 1, 1, .8])
    for i, geom in enumerate(("star", "kite", "cluster")):
        subset = [g for g in groups if g["configuration"]["geometry"] == geom and g["configuration"]["k"] == 80
                  and g["configuration"]["angle"] == angles[geom]]
        draw_pareto(axes[i], subset, SCATTER_NAMES["en"], "rel_hk1", r"Relative $H_k^1$ error")
        control = compact_profile(geom, "matched-fixed")
        fast = compact_profile(geom, chosen_variants[geom])
        for ax, metric, row in ((axes[i, 1], "time_total_s", fast), (axes[i, 1], "time_total_s", control)):
            ax.loglog(median_value(row, metric), median_value(row, "rel_hk1"), marker="*" if row is fast else "x",
                      color="#692c72" if row is fast else "#c36d27", ms=7., linestyle="none",
                      label="Compact coupled" if row is fast else "Compact fixed")
        for ax in axes[i]:
            ax.set_title(GEOMETRIES["en"][geom])
            ref = median_value(subset[0], "ref_diff")
            ax.axhline(ref, ls=":", lw=.8, color="black", label=r"$Q_7$ mesh gap")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False, fontsize=7)
    phase_names = ("Assembly", "Selection", "Solve")
    metric_names = ("time_assemble_s", "time_select_s", "time_solve_s")
    comparison = ("fixed_corrected", "coverage", "coupled", "joint")
    names = ("Fixed", "Coverage", "Coupled", "Joint")
    for i, geometry in enumerate(("star", "kite")):
        ax = axes[3, i]
        choices = [next(g for g in groups if g["configuration"]["geometry"] == geometry
                        and g["configuration"]["k"] == 80 and g["configuration"]["angle"] == angles[geometry]
                        and g["configuration"]["method"] == method and g["configuration"]["budget"] == 180)
                   for method in comparison]
        baseline = np.zeros(len(choices))
        for j, (label, field) in enumerate(zip(phase_names, metric_names)):
            segment = [median_value(g, field) for g in choices]
            ax.bar(names, segment, bottom=baseline, color=STYLES[j][0], label=label)
            baseline += segment
        ax.set(title=GEOMETRIES["en"][geometry] + " at 180 columns", ylabel="Fit time (s)")
    axes[3, 0].legend(frameon=False, fontsize=6.5)
    fig.savefig(out / "fig_exp_scatter_cost.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.9, 3.15), layout="constrained")
    data = certificate["runs"][0]
    records = data["measurements"]
    columns = [r["dof"] for r in records]
    ax.semilogy(columns, [r["absolute_hk1"] for r in records], "o-", color=STYLES[0][0], label=r"Error: $H_k^1$")
    ax.semilogy(columns, [r["eta"] for r in records], "s-", color=STYLES[1][0], label="Certified upper bound")
    ax.axhline(data["configuration"]["tolerance"], linestyle=":", c="#555555", label="Prescribed tolerance")
    ax.set(xlabel="Accepted columns", ylabel=r"Absolute $H_k^1$ scale")
    ax.legend(frameon=False)
    ax.grid(which="major", color="#dddddd", linewidth=.6)
    fig.savefig(out / "fig_exp_scatter_certificate.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--mechanism-only", action="store_true")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    mechanisms(load_results(args.results / "exp_mechanisms_final.json"), args.figures)
    if not args.mechanism_only:
        scattering(load_results(args.results / "exp_complex_scatter.json"), load_results(args.results / "exp_scatter_depth_validation.json"),
                   load_results(args.results / "exp_fem_scatter.json"),
                   load_results(args.results / "exp_star_certificate.json"),
                   load_results(args.results / "exp_scatter_geometry_validation.json"),
                   args.results / "cicp_validation" / "field", args.figures)


if __name__ == "__main__":
    main()
