"""Generate the revised CiCP tables and plots from the archived server results."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def stat(rows, key):
    return median(row[key] for row in rows)


def number(value):
    if value == 0:
        return "$0$"
    if 0.01 <= value < 1000.:
        return f"{chr(36)}{value:.3g}{chr(36)}"
    base, exponent = f"{value:.2e}".split("e")
    return rf"{chr(36)}{base}\times 10^{{{int(exponent)}}}{chr(36)}"


def table(path, caption, label, headings, rows, *, column_sep=3):
    form = "l" + "r" * (len(headings) - 1)
    lines = [
        r"\begin{table}[!htbp]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        r"\small", f"\\setlength{{\\tabcolsep}}{{{column_sep:g}pt}}", f"\\begin{{cicptabular}}{{@{{}}{form}@{{}}}}",
        r"\hline", " & ".join(headings) + r" \\", r"\hline",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend((r"\hline", r"\end{cicptabular}", r"\end{table}", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


def transport_table(data, output, language):
    chinese = language == "cn"
    levels = [(1, eps) for eps in (0.01, 0.002, 0.0005)] + [(2, eps) for eps in (0.001, 0.0001)]
    methods = ("uniform", "adaptive", "layer")
    labels = (("均匀高斯", "残差高斯", "残差与层函数") if chinese
              else ("Uniform Gaussian", "Residual Gaussian", "Residual + layer"))
    if any(r["method"] == "layer_modes" for r in data):
        methods += ("layer_modes",)
        labels += ("加密层字典" if chinese else "Refined layer modes",)
    rows = []
    for dim, eps in levels:
        name = rf"1D, $\mathrm{{Pe}}={round(1. / eps)}$" if dim == 1 else rf"2D, $\varepsilon={number(eps)[1:-1]}$"
        for i, (method, label) in enumerate(zip(methods, labels)):
            selected = [r["history"][-1] for r in data if r["eps"] == eps and r["method"] == method]
            rows.append((name if i == 0 else "", label, f'{stat(selected, "columns"):g}',
                         number(stat(selected, "l2")), number(stat(selected, "energy")),
                         number(stat(selected, "seconds"))))
    heading = (
        ("算例", "候选生成", "接纳列数", "$L^2$", "加权误差", "时间 (s)") if chinese else
        ("Problem", "Candidates", "Columns", "$L^2$", "Weighted error", "Time (s)")
    )
    caption = (
        "解析出流层实验。取四个种子的中位数。预算上限为一维 72 列和二维 180 列。时间含候选生成、组装和增量 QR。" if chinese else
        "Manufactured outflow layers. Medians over four seeds. The column caps are 72 in 1D and 180 in 2D. Time includes proposal generation, assembly, and incremental QR."
    )
    table(output / f"rev2_transport_{language}.tex", caption, "tab:rev2-transport", heading, rows)


def wave_table(data, output, language):
    chinese = language == "cn"
    rows = []
    for k in sorted({r["k"] for r in data}):
        runs = [[r["history"][-1] for r in data if r["k"] == k and r["method"] == m]
                for m in ("uniform", "residual", "index_residual")]
        rows.append((str(k), *(number(stat(r, "l2")) for r in runs),
                     number(stat(runs[-1], "relative_test_residual")),
                     number(stat(runs[-1], "seconds"))))
    heading = (
        ("$k$", "均匀 Gabor", "残差 Gabor", "介质相位", "评估残差", "时间 (s)") if chinese else
        ("$k$", "Uniform Gabor", "Residual Gabor", "Index phase", "Test residual", "Time (s)")
    )
    caption = (
        "变折射率 Helmholtz 方程在 144 列时的结果。前三项为相对 $L^2$ 误差。评估残差及累计拟合时间对应介质相位组。各项为三个种子的中位数。" if chinese else
        "Variable-index Helmholtz at 144 columns. The first three data columns give relative $L^2$ errors. The test residual and cumulative fit time are for the index-phase strategy. Entries are medians over three seeds."
    )
    table(output / f"rev2_wave_{language}.tex", caption, "tab:rev2-wave", heading, rows)


def scatter_table(data, output, language):
    chinese = language == "cn"
    rows = []
    for case in data:
        h = {m: [r["history"][-1] for r in case["runs"] if r["method"] == m]
             for m in ("fixed_mfs", "sources", "dual")}
        h0, h1, h2 = h.values()
        geom = {"ellipse": "椭圆", "trilobe": "三叶形"}[case["geometry"]] if chinese else case["geometry"].title()
        ref_gap = max(r["reference_gap"]["rel_hk1"] for r in case["runs"])
        rows.append((geom, str(case["k"]), number(ref_gap),
                     *(number(stat(run, "rel_hk1")) for run in (h0, h1, h2)),
                     number(stat(h2, "inner_rms")),
                     number(stat(h2, "outer_rms_over_k")),
                     f'{stat(h0, "seconds"):.2f} / {stat(h2, "seconds"):.2f}'))
    heading = (
        ("区域", "$k$", "参考差", "MFS", "仅源", "混合", "内迹 RMS", "外 RMS$/k$", "时间 (s)") if chinese else
        ("Geometry", "$k$", "Ref. gap", "MFS", "Sources", "Hybrid", "Trace RMS", "Outer RMS$/k$", "Time (s)")
    )
    caption = (
        "双边界散射。列数上限为 168，场误差为相对 $H_k^1$ 误差。参考差取两个入射角下的最大相邻网格差。RMS 对应混合字典。时间分别为固定 MFS 的单次拟合及混合方法的累计增广拟合。误差和时间取中位数。" if chinese else
        "Two-boundary scattering. The cap is 168 columns and field errors are relative $H_k^1$. The reference gap is the maximum intergrid difference over both angles. The RMS values are for the hybrid. Times are for one fixed MFS fit and cumulative hybrid enrichment. Errors and times are medians."
    )
    table(output / f"rev2_scatter_{language}.tex", caption, "tab:rev2-scatter", heading, rows)


def plot_scatter(data, output):
    colors = {"dual": "#125D83", "sources": "#96521C", "fixed_mfs": "#5C526F"}
    labels = {"dual": "Hybrid", "sources": "Adaptive sources", "fixed_mfs": "Fixed MFS"}
    styles = {"dual": ("o", "-"), "sources": ("s", "--"), "fixed_mfs": ("^", ":")}
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.24})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), layout="constrained")
    for ax, name in zip(axes, ("ellipse", "trilobe")):
        case = next(row for row in data if row["geometry"] == name and row["k"] == 80)
        for method, marker_style in styles.items():
            group = [r["history"] for r in case["runs"] if r["method"] == method]
            error = np.asarray([[v["rel_hk1"] for v in run] for run in group])
            dims = [v["budget"] for v in group[0]]
            marker, style = marker_style
            ax.semilogy(dims, np.median(error, axis=0), linestyle=style, marker=marker, ms=4,
                        color=colors[method], label=labels[method])
            lower, upper = np.quantile(error, [0.25, 0.75], axis=0)
            ax.fill_between(dims, lower, upper, color=colors[method], alpha=0.12)
        gap = max(row["reference_gap"]["rel_hk1"] for row in case["runs"])
        ax.axhline(gap, color="#5A5A5A", lw=0.9, linestyle="--", label="Reference gap")
        ax.set(title=name.capitalize(), xlabel="Column budget")
    axes[0].set_ylabel(r"Relative $H_k^1$ error")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(output / "fig_rev2_scatter.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    transport = load(args.results, "transport")
    wave = load(args.results, "helmholtz")
    scatter = load(args.results, "scattering")
    expected = {(g, k) for g in ("ellipse", "trilobe") for k in (45, 60, 80)}
    if {(r["geometry"], r["k"]) for r in scatter} != expected:
        raise ValueError("Missing scattering cases")
    for language in ("cn", "en"):
        transport_table(transport, args.figures, language)
        wave_table(wave, args.figures, language)
        scatter_table(scatter, args.figures, language)
    plot_scatter(scatter, args.figures)


if __name__ == "__main__":
    main()
