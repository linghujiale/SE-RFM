"""Generate the bilingual three-dimensional benchmarks from the raw medians."""

import argparse
from pathlib import Path

from .poisson3d_problem import LEVELS
from .reporting import STYLES, bilingual_table, draw_pareto, load_results, median_value, number, plt


METHOD_NAMES = {
    "uniform": ("Uniform RFM", "均匀 RFM"),
    "pou": ("PoU-RFM", "PoU-RFM"),
    "coverage": ("Coverage RFM", "覆盖标记 RFM"),
    "adaptive": ("SE-RFM", "SE-RFM"),
    "q2_fem": (r"$Q_2$ FEM", r"$Q_2$ 有限元"),
}
SOLVER_NAMES = dict(svd="Truncated SVD", qr="Block QR", lsqr="LSQR", srht="SRHT–LSQR", count="CountSketch–LSQR")
TEX_SOLVER_NAMES = {key: value.replace("–", "--") for key, value in SOLVER_NAMES.items()}


def read_groups(directory, names):
    return [group for name in names for group in load_results(directory / f"{name}.json")["aggregate"]]


def group_key(row):
    cfg = row["configuration"]
    return cfg["profile"], cfg["method"], cfg.get("oversampling", 3.)


def final(groups):
    return [r for r in groups if r["configuration"]["budget"] == r["configuration"].get("m", r["configuration"]["budget"])]


def format_cells(row, fields):
    return tuple((f"{median_value(row, field):.0f}" if field == "dof" else number(median_value(row, field)))
                 if field in row["statistics"] else "---" for field in fields)


def feature_table(out, feature_groups, fem_groups, extra_groups):
    features = {(r["configuration"]["level"], r["configuration"]["method"]): r for r in final(feature_groups)}
    fits = {"en": [], "cn": []}
    for language, naming in (("en", 0), ("cn", 1)):
        for level in range(1, 4):
            for method in ("uniform", "pou", "coverage", "adaptive"):
                values = format_cells(features[level, method], ("dof", "rel_l2", "rel_h1", "time_total_s", "peak_rss_mib"))
                fits[language].append((str(level), METHOD_NAMES[method][naming], *values))
        for r in final(extra_groups):
            values = format_cells(r, ("dof", "rel_l2", "rel_h1", "time_total_s", "peak_rss_mib"))
            label = "SE-RFM, local rows" if language == "en" else "SE-RFM 局部加密"
            fits[language].append(("--", label, *values))
        for r in fem_groups:
            n = r["configuration"]["cells"]
            values = format_cells(r, ("dof", "rel_l2", "rel_h1", "time_total_s", "peak_rss_mib"))
            fits[language].append(("--", METHOD_NAMES["q2_fem"][naming] + rf" $(n_e={n})$", *values))
    bilingual_table(out, "poisson3d_rfm",
                    {"en": r"Four-peak Poisson problem on the unit cube. RFM entries are five-seed medians. FEM uses $n_e$ cells per axis, with sparse tensor assembly and direct tensor-product solves for $n_e\le24$, and Jacobi-preconditioned sparse tensor CG at $n_e=32$.",
                     "cn": r"单位立方体上的四尖峰泊松问题。RFM 项取五个配对种子的中位数。有限元每轴取 $n_e$ 个单元，$n_e\le24$ 时采用稀疏张量组装和直接求解，$n_e=32$ 时采用 Jacobi 预处理的稀疏张量 CG。"},
                    {"en": ("Level", "Method", "DOF", r"$e_{L^2}$", r"$e_{H^1}$", "Fit (s)", "RSS (MiB)"),
                     "cn": ("规模", "方法", "自由度", r"$e_{L^2}$", r"$e_{H^1}$", "拟合 (s)", "RSS (MiB)")},
                    fits, column_sep=2.5)


def solver_table(out, solver_groups):
    solvers = {group_key(r): r for r in final(solver_groups)}
    common = []
    for profile in ("1", "2", "3", "3S"):
        condition = number(median_value(solvers[profile, "svd", 3.], "cond2"))
        for method in SOLVER_NAMES:
            data = solvers[profile, method, 3.]
            metrics = format_cells(data, ("cond_lsqr", "iters", "relative_fit_residual", "rel_h1", "time_total_s", "peak_rss_mib"))
            common.append((profile, TEX_SOLVER_NAMES[method], condition, *metrics))
    note_en = r" All four cases use fused assembly. SVD solves at the final budget; the other solvers share checkpoints. CountSketch uses tolerances $10^{-6}$ at interim iterative solves and $2\times10^{-10}$ at the final solve."
    note_cn = r" 四档均使用融合组装。SVD 仅在最终列数时求解，其余方法使用相同的增广检查点。CountSketch 的中间迭代容差为 $10^{-6}$，末次容差为 $2\times10^{-10}$。"
    bilingual_table(out, "poisson3d_solvers",
                    {"en": (r"Solvers on identical ordered columns within each level. In 3S the last Gaussian column is replaced by a near neighbor of an earlier one. The original SVD gives $\kappa_2$, and LSQR estimates $\widehat\kappa$. Sketches use a factor of 3. Entries report medians over five paired seeds." + note_en),
                     "cn": (r"每档求解器使用相同的有序列。病态测试 3S 将最后一列替换为某个已有高斯特征列的近邻。$\kappa_2$ 由原矩阵 SVD 给出，$\widehat\kappa$ 由 LSQR 估计。草图法采用三倍过采样，取五个配对种子的中位数。" + note_cn)},
                    {"en": ("Level", "Solver", r"$\kappa_2$", r"$\widehat\kappa$", "Iter.", "Residual", r"$e_{H^1}$", "Time (s)", "RSS (MiB)"),
                     "cn": ("规模", "求解器", r"$\kappa_2$", r"$\widehat\kappa$", "步数", "拟合残差", r"$e_{H^1}$", "耗时 (s)", "RSS (MiB)")},
                    {"en": common, "cn": common}, column_sep=1.5)


def make_figure(out, feature_groups, solver_groups, fem_groups, extra_groups):
    fig = plt.figure(figsize=(7.4, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 6)
    axes = [fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:]),
            fig.add_subplot(grid[1, :3]), fig.add_subplot(grid[1, 3:])]
    draw_pareto(axes[:2], feature_groups + fem_groups + extra_groups, {key: pair[0] for key, pair in METHOD_NAMES.items()},
                "rel_h1", r"Relative $H^1$ error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=5, fontsize=7, frameon=False)
    solvers = {group_key(r): r for r in final(solver_groups)}
    entries = [n * m for n, m in LEVELS]
    for i, (method, label) in enumerate(SOLVER_NAMES.items()):
        levels = [solvers[j, method, 3.] for j in ("1", "2", "3")]
        color, marker = STYLES[i]
        for ax, field in zip(axes[2:], ("time_total_s", "peak_rss_mib")):
            s = [group["statistics"][field] for group in levels]
            ax.loglog(entries, [x["median"] for x in s], color=color, marker=marker, markersize=4, label=label)
            ax.fill_between(entries, [x["q25"] for x in s], [x["q75"] for x in s], color=color, alpha=.11)
    axes[2].set(xlabel="Matrix entries", ylabel="Cumulative time (s)")
    axes[3].set(xlabel="Matrix entries", ylabel="Peak RSS (MiB)")
    axes[2].legend(fontsize=6.5, frameon=False)
    zoom = axes[3].inset_axes([.13, .65, .41, .31])
    over = [1.5, 2., 3., 4.]
    for style, label, profile, marker in (("-", "L3", "3", "v"), ("--", "L3 stress", "3S", "x")):
        count_iters = [median_value(solvers[profile, "count", amount], "iters") for amount in over]
        zoom.plot(over, count_iters, style, color=STYLES[4][0], marker=marker, markersize=3,
                  linewidth=1, label=label)
    zoom.legend(fontsize=5, frameon=False)
    zoom.set(xlabel="Oversampling", ylabel="LSQR iters.")
    zoom.xaxis.label.set_size(6)
    zoom.yaxis.label.set_size(6)
    zoom.tick_params(labelsize=6)
    for ax in axes:
        ax.grid(which="major", alpha=.25)
    fig.savefig(out / "fig_exp_poisson3d.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--additional", help="Paired result stem for the added local-fit comparison")
    args = parser.parse_args()
    features = read_groups(args.results, ("exp_poisson3d_level1", "exp_poisson3d_upper"))
    solvers = read_groups(args.results, ("exp_poisson3d_unified",))
    fem = read_groups(args.results, ("exp_poisson3d_fem", "exp_poisson3d_fem_refined"))
    extra = read_groups(args.results, (args.additional,)) if args.additional else []
    args.figures.mkdir(parents=True, exist_ok=True)
    feature_table(args.figures, features, fem, extra)
    solver_table(args.figures, solvers)
    make_figure(args.figures, features, solvers, fem, extra)
