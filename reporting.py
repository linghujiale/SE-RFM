"""Common formatting and Pareto panels for the numerical benchmarks."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.report_cicp_rev2 import number, table


plt.rcParams["pdf.fonttype"] = 42

STYLES = (("#0068A0", "o"), ("#A6531B", "s"), ("#007860", "^"), ("#7D4673", "D"),
          ("#4E4E4E", "v"), ("#A17711", "P"), ("#327488", "X"))


def load_results(path):
    return json.loads(path.read_text(encoding="utf-8"))


def median_value(group, metric):
    return group["statistics"][metric]["median"]


def bilingual_table(directory, name, captions, headings, rows, *, column_sep=3):
    for language in ("en", "cn"):
        if len(headings[language]) != len(rows[language][0]):
            raise ValueError("Wrong number of columns")
        table(directory / f"exp_{name}_{language}.tex", captions[language], f"tab:exp-{name}",
              headings[language], rows[language], column_sep=column_sep)


def draw_pareto(axes, groups, method_names, error, error_label):
    for index, (method, label) in enumerate(method_names.items()):
        candidates = [g for g in groups if g["configuration"]["method"] == method]
        color, marker = STYLES[index % len(STYLES)]
        for ax, metric, xlabel in zip(axes, ("dof", "time_total_s"), ("Degrees of freedom", "Fit time (s)")):
            points = sorted((median_value(g, metric), median_value(g, error)) for g in candidates)
            if not points:
                continue
            frontier = []
            for x, y in points:
                if not frontier or y < frontier[-1][1]:
                    frontier.append((x, y))
            ax.loglog(*zip(*points), linestyle="none", marker=marker, color=color, ms=4, alpha=.65)
            ax.loglog(*zip(*frontier), color=color, lw=1.15, label=label, marker=marker, ms=4)
            ax.set_xlabel(xlabel)
            ax.grid(which="major", color="#dddddd", linewidth=.6)
    axes[0].set_ylabel(error_label)


def smoke_report(source, output):
    data = load_results(source)
    output.mkdir(parents=True, exist_ok=True)
    bilingual_table(output, "instrumentation", {"en": "Benchmark instrumentation test.", "cn": "基准计量核验。"},
                    {"en": ("Method", "Degrees of freedom", "Relative error"), "cn": ("方法", "自由度", "相对误差")},
                    {lang: [(g["configuration"]["method"], "4", number(median_value(g, "rel_h1")))
                            for g in data["aggregate"]] for lang in ("en", "cn")})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), layout="constrained")
    draw_pareto(axes, data["aggregate"], {"qr": "QR", "svd": "SVD"}, "rel_h1", r"Relative $H^1$ error")
    axes[0].legend(frameon=False)
    fig.savefig(output / "fig_instrumentation.pdf")
    plt.close(fig)
