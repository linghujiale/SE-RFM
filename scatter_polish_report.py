"""Check the polished scattering results and regenerate Table 7 and Figures 4–6."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.exp_robin_scatter import JointImpedanceDictionary
from .bench import SEEDS
from .phase1_report import GEOMETRIES, SCATTER_NAMES
from .reporting import STYLES, bilingual_table, draw_pareto, load_results, median_value, number
from .scatter import INCIDENCES, SCATTER_CASES, SCATTER_METHODS
from .scatter_fem import incident
from .scatter_geometry import RADIUS, domain, periodic_grid


def report_measurement(groups):
    data = {}
    for group in groups:
        c = group["configuration"]
        data[c["geometry"], c["k"], c["angle"], c["method"], c["budget"]] = group
    return data


def audit(scatter, fem, certificate, timing):
    data = report_measurement(scatter["aggregate"])
    raw = {}
    grid = {}
    for run in scatter["runs"]:
        c = run["configuration"]
        key = c["geometry"], c["k"], c["angle"]
        row = run["measurements"][0]
        info = tuple(row[f"{kind}_grid"]["sha256_float64"] for kind in ("fit", "probe", "evaluation"))
        if info != grid.setdefault(key,info) or info[2] in info[:2]:
            raise ValueError(f"Unmatched or overlapping grids in {key}")
        if set(run["thread_limits"].values()) != {"1"} or run["precision"] != "float64/complex128":
            raise ValueError(f"Invalid precision evidence in {key}")
        raw[(*key,c["method"],c["seed"])] = {r["budget"]: r for r in run["measurements"]}
    expected = {(g,k,a,m,s) for g,ks in SCATTER_CASES.items() for k in ks for a in INCIDENCES
                for m in SCATTER_METHODS for s in SEEDS}
    if set(raw) != expected or len(scatter["runs"]) != len(expected):
        raise ValueError("Incomplete matched scattering suite")
    gap = {str(a): [raw["cluster",80,a,"joint",s][360] for s in SEEDS] for a in INCIDENCES}
    at_180 = []
    for g in SCATTER_CASES:
        for a in INCIDENCES:
            akey = (g,80,a)
            f = data[(*akey,"fixed_corrected",180)]
            c = data[(*akey,"coupled",180)]
            j = data[(*akey,"joint",180)]
            at_180.append(dict(geometry=g,angle=a,ref_diff=median_value(f,"ref_diff"),
                               fixed=cost(f), coupled=cost(c), joint=cost(j),
                               error_gain=median_value(f,"rel_hk1")/median_value(c,"rel_hk1")))
    matches = {}
    for g in SCATTER_CASES:
        for deg in ("q3","q5"):
            found = []
            for group in fem["aggregate"]:
                conf = group["configuration"]
                if conf["geometry"] != g or conf["method"] != deg:
                    continue
                a = conf["angle"]
                k = conf["k"]
                control = cost(group)
                for budget in (120,160,180,240,320,360):
                    for m in ("coupled","joint"):
                        t = data[g,k,a,m,budget]
                        method = cost(t)
                        resolution = median_value(t,"ref_diff")
                        resolved = control["error"]-method["error"] > 2*resolution
                        gains = {metric: control[metric]/method[metric] for metric in ("dof","seconds","rss")}
                        if resolved:
                            found.append(dict(k=k,angle=a,budget=budget,method=m,fem=control,adaptive=method,
                                              ref_diff=resolution,ratios=gains))
            matches[g,deg] = sorted(found,key=lambda row:min(row["ratios"].values()),reverse=True)
    cert = {(r["configuration"]["legacy_lift"],r["configuration"]["seed"]): r["measurements"]
            for r in certificate["runs"]}
    cert_results = []
    for seed in SEEDS:
        old, new = cert[True,seed], cert[False,seed]
        indices = {row["dof"]:row for row in old}
        gains = [indices[r["dof"]]["eta"]/r["eta"] for r in new]
        cert_results.append(dict(seed=seed, old_stop=old[-1]["dof"], stop=new[-1]["dof"],
                                 same_budget_gains=gains, error=new[-1]["absolute_hk1"],
                                 bound=new[-1]["eta"], effectivity=new[-1]["effectivity"],
                                 valid=all(r["eta"]>r["absolute_hk1"] for r in new) and new[-1]["certified_stop"]))
    score_raw = {(r["configuration"]["geometry"],r["configuration"]["method"],r["configuration"]["seed"],
                  r["configuration"]["rank_one_scoring"]): r["measurements"] for r in timing["runs"]}
    score_ratios, score_equiv = {}, []
    for g in SCATTER_CASES:
        for m in ("coupled","joint"):
            pairs = [(score_raw[g,m,s,False],score_raw[g,m,s,True]) for s in SEEDS]
            score_ratios[f"{g}-{m}"] = [a[-1]["time_select_s"]/b[-1]["time_select_s"] for a,b in pairs]
            score_equiv.extend(abs(x["rel_hk1"]-y["rel_hk1"]) for a,b in pairs for x,y in zip(a,b))
    checks = dict(cluster_joint_all_seeds=all(max(z["rel_hk1"] for z in rows) <= 2.e-5 and
                                               np.median([z["rel_hk1"] for z in rows]) <= 1.e-5 and
                                               all(z["independent_modes"]>0 and z["dof"]==360 for z in rows)
                                               for rows in gap.values()),
                  certified=all(r["valid"] and r["stop"]<=r["old_stop"] for r in cert_results) and bool(
                            np.median([r["stop"] for r in cert_results]) < np.median([r["old_stop"] for r in cert_results])),
                  meaningful_fixed_comparison=all(any(v["geometry"]==g and v["error_gain"]>=15 for v in at_180)
                                                  for g in SCATTER_CASES),
                  finite_element_comparison=all(any(v["ratios"]["dof"]>=200 and v["ratios"]["seconds"]>=30 and
                                                    v["ratios"]["rss"]>=10 for v in rows) for rows in matches.values()),
                  selection_speed=float(np.median([v for rows in score_ratios.values() for v in rows]))>=2.,
                  selection_agreement=max(score_equiv)<1e-6)
    return dict(passes=all(checks.values()),checks=checks,coupled_at_180=at_180,
                gap={a: [{key:r[key] for key in ("rel_hk1","ref_diff","inner_rms","outer_rms_over_k","independent_modes")}
                         for r in rows] for a,rows in gap.items()},
                fem_matches={f"{g}-{degree}": ([r for r in rows if r["ratios"]["dof"]>=200 and
                    r["ratios"]["seconds"]>=30 and r["ratios"]["rss"]>=10] or rows)[:3] for (g,degree),rows in matches.items()},
                certificate=cert_results,selection_gain=score_ratios,max_field_difference=max(score_equiv))


def cost(group):
    return {name:median_value(group,field) for name,field in dict(error="rel_hk1",dof="dof",
                                                              seconds="time_total_s",rss="peak_rss_mib").items()}


def tables(directory, scatter, fem):
    data = report_measurement(scatter["aggregate"])
    rows = {lang:[] for lang in ("en","cn")}
    gaps = []
    metrics = ("dof","rel_hk1","inner_rms","outer_rms_over_k","time_total_s","peak_rss_mib")
    for g in SCATTER_CASES:
        key = (g,80,.30)
        gap = median_value(data[(*key,"fixed_corrected",180)],"ref_diff")
        gaps.append(number(gap))
        for m in SCATTER_METHODS:
            for cap in (180,) if m in ("outgoing","coverage") else (180,360):
                r = data[(*key,m,cap)]
                values = [number(median_value(r,x)) for x in metrics]
                if median_value(r,"rel_hk1") <= gap:
                    values[1] += r"$^{\dagger}$"
                for lang in rows:
                    name = ({"fixed_corrected":"Fixed corr. MFS","coverage":"Coverage"}.get(m,SCATTER_NAMES[lang][m])
                            if lang=="en" else SCATTER_NAMES[lang][m])
                    region = g.capitalize() if lang=="en" else GEOMETRIES[lang][g]
                    rows[lang].append((region if m=="outgoing" else "",name,*values))
        by_degree = [min((v for v in fem["aggregate"] if tuple(v["configuration"][x] for x in ("geometry","k","angle","method"))
                          == (*key,method)),key=lambda row:row["configuration"]["h"]) for method in ("q3","q5")]
        for degree, result in zip((3, 5), by_degree):
            values = [number(median_value(result, field)) for field in metrics]
            for lang in rows:
                method = "FEM" if lang == "en" else "有限元"
                rows[lang].append(("", rf"$Q_{degree}$ {method}", *values))
    bilingual_table(directory,"scatter",
                    {"en": rf"Scattering at $k=80$ and incidence $0.30$ under common source collocation. FEM shows the finest mesh of each degree. The $Q_7$ intermesh differences are {', '.join(gaps)} for star, kite and cluster. The mark $\dagger$ indicates an error within the difference between the two reference solutions.",
                     "cn": rf"波数 $k=80$、入射角 $0.30$ 下的散射。各源法共用拟合配点，有限元取各阶最细网格。三种几何的 $Q_7$ 网格差依次为 {'、'.join(gaps)}。$\dagger$ 表示误差落在两级参考解的差值范围内。"},
                    {"en": ("Shape","Method","DOF","Rel. $H_k^1$","Dirichlet RMS","Outer RMS/$k$","Fit (s)","RSS (MiB)"),
                     "cn": ("几何","方法","DOF","相对 $H_k^1$","内边界 RMS","外 RMS/$k$","拟合 (s)","RSS (MiB)")},
                    rows,column_sep=1.5)


def total_field(geometry, data_dir, spec, size):
    centers = np.linspace(-RADIUS+RADIUS/size, RADIUS-RADIUS/size,size)
    points = np.column_stack([v.ravel() for v in np.meshgrid(centers,centers,indexing="xy")])
    curves = domain(geometry)
    active = np.linalg.norm(points,axis=1)<RADIUS
    for c in curves:
        active &= ~c.contains(points)
    active_ids = np.flatnonzero(active)
    values = np.full(len(points),np.nan)
    with np.load(data_dir/f"{geometry}-80-0.3-joint-71.npz") as raw:
        atoms,coef = raw["atoms"],raw["coefficients"]
    m = JointImpedanceDictionary(80,spec["modal_cutoff"],spec["modal_order"],fast_table=True)
    source = np.isnan(atoms[:,2])
    indices = atoms[~source,2].astype(int)+m.order
    span = m.order-m.cutoff
    for start in range(0,len(active_ids),384):
        ids = active_ids[start:start+384]
        xy = points[ids]
        bessel = m.regular.evaluate(*xy.T)
        field = m.sources.traces(*xy.T,atoms[source,:2],bessel[:,span:-span]) @ coef[source]
        field += bessel[:,indices] @ coef[~source]+incident(xy,80,.30)[:,0]
        values[ids] = abs(field)
    return np.ma.masked_invalid(values.reshape(size,size)), curves, atoms[source,:2]


def fields_plot(path, raw, data_dir):
    fig, ax = plt.subplots(2,3,figsize=(7.3,5.3),layout="constrained")
    grid_size = 152
    data = []
    for g in SCATTER_CASES:
        run = next(x for x in raw["runs"] if tuple(x["configuration"][q] for q in ("geometry","k","angle","method","seed"))
                   == (g,80,.30,"joint",71))
        data.append(total_field(g,data_dir,run["measurements"][-1],grid_size))
    centers = np.linspace(-RADIUS+RADIUS/grid_size,RADIUS-RADIUS/grid_size,grid_size)
    high = max(v.max() for v,_,_ in data)
    for j,(g,(v,curves,atoms)) in enumerate(zip(SCATTER_CASES,data)):
        color = ax[0,j].pcolormesh(centers,centers,v,cmap="viridis",vmin=0,vmax=high,shading="gouraud")
        ax[0,j].set_title(GEOMETRIES["en"][g])
        for boundary in curves:
            coords = boundary(periodic_grid(640))
            outline = np.vstack((coords, coords[0]))
            ax[1,j].plot(*outline.T,color=".15",lw=.8)
        ax[1,j].scatter(*atoms.T,s=4,color=STYLES[0][0],alpha=.76)
        for a in ax[:,j]:
            a.set(xlim=(-RADIUS,RADIUS),ylim=(-RADIUS,RADIUS),xlabel="$x$")
            a.set_aspect("equal")
    ax[0,0].set_ylabel("$y$")
    ax[1,0].set_ylabel("$y$")
    bar=fig.colorbar(color,ax=ax[0,:],label="Total field magnitude",shrink=.84)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    fig.savefig(path)
    plt.close(fig)


def cost_plot(path, groups):
    fig, axes = plt.subplots(4,2,figsize=(7.3,9.6),layout="constrained",height_ratios=[1,1,1,.8])
    for j,g in enumerate(SCATTER_CASES):
        cases = [r for r in groups if tuple(r["configuration"][x] for x in ("geometry","k","angle"))==(g,80,.30)]
        draw_pareto(axes[j],cases,SCATTER_NAMES["en"],"rel_hk1",r"Relative $H_k^1$ error")
        for ax in axes[j]:
            ax.set_title(GEOMETRIES["en"][g],loc="left")
            ax.axhline(median_value(cases[0],"ref_diff"),ls=":",lw=.8,c=".25",label=r"$Q_7$ mesh gap")
    handles,labels=axes[0,1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False,fontsize=8)
    for j,g in enumerate(("star","kite")):
        selected=[]
        for method in ("fixed_corrected","coverage","coupled","joint"):
            selected.append(next(r for r in groups if tuple(r["configuration"][x] for x in
                ("geometry","k","angle","method","budget"))==(g,80,.30,method,180)))
        bottom = np.zeros(4)
        for i,(field,label) in enumerate(zip(("assemble","select","solve"),("Assembly","Selection","Solve"))):
            part = [median_value(r,f"time_{field}_s") for r in selected]
            axes[3,j].bar(("Fixed","Coverage","Coupled","Joint"),part,bottom=bottom,
                          color=STYLES[i][0],label=label)
            bottom += part
        axes[3,j].set(title=GEOMETRIES["en"][g]+" at 180 columns",ylabel="Fit time (s)")
    axes[3,0].legend(frameon=False,fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def certificate_plot(path, data):
    fig, ax = plt.subplots(figsize=(6.35, 3.4), layout="constrained")
    groups = defaultdict(list)
    stops = defaultdict(list)
    for run in data["runs"]:
        if run["configuration"]["legacy_lift"]:
            continue
        for row in run["measurements"]:
            groups[row["dof"]].append(row)
        stop = run["measurements"][-1]
        stops[stop["dof"]].append(stop["eta"])
    common = [(dof, rows) for dof, rows in sorted(groups.items()) if len(rows) == len(SEEDS)]
    checkpoints = [dof for dof, _ in common]
    bound_color = "#21674f"
    ax.semilogy(checkpoints, [np.median([row["eta"] for row in rows]) for _, rows in common],
                marker="^", color=bound_color, label="Certified trace bound")
    ax.semilogy(checkpoints, [np.median([row["absolute_hk1"] for row in rows]) for _, rows in common],
                marker="o", color="#17658d", label=r"Independent $H_k^1$ error")
    ax.axhline(.05, ls="--", lw=1, color=".34", label="Tolerance")
    for dof, bounds in sorted(stops.items()):
        ax.semilogy([dof]*len(bounds), bounds, ls="none", marker="^", markersize=7,
                    mfc="white", mec=bound_color, zorder=4)
        ax.annotate(f"{len(bounds)}/{len(SEEDS)} stop", (dof, min(bounds)), xytext=(0, -11),
                    textcoords="offset points", ha="center", va="top", fontsize=8, color=bound_color)
    ax.set(xlim=(40, 320), xticks=sorted(groups), xlabel="Accepted columns", ylabel=r"Absolute $H_k^1$ scale")
    ax.grid(lw=.45, alpha=.32, which="major")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,required=True)
    cli.add_argument("--figures",type=Path,required=True)
    cli.add_argument("--qa",type=Path,required=True)
    args=cli.parse_args()
    scatter,fem,certificate,timing=[load_results(args.results/f"{stem}.json") for stem in
        ("exp_scatter_final","exp_fem_scatter_final","exp_star_certificate_polish","exp_scatter_rankone_final_timing")]
    gate=audit(scatter,fem,certificate,timing)
    (args.qa/"polish-step2-gate.json").write_text(json.dumps(gate,indent=2)+"\n",encoding="utf-8")
    tables(args.figures,scatter,fem)
    fields_plot(args.figures/"fig_exp_scatter_fields.pdf",scatter,args.results/"cicp_validation/field_polished")
    cost_plot(args.figures/"fig_exp_scatter_cost.pdf",scatter["aggregate"]+fem["aggregate"])
    certificate_plot(args.figures/"fig_exp_scatter_certificate.pdf",certificate)
    return 0 if gate["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
