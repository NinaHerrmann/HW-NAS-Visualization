import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.colors import BoundaryNorm
import numpy as np
import os
# Load data

datasets = ['cifar10', 'ImageNet120']

for dataset in datasets:
    if not os.path.isdir(f"{dataset}/data/"):
        print(f'Folder "{dataset}/data/" does not exists, check if you are executing from results folder.')
        exit()
    if (not os.path.isfile(f"{dataset}/data/acc_results.csv")) or (not os.path.isfile(f"{dataset}/data/rawfilesize.csv")) or (not os.path.isfile(f"{dataset}/data/ops_results_quant.csv")):
        print(f'"{dataset}/data/rawfilesize.csv" or "{dataset}/data/rawfilesize.csv" or "{dataset}/data/ops_results_quant.csv" does not exist.')
        exit()

    sizes = pd.read_csv(f"{dataset}/data/rawfilesize.csv", sep=";")
    acc = pd.read_csv(f"{dataset}/data/acc_results.csv", sep=";", index_col=False)

    df = acc.merge(sizes.drop(columns="dataset"), on=["idx", "seed", "quant_type"], how="inner")
    macs = pd.read_csv(f"{dataset}/data/ops_results_quant.csv", sep=";")
    macs = macs.dropna(subset=["quant_type"])
    df = df.merge(macs.drop(columns="dataset"), on=["idx", "seed", "quant_type"], how="inner")

    markers = {"int8": "o", "mixed": "o", "fp32": "^"}


    hex_cmaps = {"int8": "Reds", "mixed": "Blues", "fp32": "Oranges"}  # changed to Oranges
    alphas = {"int8": 0.5, "mixed": 0.5, "fp32": 0.7}                 # higher alpha for fp32

    legend_handles = []
    for col in ['macs', 'total_ops', 'size']:
        fig, axes = plt.subplots(ncols=1, figsize=(8, 6))

        # ---------- Subplot 1: size vs eval_acc (colored by test_acc) ----------
        for q, g in df.groupby("quant_type"):
            sc1 = axes.scatter(g[col], g["test_acc"],
                                  c=g["eval_acc"],
                                  marker=markers.get(q, "x"),
                                  cmap="plasma",
                                  vmin=df["eval_acc"].min(),
                                  vmax=df["eval_acc"].max(),
                                  alpha=0.6, s=10, label=q)
        axes.set_xlabel(col)
        axes.set_ylabel("Test Accuracy (%)")

        # Colorbar for subplot 1
        cb1 = fig.colorbar(sc1, ax=axes, label="Evaluation Accuracy %")
        cb1.ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        cb1.ax.yaxis.set_minor_formatter(ticker.ScalarFormatter())

        # Pareto front: smaller size and higher eval_acc are better
        d = df.sort_values([col, "eval_acc"], ascending=[True, False])
        front = d[d["eval_acc"] > d["eval_acc"].cummax().shift(fill_value=-1)]
        print(f'{dataset}: Number of point on the Pareto Front evaluation when comparing accuracy and {col}: {len(front)}')
        axes.step(front[col], front["eval_acc"], where="post", color="red", lw=1)

        d = df.sort_values([col, "test_acc"], ascending=[True, False])
        front = d[d["test_acc"] > d["test_acc"].cummax().shift(fill_value=-1)]
        print(f'{dataset}: Number of point on the Pareto Front Test when comparing accuracy and {col}: {len(front)}\n')
        axes.step(front[col], front["test_acc"], where="post", color="blue", lw=1)
        axes.grid(alpha=0.3)


        plt.tight_layout()
        plt.savefig(f"figures/{dataset}/combine_{col}_acc.png", dpi=200)

    pivot_test = acc.pivot_table(index=["idx", "seed"], columns="quant_type", values="test_acc")
    pivot_eval = acc.pivot_table(index=["idx", "seed"], columns="quant_type", values="eval_acc")

    # Drop rows that don't have all three types (optional: keep only complete triples)
    pivot_test = pivot_test.dropna(subset=["fp32", "mixed", "int8"])
    pivot_eval = pivot_eval.loc[pivot_test.index]  # align eval to same rows
    metrics = {'Eval': pivot_eval, 'Test': pivot_test}
    groups = ['mixed', 'int8']
    cols = ['fp32'] + groups

    # Same axis range everywhere, so hexagons have the same size in every panel
    lo = min(min(m[cols].min().min() for m in metrics.values()), 0)
    hi = max(max(m[cols].max().max() for m in metrics.values()), 1)
    extent = (lo, hi, lo, hi)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), constrained_layout=True)

    hbs = []
    panels = [(m_name, metric, g) for m_name, metric in metrics.items() for g in groups]
    for ax, (m_name, metric, g) in zip(axes, panels):
        ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.5, label="fp32 = other")
        hb = ax.hexbin(metric["fp32"], metric[g],
                       gridsize=20, extent=extent, mincnt=1,
                       linewidths=0.1, edgecolors='face')
        hbs.append(hb)

        ax.set_title(f"{m_name} Accuracy: FP32 vs {g}")
        ax.set_xlabel(f"FP32 {m_name} Accuracy (%)")
        ax.set_ylabel(f"{g} {m_name} Accuracy (%)")   # was always "Test" before
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)

    # ---------- shared, discrete colour scale ----------
    max_count = int(max(hb.get_array().max() for hb in hbs))

    nice = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    edges = [e for e in nice if e <= max_count] + [max_count + 1]
    labels = [f"{a}" if b - a == 1 else f"{a}–{b-1}" for a, b in zip(edges[:-1], edges[1:])]
    bounds = np.array(edges) - 0.5            # half-integers: counts fall cleanly in bins

    cmap = mpl.colormaps['viridis'].resampled(len(labels))
    norm = BoundaryNorm(bounds, cmap.N)
    for hb in hbs:
        hb.set_cmap(cmap)
        hb.set_norm(norm)

    cb = fig.colorbar(hbs[0], ax=axes, shrink=0.9, pad=0.01)
    cb.set_ticks((bounds[:-1] + bounds[1:]) / 2)
    cb.set_ticklabels(labels)
    cb.set_label("number of runs per hexagon")

    # ---------- optional: write the count in each hexagon ----------
    ANNOTATE = True
    if ANNOTATE:
        for ax, hb in zip(axes, hbs):
            for (x, y), c in zip(hb.get_offsets(), hb.get_array()):
                ax.text(x, y, int(c), ha='center', va='center', fontsize=5,
                        color='white' if norm(c) < cmap.N / 2 else 'black')

    plt.savefig(f"figures/{dataset}/fp32_vs_others.png", dpi=200)

