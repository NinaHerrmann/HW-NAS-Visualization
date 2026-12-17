import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import matplotlib as mpl
import matplotlib.colors as mcolors

# Load data
sizes = pd.read_csv("data/rawfilesize.csv", sep=";")
acc = pd.read_csv("data/ImageNet16-120_results.csv", sep=",", index_col=False)

df = acc.merge(sizes.drop(columns="dataset"), on=["idx", "seed", "quant_type"], how="inner")
markers = {"int8": "o", "mixed": "o", "fp32": "^"}

# Create one figure with three subplots side-by-side
fig, axes = plt.subplots(ncols=1, figsize=(8, 6))

# ---------- Subplot 0: Test vs Eval accuracy (hexbin) ----------
# Define colors for each group (use colormaps that work well when overlaid)

hex_cmaps = {"int8": "Reds", "mixed": "Blues", "fp32": "Oranges"}  # changed to Oranges
alphas = {"int8": 0.5, "mixed": 0.5, "fp32": 0.7}                 # higher alpha for fp32

legend_handles = []

# ---------- Subplot 1: size vs eval_acc (colored by test_acc) ----------
for q, g in df.groupby("quant_type"):
    sc1 = axes.scatter(g["size"], g["test_acc"],
                          c=g["eval_acc"],
                          marker=markers.get(q, "x"),
                          cmap="plasma",
                          vmin=df["eval_acc"].min(),
                          vmax=df["eval_acc"].max(),
                          alpha=0.6, s=10, label=q)
axes.set_xlabel("model size")
axes.set_ylabel("Test Accuracy (%)")
# axes.legend(title="quant_type")

# Colorbar for subplot 1
cb1 = fig.colorbar(sc1, ax=axes, label="Evaluation Accuracy %")
cb1.ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
cb1.ax.yaxis.set_minor_formatter(ticker.ScalarFormatter())

# Pareto front: smaller size and higher eval_acc are better
d = df.sort_values(["size", "eval_acc"], ascending=[True, False])
front = d[d["eval_acc"] > d["eval_acc"].cummax().shift(fill_value=-1)]
axes.step(front["size"], front["eval_acc"], where="post", color="red", lw=1)

d = df.sort_values(["size", "test_acc"], ascending=[True, False])
front = d[d["test_acc"] > d["test_acc"].cummax().shift(fill_value=-1)]
axes.step(front["size"], front["test_acc"], where="post", color="blue", lw=1)
axes.grid(alpha=0.3)


plt.tight_layout()
plt.savefig("../figures/ImageNet/combine_size_acc.png", dpi=200)


pivot_test = acc.pivot_table(index=["idx", "seed"], columns="quant_type", values="test_acc")
pivot_eval = acc.pivot_table(index=["idx", "seed"], columns="quant_type", values="eval_acc")

# Drop rows that don't have all three types (optional: keep only complete triples)
pivot_test = pivot_test.dropna(subset=["fp32", "mixed", "int8"])
pivot_eval = pivot_eval.loc[pivot_test.index]  # align eval to same rows

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# ---------- Left: test_acc comparison ----------
i = 0
hex_cmaps = {"Eval": "viridis", "Test": "plasma"}
alphas = {"mixed": 1, "int8": 1}   # higher alpha → less blending
i = 0
for m_name, metric  in {'Eval': pivot_eval, 'Test': pivot_test}.items():
    for g in ['mixed', 'int8']:
        ax = axes[i]
        cmap = mpl.colormaps[hex_cmaps[m_name]]
        lim = [min(metric.min().min(), 0), max(metric.max().max(), 1)]
        ax.plot(lim, lim, 'k--', alpha=0.5, label="fp32 = other")
        hb = ax.hexbin(metric["fp32"], metric[g],
                       gridsize=30,
                       cmap=cmap,
                       alpha=alphas[g],
                       mincnt=1,
                       linewidths=0.1)
        legend_handles.append(Patch(color=cmap(0.9), label=g))

        ax.set_title(f"{m_name} Accuracy: FP32 vs {g}")
        ax.set_xlabel(f"FP32 {m_name} Accuracy (%)")
        ax.grid(alpha=0.3)

        ax.set_ylabel(f"{g} Quantization Test Accuracy (%)")
        i = i+1


plt.tight_layout()
plt.savefig("../figures/ImageNet/fp32_vs_others.png", dpi=200)

# TODO vs. MACs and total ops from ops_result