#!/usr/bin/env python3
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(HERE, "results", "l1_sweep.csv")

rows = []
with open(CSV) as f:
    for r in csv.DictReader(f):
        rows.append(r)

kernels = ["naive", "tiled"]
VLS = sorted({int(r["vl_bits"]) for r in rows})
L1DS = sorted({int(r["l1d_kb"]) for r in rows})

def cell(kernel, vl_bits, l1d_kb, col, cast=float):
    for r in rows:
        if (r["kernel"] == kernel and int(r["vl_bits"]) == vl_bits
                and int(r["l1d_kb"]) == l1d_kb):
            return cast(r[col])
    return float("nan")

fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
cmap = plt.cm.viridis(np.linspace(0, 0.9, len(L1DS)))
for pi, k in enumerate(kernels):
    ref = cell(k, VLS[0], L1DS[0], "cycles")
    for ci, l1 in enumerate(L1DS):
        cyc = [cell(k, vl, l1, "cycles") for vl in VLS]
        ax[pi].plot(VLS, [ref / c for c in cyc], "o-", color=cmap[ci],
                    label=f"L1D={l1}kB")
    ax[pi].plot(VLS, [v / VLS[0] for v in VLS], "k--", alpha=0.5,
                label="ideal (from 16kB,128-bit)")
    ax[pi].set_title(f"{k} kernel")
    ax[pi].set_xscale("log", base=2)
    ax[pi].set_xticks(VLS)
    ax[pi].set_xticklabels([str(v) for v in VLS])
    ax[pi].set_xlabel("SVE vector length (bits)")
    ax[pi].grid(True, alpha=0.3)
    ax[pi].legend(fontsize=8)
ax[0].set_ylabel(f"speedup over 128-bit @ {L1DS[0]}kB L1D")
fig.suptitle("Speedup vs vector length, by L1D size  (256x256x256, L2=256kB)")
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(HERE, "results", "l1_speedup.png"), dpi=130)
print("wrote results/l1_speedup.png")

def heatmap(ax, k, col, title, fmt, cmap_name):
    grid = np.array([[cell(k, vl, l1, col) for vl in VLS] for l1 in L1DS])
    im = ax.imshow(grid, aspect="auto", cmap=cmap_name, origin="lower")
    ax.set_xticks(range(len(VLS)))
    ax.set_xticklabels([str(v) for v in VLS])
    ax.set_yticks(range(len(L1DS)))
    ax.set_yticklabels([f"{l}kB" for l in L1DS])
    ax.set_xlabel("vector length (bits)")
    ax.set_ylabel("L1D size")
    ax.set_title(title)
    for i in range(len(L1DS)):
        for j in range(len(VLS)):
            ax.text(j, i, fmt.format(grid[i, j]), ha="center", va="center",
                    color="white", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046)

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
heatmap(ax[0, 0], "naive", "l1d_missrate", "naive: L1D miss rate", "{:.2f}", "magma")
heatmap(ax[0, 1], "tiled", "l1d_missrate", "tiled: L1D miss rate", "{:.2f}", "magma")
heatmap(ax[1, 0], "naive", "ipc", "naive: IPC", "{:.2f}", "viridis")
heatmap(ax[1, 1], "tiled", "ipc", "tiled: IPC", "{:.2f}", "viridis")
fig.suptitle("Bottleneck map: L1D miss rate (top) and IPC (bottom) over VL x L1D")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(HERE, "results", "l1_heatmaps.png"), dpi=130)
print("wrote results/l1_heatmaps.png")
