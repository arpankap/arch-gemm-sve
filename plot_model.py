#!/usr/bin/env python3
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bottleneck_model as bm

HERE = bm.HERE
R = bm.R

recs = bm.load_all()
tiled = [r for r in recs if r["kernel"] == "tiled"]
P, _ = bm.calibrate(tiled)

BOUND_COLORS = {"compute": "tab:green", "L1": "tab:blue",
                "L2": "tab:orange", "DRAM": "tab:red"}
BOUND_IDX = {"compute": 0, "L1": 1, "L2": 2, "DRAM": 3}

fig, ax = plt.subplots(figsize=(7, 7))
for r in recs:
    pred, label, _, _ = bm.predict(r, P)
    ax.scatter(r["cyc"], pred, c=BOUND_COLORS.get(label, "gray"),
               marker="o" if r["kernel"] == "tiled" else "x",
               alpha=0.8, s=40,
               edgecolors="none" if r["kernel"] == "tiled" else None)
lim = [4e5, 4e7]
ax.plot(lim, lim, "k-", alpha=0.4, label="perfect")
ax.plot(lim, [1.25 * x for x in lim], "k--", alpha=0.25, label="+/-25%")
ax.plot(lim, [0.75 * x for x in lim], "k--", alpha=0.25)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("measured cycles (gem5)")
ax.set_ylabel("predicted cycles (model)")
mare_t = bm.mare(tiled, P) * 100
ax.set_title(f"Model vs simulation  (tiled MARE {mare_t:.0f}%, n={len(tiled)})")
handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=b)
           for b, c in BOUND_COLORS.items()]
handles += [plt.Line2D([], [], marker="o", ls="", color="gray", label="tiled"),
            plt.Line2D([], [], marker="x", ls="", color="gray", label="naive")]
ax.legend(handles=handles, fontsize=8, loc="upper left")
ax.grid(True, which="both", alpha=0.2)
fig.tight_layout()
fig.savefig(os.path.join(R, "model_validation.png"), dpi=130)
print("wrote results/model_validation.png")

def rec(M, N, K, mc, nc, kc, vl_bits, l1d_kb, l2_kb, l2_lat=12, kernel="tiled"):
    return dict(src="map", kernel=kernel, M=M, N=N, K=K, mc=mc, nc=nc, kc=kc,
                vl_bits=vl_bits, lanes=vl_bits // 32, l1d_kb=l1d_kb,
                l2_kb=l2_kb, l2_lat=l2_lat, cyc=0.0)

def region(ax, xvals, yvals, mk, xlabel, ylabel, title):
    grid = np.array([[BOUND_IDX[bm.predict(mk(x, y), P)[1]] for x in xvals]
                     for y in yvals])
    cmap = matplotlib.colors.ListedColormap(
        [BOUND_COLORS[b] for b in ["compute", "L1", "L2", "DRAM"]])
    ax.imshow(grid, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=3)
    ax.set_xticks(range(len(xvals))); ax.set_xticklabels(xvals, fontsize=8)
    ax.set_yticks(range(len(yvals))); ax.set_yticklabels(yvals, fontsize=8)
    ax.set_xticks(np.arange(-0.5, len(xvals)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(yvals)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
VLS = [128, 256, 512, 1024, 2048]
L1DS = [16, 32, 64, 128, 256]
region(ax[0], VLS, L1DS,
       lambda vl, l1: rec(256, 256, 256, 64, 256, 256, vl, l1, 256),
       "SVE vector length (bits)", "L1D size (kB)",
       "Default tile (NC=256,KC=256), L2=256kB")
NCS = [32, 64, 128, 256]
KCS = [64, 128, 256]
region(ax[1], NCS, KCS,
       lambda nc, kc: rec(256, 256, 256, 64, nc, kc, 512, 32, 256),
       "NC", "KC", "32kB L1D, VL=512b, L2=256kB")
handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=b)
           for b, c in BOUND_COLORS.items()]
fig.suptitle("Predicted bottleneck region map", y=1.0, fontsize=13)
fig.legend(handles=handles, fontsize=9, loc="upper center",
           bbox_to_anchor=(0.5, 0.95), ncol=4, frameon=False)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig(os.path.join(R, "bottleneck_map.png"), dpi=130)
print("wrote results/bottleneck_map.png")
