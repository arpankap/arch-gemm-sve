#!/usr/bin/env python3
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
N = 256
L2_KB = 256

def load(name):
    with open(os.path.join(R, name)) as f:
        return list(csv.DictReader(f))

tile = load("tile_sweep.csv")
l2 = load("l2_sweep.csv")
VLS = sorted({int(r["vl_bits"]) for r in tile})
NCS = sorted({int(r["nc"]) for r in tile})
KCS = sorted({int(r["kc"]) for r in tile})

def tcell(vl, nc, kc, col):
    for r in tile:
        if (int(r["vl_bits"]) == vl and int(r["nc"]) == nc
                and int(r["kc"]) == kc):
            return float(r[col])
    return float("nan")

fig, ax = plt.subplots(len(VLS), 2, figsize=(12, 5 * len(VLS)))
if len(VLS) == 1:
    ax = ax.reshape(1, 2)

def heat(a, vl, col, title, fmt, cmap, scale=1.0):
    grid = np.array([[tcell(vl, nc, kc, col) * scale for nc in NCS]
                     for kc in KCS])
    im = a.imshow(grid, aspect="auto", cmap=cmap, origin="lower")
    a.set_xticks(range(len(NCS))); a.set_xticklabels([str(n) for n in NCS])
    a.set_yticks(range(len(KCS))); a.set_yticklabels([str(k) for k in KCS])
    a.set_xlabel("NC (vector/spatial knob)")
    a.set_ylabel("KC (sets L2 working set = KC x N x 4B)")
    a.set_title(title)
    for i in range(len(KCS)):
        for j in range(len(NCS)):
            a.text(j, i, fmt.format(grid[i, j]), ha="center", va="center",
                   color="white", fontsize=9)
    plt.colorbar(im, ax=a, fraction=0.046)

for row, vl in enumerate(VLS):
    heat(ax[row, 0], vl, "l2_missrate",
         f"VL={vl}b: L2 miss rate (32 kB L1D, 256 kB L2)", "{:.2f}", "magma")
    heat(ax[row, 1], vl, "cycles", f"VL={vl}b: cycles (millions)",
         "{:.2f}", "viridis_r", scale=1e-6)
fig.suptitle("Week 4: KC (L2 working set), not the L1 B-panel, drives throughput")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(R, "tile_heatmaps.png"), dpi=130)
print("wrote results/tile_heatmaps.png")

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
marker = {VLS[0]: "o", VLS[-1]: "s"}
for vl in VLS:
    xs = [tcell(vl, nc, kc, "kc") * N * 4 / 1024 for kc in KCS for nc in NCS]
    l1 = [tcell(vl, nc, kc, "l1d_missrate") for kc in KCS for nc in NCS]
    l2m = [tcell(vl, nc, kc, "l2_missrate") for kc in KCS for nc in NCS]
    cyc = [tcell(vl, nc, kc, "cycles") / 1e6 for kc in KCS for nc in NCS]
    ax[0].scatter(xs, l1, marker=marker[vl], label=f"VL={vl}b", alpha=0.8)
    ax[1].scatter(xs, l2m, marker=marker[vl], label=f"VL={vl}b", alpha=0.8)
    ax[2].scatter(xs, cyc, marker=marker[vl], label=f"VL={vl}b", alpha=0.8)
titles = ["L1D miss rate (flat: L1 reuse is fixed by MR=4)",
          "L2 miss rate (threshold at L2 = 256 kB)",
          "cycles, millions (lower = faster)"]
ylabs = ["L1D miss rate", "L2 miss rate", "cycles (M)"]
for i, a in enumerate(ax):
    a.axvline(L2_KB, color="k", ls=":", alpha=0.7, label="L2 = 256 kB")
    a.set_xscale("log", base=2)
    a.set_xlabel("L2-resident B working set = KC x N x 4B  (kB)")
    a.set_ylabel(ylabs[i]); a.set_title(titles[i])
    a.grid(True, alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Week 4: at 32 kB L1D the binding level is L2 -- KC crossing the "
             "256 kB L2 halves throughput")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(R, "tile_threshold.png"), dpi=130)
print("wrote results/tile_threshold.png")

def l2rows(nc, kc, vary):
    rs = [r for r in l2 if int(r["nc"]) == nc and int(r["kc"]) == kc]
    if vary == "size":
        rs = [r for r in rs if int(r["l2_lat"]) == 12]
        rs.sort(key=lambda r: int(r["l2_kb"]))
        return [int(r["l2_kb"]) for r in rs], [float(r["ipc"]) for r in rs]
    rs = [r for r in rs if int(r["l2_kb"]) == 256]
    rs.sort(key=lambda r: int(r["l2_lat"]))
    return [int(r["l2_lat"]) for r in rs], [float(r["ipc"]) for r in rs]

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for (nc, kc), lab, c in [((64, 64), "good tile (KC=64, B-WS=64 kB)", "tab:green"),
                         ((256, 256), "bad tile (KC=256, B-WS=256 kB)", "tab:red")]:
    x, y = l2rows(nc, kc, "size")
    ax[0].plot(x, y, "o-", color=c, label=lab)
    x, y = l2rows(nc, kc, "lat")
    ax[1].plot(x, y, "o-", color=c, label=lab)
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("L2 size (kB)")
ax[0].set_title("IPC vs L2 size: both jump when A+B+C (~768 kB) fits")
ax[1].set_xlabel("L2 latency (cycles)")
ax[1].set_title("IPC vs L2 latency (L2 = 256 kB): both are latency-sensitive")
for a in ax:
    a.set_ylabel("IPC"); a.grid(True, alpha=0.3); a.legend(fontsize=9)
fig.suptitle("Week 4: an L2 capacity threshold too -- tile choice stops "
             "mattering once everything fits in L2")
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(R, "l2_sweep.png"), dpi=130)
print("wrote results/l2_sweep.png")
