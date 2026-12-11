#!/usr/bin/env python3
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(HERE, "results", "baseline.csv")

rows = []
with open(CSV) as f:
    for r in csv.DictReader(f):
        rows.append(r)

kernels = ["naive", "tiled"]

def series(kernel, col, cast=float):
    rs = sorted((r for r in rows if r["kernel"] == kernel),
                key=lambda r: int(r["vl_bits"]))
    return [int(r["vl_bits"]) for r in rs], [cast(r[col]) for r in rs]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

for k in kernels:
    vl, cyc = series(k, "cycles")
    base = cyc[0]
    ax[0].plot(vl, [base / c for c in cyc], "o-", label=k)
ax[0].plot(vl, [v / vl[0] for v in vl], "k--", alpha=0.5, label="ideal (linear)")
ax[0].set_title("Speedup vs vector length")
ax[0].set_ylabel("speedup over 128-bit")

for k in kernels:
    vl, mr = series(k, "l1d_missrate")
    ax[1].plot(vl, mr, "o-", label=k)
ax[1].set_title("L1D miss rate vs vector length")
ax[1].set_ylabel("L1D miss rate")

for k in kernels:
    vl, ipc = series(k, "ipc")
    ax[2].plot(vl, ipc, "o-", label=k)
ax[2].set_title("IPC vs vector length")
ax[2].set_ylabel("instructions / cycle")

for a in ax:
    a.set_xscale("log", base=2)
    a.set_xticks([128, 256, 512, 1024, 2048])
    a.set_xticklabels(["128", "256", "512", "1024", "2048"])
    a.set_xlabel("SVE vector length (bits)")
    a.grid(True, alpha=0.3)
    a.legend()

fig.suptitle("SVE GEMM 256x256x256, L1D=32kB, L2=256kB (O3)",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(HERE, "results", "baseline.png")
fig.savefig(out, dpi=130)
print(f"wrote {out}")
