#!/usr/bin/env python3
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bottleneck_model import predict
from validate_week6 import load_heldout, FROZEN

ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")
FROZEN_F = 0.5
FIXED_F = 0.8

def main():
    held = load_heldout()
    pf = dict(FROZEN); pf["f_l2"] = FROZEN_F
    pc = dict(FROZEN); pc["f_l2"] = FIXED_F

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.3))

    cliff = sorted([r for r in held
                    if r["exp"] == "tilecliff" and r["vl_bits"] == 512],
                   key=lambda r: r["kc"])
    kcs = [r["kc"] for r in cliff]
    meas = [r["cyc"] / 1e6 for r in cliff]
    mf = [predict(r, pf)[0] / 1e6 for r in cliff]
    mc = [predict(r, pc)[0] / 1e6 for r in cliff]
    axA.plot(kcs, meas, "o-", color="#14213D", lw=2.4, ms=8, label="measured")
    axA.plot(kcs, mf, "s--", color="#D7263D", lw=2, ms=6,
             label="frozen model (f_l2=0.5)")
    axA.plot(kcs, mc, "^--", color="#2A9D8F", lw=2, ms=6,
             label="corrected (f_l2=0.8)")
    axA.axvline(128, color="#999", ls=":", lw=1)
    axA.set_title("KC cliff at 512³ (VL=512 b, NC=64)")
    axA.set_xlabel("KC  (B-reuse = KC × N × 4 B)")
    axA.set_ylabel("cycles (millions)")
    axA.set_xticks(kcs)
    axA.legend(frameon=False, fontsize=9)
    axA.grid(alpha=0.25)

    mx = max(r["cyc"] for r in held) / 1e6 * 1.1
    for p, col, lab in [(pf, "#D7263D", f"frozen ({FROZEN_F})"),
                        (pc, "#2A9D8F", f"corrected ({FIXED_F})")]:
        xs = [r["cyc"] / 1e6 for r in held]
        ys = [predict(r, p)[0] / 1e6 for r in held]
        axB.scatter(xs, ys, s=48, color=col, alpha=0.8, label=lab,
                    edgecolor="white", linewidth=0.5)
    axB.plot([0, mx], [0, mx], "-", color="#333", lw=1)
    axB.plot([0, mx], [0, mx * 1.25], "--", color="#bbb", lw=0.9)
    axB.plot([0, mx], [0, mx * 0.75], "--", color="#bbb", lw=0.9)
    axB.set_xlim(0, mx); axB.set_ylim(0, mx)
    axB.set_title("Predicted vs measured (all 14 held-out runs)")
    axB.set_xlabel("measured cycles (millions)")
    axB.set_ylabel("predicted cycles (millions)")
    axB.legend(frameon=False, fontsize=9, loc="upper left")
    axB.grid(alpha=0.25)
    axB.text(0.97, 0.04, "dashed = ±25%", transform=axB.transAxes,
             ha="right", fontsize=8, color="#888")

    fig.suptitle("Week 6 held-out validation at 512×512×512 "
                 "(frozen Week-5 model)", fontsize=13, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(R, "heldout_validation.png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
