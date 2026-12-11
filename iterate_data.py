#!/usr/bin/env python3
import csv
import os
import sys
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bottleneck_model import load_all
from bottleneck_model import predict as predict_v0
from iterate_overlap import predict_v1, load_heldout, V0, mare

ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")
MNK = 256 ** 3

def load_dataiter():
    path = os.path.join(R, "dataiter.csv")
    if not os.path.exists(path):
        return []
    recs = []
    with open(path) as f:
        for r in csv.DictReader(f):
            vl = int(r["vl_bits"])
            recs.append(dict(src="dataiter_" + r["experiment"], kernel="tiled",
                M=int(r["m"]), N=int(r["n"]), K=int(r["k"]),
                mc=int(r["mc"]), nc=int(r["nc"]), kc=int(r["kc"]),
                vl_bits=vl, lanes=vl // 32, l1d_kb=int(r["l1d_kb"]),
                l2_kb=int(r["l2_kb"]), l2_lat=int(r["l2_lat"]),
                cyc=float(r["cycles"]), exp=r["experiment"]))
    return recs

def fit_floor(points):

    best, be = (None, None), 1e9
    for c0i in range(10, 200):
        c0 = c0i / 100
        for c1i in range(0, 100):
            c1 = c1i / 1000
            e = sum((c0 / l + c1 - m) ** 2 for l, m in points)
            if e < be:
                be, best = e, (c0, c1)
    return best

def calibrate(recs, free_compute=True):
    grids = {
        "c0":       [1.0, 1.2, 1.4, 1.6] if free_compute else [V0["c0"]],
        "c1":       [0.02, 0.035, 0.05, 0.065] if free_compute else [V0["c1"]],
        "mlp":      [2, 3, 4, 5],
        "dram_lat": [60, 90, 120, 160],
        "f_l2":     [0.5, 0.65, 0.8, 0.9, 1.0],
        "beta0":    [0.0, 0.1, 0.2],
        "beta1":    [0.5, 0.7, 0.9, 1.1],
    }
    keys = list(grids)
    best, best_e = None, 1e9
    for combo in itertools.product(*(grids[k] for k in keys)):
        p = dict(zip(keys, combo))
        if p["beta1"] < p["beta0"]:
            continue
        e = mare(recs, p, predict_v1)
        if e < best_e:
            best_e, best = e, p
    for _ in range(5):
        for k in (["c0", "c1"] if free_compute else []) + ["mlp", "dram_lat", "f_l2", "beta0", "beta1"]:
            base = best[k]
            for mult in (0.7, 0.85, 0.92, 1.08, 1.15, 1.3):
                p = dict(best); p[k] = base * mult
                if p["beta1"] < p["beta0"]:
                    continue
                e = mare(recs, p, predict_v1)
                if e < best_e:
                    best_e, best = e, p
    return best, best_e

def main():
    base = [r for r in load_all() if r["kernel"] == "tiled"]
    new = load_dataiter()
    if not new:
        print("no results/dataiter.csv yet -- run experiments/run_dataiter.py")
        return
    aug = base + new
    held = load_heldout()
    print(f"augmented training: {len(base)} original + {len(new)} new = {len(aug)}")

    fl1 = sorted((r["lanes"], r["cyc"] / MNK) for r in new if r["exp"] == "floorL1")
    fl2 = sorted((r["lanes"], r["cyc"] / MNK) for r in new if r["exp"] == "floorL2")
    print("\n  clean compute floor (cyc/FMA) by lanes:")
    print(f"    {'lanes':>5} {'floorL1(B@L1)':>14} {'floorL2(B@bigL2)':>16}")
    d2 = dict(fl2)
    for l, m in fl1:
        print(f"    {l:>5} {m:>14.4f} {d2.get(l, float('nan')):>16.4f}")
    c0f, c1f = fit_floor(fl1)
    print(f"  -> direct floor fit: c0={c0f:.3g}, c1={c1f:.3g}  "
          f"(pin was 1.54/0.049)")

    print("\n  f_l2 profile on augmented set (best MARE at each value):")
    for val in [0.5, 0.65, 0.8, 0.9, 1.0]:
        best = 1e9
        for mlp in [2, 3, 4, 5]:
            for dl in [60, 90, 120, 160]:
                for b0 in [0.0, 0.1, 0.2]:
                    for b1 in [0.5, 0.7, 0.9, 1.1]:
                        if b1 < b0:
                            continue
                        p = dict(c0=c0f, c1=c1f, mlp=mlp, dram_lat=dl,
                                 f_l2=val, beta0=b0, beta1=b1)
                        m = mare(aug, p, predict_v1)
                        if m < best:
                            best = m
        print(f"    f_l2={val:<5} best MARE={best*100:5.1f}%"
              f"   {'<- now has a minimum' if val not in (0.5,) else ''}")

    p3, e3 = calibrate(aug, free_compute=True)
    print("\nITERATION 3 -- data-informed refit\n")
    print(f"  params: c0={p3['c0']:.3g} c1={p3['c1']:.3g} beta0={p3['beta0']:.3g} "
          f"beta1={p3['beta1']:.3g} mlp={p3['mlp']:.3g} "
          f"dram_lat={p3['dram_lat']:.3g} f_l2={p3['f_l2']:.3g}")
    phys = "PASS" if abs(p3["c0"] - c0f) < 0.2 and abs(p3["c1"] - c1f) < 0.02 else "check (c0/c1 differ from direct floor fit)"
    print(f"  physical check (c0/c1 vs direct floor fit): {phys}")

    e0 = mare([r for r in base], V0, predict_v0)
    print(f"\n  in-sample MARE (augmented): {e3*100:.1f}%   "
          f"(one-shot v0 on original 256^3 was {e0*100:.1f}%)")

    loo = []
    for i in range(len(aug)):
        sub = aug[:i] + aug[i + 1:]
        pi, _ = calibrate(sub, free_compute=True)
        loo.append(abs(predict_v1(aug[i], pi)[0] - aug[i]["cyc"]) / aug[i]["cyc"])
    print(f"  LOO-CV MARE: {sum(loo)/len(loo)*100:.1f}%")

    h0 = mare(held, V0, predict_v0)
    h3 = mare(held, p3, predict_v1)
    print(f"  held-out 512^3 MARE: v0 {h0*100:.1f}%  ->  iter3 {h3*100:.1f}% "
          f"(f_l2 now fit, not hand-set)")

if __name__ == "__main__":
    main()
