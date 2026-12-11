#!/usr/bin/env python3
import os
import sys
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bottleneck_model import load_all
from iterate_overlap import predict_v1, load_heldout, V0, mare
from bottleneck_model import predict as predict_v0

MNK = 256 ** 3

def calibrate_v2(recs):
    grids = {
        "c0":       [1.0, 1.2, 1.4, 1.6],
        "c1":       [0.02, 0.035, 0.05, 0.065],
        "mlp":      [2, 3, 4, 5],
        "dram_lat": [60, 90, 120, 160],
        "f_l2":     [0.5, 0.65, 0.8],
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
        for k in ("c0", "c1", "mlp", "dram_lat", "f_l2", "beta0", "beta1"):
            base = best[k]
            for mult in (0.7, 0.85, 0.92, 1.08, 1.15, 1.3):
                p = dict(best); p[k] = base * mult
                if p["beta1"] < p["beta0"]:
                    continue
                e = mare(recs, p, predict_v1)
                if e < best_e:
                    best_e, best = e, p
    return best, best_e

def fit_clean_compute(train):

    pts = []
    for r in train:
        _, _, d, _ = predict_v1(r, dict(V0, beta0=0, beta1=0.72))
        if d["mem"] < 0.10 * d["compute"]:
            pts.append((r["lanes"], r["cyc"] / MNK))

    best, be = (None, None), 1e9
    for c0 in [x / 100 for x in range(60, 200, 2)]:
        for c1 in [x / 1000 for x in range(0, 90)]:
            e = sum((c0 / l + c1 - m) ** 2 for l, m in pts)
            if e < be:
                be, best = e, (c0, c1)
    return best, pts

def main():
    train = [r for r in load_all() if r["kernel"] == "tiled"]
    held = load_heldout()

    (cc0, cc1), pts = fit_clean_compute(train)
    print(f"direct compute-floor fit on {len(pts)} low-memory points: "
          f"c0={cc0:.3g}, c1={cc1:.3g}")
    print(f"  (pinned one-shot values were c0=1.54, c1=0.049)\n")

    p2, e2 = calibrate_v2(train)
    e0 = mare(train, V0, predict_v0)
    print("ITERATION 2 -- refit compute floor (unpinned c0/c1) + iter-1 overlap\n")
    print(f"  v2 params: c0={p2['c0']:.3g} c1={p2['c1']:.3g} "
          f"beta0={p2['beta0']:.3g} beta1={p2['beta1']:.3g} mlp={p2['mlp']:.3g} "
          f"dram_lat={p2['dram_lat']:.3g} f_l2={p2['f_l2']:.3g}")
    phys = "yes" if abs(p2["c0"] - cc0) < 0.25 and abs(p2["c1"] - cc1) < 0.02           else "DRIFTED (may be absorbing memory error)"
    print(f"  refit c0/c1 vs direct compute-floor fit: {phys}\n")

    print(f"  in-sample MARE : v0 {e0*100:5.1f}%  ->  v2 {e2*100:5.1f}%")

    loo = []
    for i in range(len(train)):
        sub = train[:i] + train[i + 1:]
        pi, _ = calibrate_v2(sub)
        loo.append(abs(predict_v1(train[i], pi)[0] - train[i]["cyc"])
                   / train[i]["cyc"])
    print(f"  LOO-CV MARE    : v2 {sum(loo)/len(loo)*100:5.1f}%  "
          f"(in-sample {e2*100:.1f}% -> no overfit if close)")

    h0 = mare(held, V0, predict_v0)
    h2 = mare(held, p2, predict_v1)
    p2_08 = dict(p2); p2_08["f_l2"] = 0.8
    h2_08 = mare(held, p2_08, predict_v1)
    print(f"  held-out MARE  : v0 {h0*100:5.1f}%  ->  v2 {h2*100:5.1f}%"
          f"  (v2 @f_l2=0.8: {h2_08*100:.1f}%)")

    def bias_by(recs, p, keyfn, pred):
        b = {}
        for r in recs:
            rel = (pred(r, p)[0] - r["cyc"]) / r["cyc"]
            b.setdefault(keyfn(r), []).append(rel)
        return b

    print("\n  in-sample bias by vector width (+ = overpredict)")
    bv0 = bias_by(train, V0, lambda r: r["vl_bits"], predict_v0)
    bv2 = bias_by(train, p2, lambda r: r["vl_bits"], predict_v1)
    for k in sorted(bv2):
        print(f"    vl={k:<5} n={len(bv2[k]):<3} v0 {sum(bv0[k])/len(bv0[k])*100:+6.1f}%"
              f"   v2 {sum(bv2[k])/len(bv2[k])*100:+6.1f}%")
    print("\n  in-sample bias by NC tile (does tile structure remain?)")
    bn2 = bias_by(train, p2, lambda r: r["nc"], predict_v1)
    for k in sorted(bn2):
        print(f"    nc={k:<5} n={len(bn2[k]):<3} v2 {sum(bn2[k])/len(bn2[k])*100:+6.1f}%")

if __name__ == "__main__":
    main()
