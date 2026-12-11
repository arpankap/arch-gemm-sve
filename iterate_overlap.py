#!/usr/bin/env python3
import csv
import os
import sys
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bottleneck_model import (predict as predict_v0, load_all,
                              MR, BYTES, LINE, L1_LAT)

ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")

def predict_v1(rec, p):
    M, N, K = rec["M"], rec["N"], rec["K"]
    mc, nc, kc = rec["mc"], rec["nc"], rec["kc"]
    lanes = rec["lanes"]
    mr = MR if rec["kernel"] == "tiled" else 1
    l1d_bytes = rec["l1d_kb"] * 1024
    l2_bytes = rec["l2_kb"] * 1024
    l2_lat = rec["l2_lat"]

    t_comp = M * N * K * (p["c0"] / lanes + p["c1"])

    b_lines = K * N * BYTES / LINE
    b_reuse = kc * N * BYTES
    if b_reuse <= l1d_bytes:
        passes, b_lat, home = 1, L1_LAT, "L1"
    elif b_reuse <= p["f_l2"] * l2_bytes:
        passes, b_lat, home = (M / mr), l2_lat, "L2"
    else:
        passes, b_lat, home = (M / mr), p["dram_lat"], "DRAM"
    b_misses = passes * b_lines

    footprint = (M * K + K * N + M * N) * BYTES
    ac_spill = min(1.0, max(0.0, 1.0 - l2_bytes / footprint))
    ac_lat = L1_LAT + ac_spill * (p["dram_lat"] - L1_LAT)
    ac_lines = (M * K * (N / nc) + 2 * M * N * (K / kc)) * BYTES / LINE
    mlp_eff = max(1.0, p["mlp"] * lanes / 16.0)
    t_mem = (b_misses * b_lat + ac_lines * ac_lat) / mlp_eff

    hi, lo = max(t_comp, t_mem), min(t_comp, t_mem)
    r = (lo / hi) if hi > 0 else 0.0
    beta = p["beta0"] + (p["beta1"] - p["beta0"]) * r
    cyc = hi + beta * lo
    label = home if t_mem >= 0.5 * t_comp else "compute"
    return cyc, label, {"compute": t_comp, "mem": t_mem, "home": home}, t_mem

def mare(recs, p, pred):
    return sum(abs(pred(r, p)[0] - r["cyc"]) / r["cyc"] for r in recs) / len(recs)

def calibrate_v1(recs):
    grids = {
        "c0":       [1.54],
        "c1":       [0.049],
        "mlp":      [1, 1.5, 2, 2.5, 3, 4],
        "dram_lat": [60, 80, 100, 130, 160],
        "f_l2":     [0.5, 0.65, 0.8],
        "beta0":    [0.0, 0.1, 0.2, 0.3],
        "beta1":    [0.4, 0.6, 0.8, 1.0, 1.3],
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
    for _ in range(4):
        for k in ("mlp", "dram_lat", "f_l2", "beta0", "beta1"):
            base = best[k]
            for mult in (0.6, 0.8, 0.9, 1.1, 1.25, 1.5):
                p = dict(best); p[k] = base * mult
                if p["beta1"] < p["beta0"]:
                    continue
                e = mare(recs, p, predict_v1)
                if e < best_e:
                    best_e, best = e, p
    return best, best_e

def load_heldout():
    recs = []
    with open(os.path.join(R, "heldout.csv")) as f:
        for r in csv.DictReader(f):
            vl = int(r["vl_bits"])
            recs.append(dict(exp=r["experiment"], kernel="tiled",
                M=int(r["m"]), N=int(r["n"]), K=int(r["k"]),
                mc=int(r["mc"]), nc=int(r["nc"]), kc=int(r["kc"]),
                vl_bits=vl, lanes=vl // 32, l1d_kb=int(r["l1d_kb"]),
                l2_kb=int(r["l2_kb"]), l2_lat=int(r["l2_lat"]),
                cyc=float(r["cycles"])))
    return recs

V0 = {"c0": 1.54, "c1": 0.049, "mlp": 4, "dram_lat": 60, "f_l2": 0.5,
      "beta": 0.36}

def ratio_bucket(r, p, pred):
    _, _, d, _ = pred(r, p)
    x = d["mem"] / d["compute"]
    return ("mem<0.25comp" if x < 0.25 else "0.25-0.75" if x < 0.75 else
            "0.75-1.5(cross)" if x < 1.5 else "1.5-4" if x < 4 else ">4mem")

def buckets(recs, p, pred):
    b = {}
    for r in recs:
        rel = (pred(r, p)[0] - r["cyc"]) / r["cyc"]
        b.setdefault(ratio_bucket(r, p, pred), []).append(rel)
    return b

def main():
    train = [r for r in load_all() if r["kernel"] == "tiled"]
    held = load_heldout()

    p1, e1 = calibrate_v1(train)
    e0 = mare(train, V0, predict_v0)
    print("ITERATION 1 -- ratio-dependent overlap\n")
    print(f"  v0 params: beta={V0['beta']}  (others "
          f"mlp={V0['mlp']} dram_lat={V0['dram_lat']} f_l2={V0['f_l2']})")
    print(f"  v1 params: beta0={p1['beta0']:.3g} beta1={p1['beta1']:.3g}  "
          f"mlp={p1['mlp']:.3g} dram_lat={p1['dram_lat']:.3g} "
          f"f_l2={p1['f_l2']:.3g}\n")

    print(f"  in-sample MARE : v0 {e0*100:5.1f}%   ->  v1 {e1*100:5.1f}%")

    loo = []
    for i in range(len(train)):
        sub = train[:i] + train[i+1:]
        pi, _ = calibrate_v1(sub)
        loo.append(abs(predict_v1(train[i], pi)[0] - train[i]["cyc"])
                   / train[i]["cyc"])
    print(f"  LOO-CV MARE    : v1 {sum(loo)/len(loo)*100:5.1f}%   "
          f"(in-sample {e1*100:.1f}% -> no overfit if close)")

    h0 = mare(held, V0, predict_v0)
    h1 = mare(held, p1, predict_v1)
    p1_08 = dict(p1); p1_08["f_l2"] = 0.8
    h1_08 = mare(held, p1_08, predict_v1)
    print(f"  held-out MARE  : v0 {h0*100:5.1f}%   ->  v1 {h1*100:5.1f}%"
          f"   (v1 @f_l2=0.8: {h1_08*100:.1f}%)")

    print("\n  in-sample residual bias by compute/memory ratio (+ = overpredict)")
    b0 = buckets(train, V0, predict_v0)
    b1 = buckets(train, p1, predict_v1)
    print(f"    {'ratio band':>16} {'n':>3}  {'v0 bias':>8} {'v1 bias':>8}")
    for k in ["mem<0.25comp", "0.25-0.75", "0.75-1.5(cross)", "1.5-4", ">4mem"]:
        if k not in b1:
            continue
        v0b = sum(b0[k]) / len(b0[k]) * 100 if k in b0 else float("nan")
        v1b = sum(b1[k]) / len(b1[k]) * 100
        print(f"    {k:>16} {len(b1[k]):>3}  {v0b:+7.1f}% {v1b:+7.1f}%")

if __name__ == "__main__":
    main()
