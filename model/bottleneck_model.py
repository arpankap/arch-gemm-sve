#!/usr/bin/env python3
import csv
import os
import itertools

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")

MR = 4
BYTES = 4
LINE = 64

def _rows(name):
    with open(os.path.join(R, name)) as f:
        return list(csv.DictReader(f))

def load_all():
    recs = []

    def add(src, kernel, M, N, K, mc, nc, kc, vl_bits, l1d_kb, l2_kb, l2_lat,
            cycles):
        recs.append(dict(src=src, kernel=kernel, M=M, N=N, K=K,
                         mc=mc, nc=nc, kc=kc, vl_bits=vl_bits,
                         lanes=vl_bits // 32, l1d_kb=l1d_kb, l2_kb=l2_kb,
                         l2_lat=l2_lat, cyc=float(cycles)))

    for r in _rows("baseline.csv"):
        k = r["kernel"]
        mc, nc, kc = (64, 256, 256) if k == "tiled" else (
            int(r["M"]), int(r["N"]), int(r["K"]))
        add("baseline", k, int(r["M"]), int(r["N"]), int(r["K"]),
            mc, nc, kc, int(r["vl_bits"]), 32, 256, 12, r["cycles"])

    for r in _rows("l1_sweep.csv"):
        k = r["kernel"]
        mc, nc, kc = (64, 256, 256) if k == "tiled" else (256, 256, 256)
        add("l1_sweep", k, 256, 256, 256, mc, nc, kc,
            int(r["vl_bits"]), int(r["l1d_kb"]), 256, 12, r["cycles"])

    for r in _rows("tile_sweep.csv"):
        add("tile_sweep", "tiled", 256, 256, 256,
            int(r["mc"]), int(r["nc"]), int(r["kc"]),
            int(r["vl_bits"]), int(r["l1d_kb"]), int(r["l2_kb"]),
            int(r["l2_lat"]), r["cycles"])

    for r in _rows("l2_sweep.csv"):
        add("l2_sweep", "tiled", 256, 256, 256,
            int(r["mc"]), int(r["nc"]), int(r["kc"]),
            int(r["vl_bits"]), int(r["l1d_kb"]), int(r["l2_kb"]),
            int(r["l2_lat"]), r["cycles"])

    return recs

L1_LAT = 2

def predict(rec, p):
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
    cyc = hi + p["beta"] * lo

    return cyc, label, {"compute": t_comp, "mem": t_mem, "home": home}, t_mem

def mare(recs, p):
    e = 0.0
    for r in recs:
        pred = predict(r, p)[0]
        e += abs(pred - r["cyc"]) / r["cyc"]
    return e / len(recs)

def calibrate(recs):
    grids = {
        "c0":       [1.54],
        "c1":       [0.049],
        "mlp":      [1, 1.5, 2, 2.5, 3, 4],
        "dram_lat": [60, 80, 100, 130, 160],
        "f_l2":     [0.5, 0.65, 0.8],
        "beta":     [0.4, 0.6, 0.8, 1.0, 1.3],
    }
    best, best_e = None, 1e9
    keys = list(grids)
    for combo in itertools.product(*(grids[k] for k in keys)):
        p = dict(zip(keys, combo))
        e = mare(recs, p)
        if e < best_e:
            best_e, best = e, p

    for _ in range(4):
        for k in ("mlp", "dram_lat", "f_l2", "beta"):
            base = best[k]
            for mult in (0.6, 0.8, 0.9, 1.1, 1.25, 1.5):
                p = dict(best); p[k] = base * mult
                e = mare(recs, p)
                if e < best_e:
                    best_e, best = e, p
    return best, best_e

def main():
    recs = load_all()
    tiled = [r for r in recs if r["kernel"] == "tiled"]
    p, e = calibrate(tiled)
    print(f"calibrated params (tiled): " +
          ", ".join(f"{k}={v:.4g}" for k, v in p.items()))
    print(f"tiled MARE = {e*100:.1f}%  over {len(tiled)} runs")
    naive = [r for r in recs if r["kernel"] == "naive"]
    print(f"naive  MARE = {mare(naive, p)*100:.1f}%  over {len(naive)} runs "
          f"(out-of-sample generalization)\n")

    bysrc = {}
    out = os.path.join(R, "model_fit.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["src", "kernel", "vl_bits", "mc", "nc", "kc", "l1d_kb",
                    "l2_kb", "l2_lat", "cyc_meas", "cyc_pred", "bound",
                    "rel_err"])
        for r in recs:
            pred, label, _, _ = predict(r, p)
            rel = (pred - r["cyc"]) / r["cyc"]
            if r["kernel"] == "tiled":
                bysrc.setdefault(r["src"], []).append(abs(rel))
            w.writerow([r["src"], r["kernel"], r["vl_bits"], r["mc"], r["nc"],
                        r["kc"], r["l1d_kb"], r["l2_kb"], r["l2_lat"],
                        int(r["cyc"]), int(pred), label, round(rel, 3)])
    print("  tiled MARE by sweep:")
    for s, es in bysrc.items():
        print(f"    {s:12s} {sum(es)/len(es)*100:5.1f}%  (n={len(es)})")
    print(f"\nwrote {out}")
    return p, recs

if __name__ == "__main__":
    main()
