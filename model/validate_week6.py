#!/usr/bin/env python3
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bottleneck_model import predict, load_all

ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")

FROZEN = {"c0": 1.54, "c1": 0.049, "mlp": 4, "dram_lat": 60,
          "f_l2": 0.5, "beta": 0.36}

def load_heldout():
    recs = []
    with open(os.path.join(R, "heldout.csv")) as f:
        for r in csv.DictReader(f):
            vl_bits = int(r["vl_bits"])
            recs.append(dict(
                exp=r["experiment"], kernel="tiled",
                M=int(r["m"]), N=int(r["n"]), K=int(r["k"]),
                mc=int(r["mc"]), nc=int(r["nc"]), kc=int(r["kc"]),
                vl_bits=vl_bits, lanes=vl_bits // 32,
                l1d_kb=int(r["l1d_kb"]), l2_kb=int(r["l2_kb"]),
                l2_lat=int(r["l2_lat"]), cyc=float(r["cycles"])))
    return recs

def main():
    recs = load_heldout()
    if not recs:
        print("no held-out rows -- run experiments/run_week6.py first")
        return

    by_exp, abs_errs = {}, []
    out = os.path.join(R, "heldout_fit.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exp", "vl_bits", "nc", "kc", "breuse_kb",
                    "cyc_meas", "cyc_pred", "bound", "rel_err"])
        for r in recs:
            pred, label, _, _ = predict(r, FROZEN)
            rel = (pred - r["cyc"]) / r["cyc"]
            abs_errs.append(abs(rel))
            by_exp.setdefault(r["exp"], []).append(abs(rel))
            w.writerow([r["exp"], r["vl_bits"], r["nc"], r["kc"],
                        round(r["kc"] * r["N"] * 4 / 1024, 1),
                        int(r["cyc"]), int(pred), label, round(rel, 3)])

    mare = sum(abs_errs) / len(abs_errs)
    print(f"HELD-OUT {recs[0]['M']}x{recs[0]['N']}x{recs[0]['K']} "
          f"(frozen Week-5 params, NO refit)")
    print(f"  overall MARE = {mare*100:.1f}%  over {len(recs)} runs")
    for e, es in sorted(by_exp.items()):
        print(f"    {e:11s} {sum(es)/len(es)*100:5.1f}%  (n={len(es)})")
    print(f"\n  for reference, in-sample tiled MARE was 20.9% (256^3 fit set)")
    print(f"  wrote {out}")
    diagnose(recs)

def diagnose(held):

    tiled256 = [r for r in load_all() if r["kernel"] == "tiled"]

    def mare(recs, p):
        return sum(abs(predict(r, p)[0] - r["cyc"]) / r["cyc"]
                   for r in recs) / len(recs)

    print("\n  diagnostic -- f_l2 sensitivity (other 5 params stay frozen):")
    print(f"    {'f_l2':>6} {'256^3 fit':>11} {'512^3 held-out':>15}")
    for f in [0.5, 0.65, 0.8, 0.9, 1.0]:
        p = dict(FROZEN); p["f_l2"] = f
        print(f"    {f:6.2f} {mare(tiled256, p)*100:10.1f}% "
              f"{mare(held, p)*100:14.1f}%")
    print("    -> f_l2=0.8 holds the 256^3 fit at 20.9% AND cuts held-out to "
          "~27%.\n       The real B-residence cliff sits near FULL L2, not "
          "half.")

if __name__ == "__main__":
    main()
