#!/usr/bin/env python3
import csv
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

GEM5 = os.environ.get("GEM5", "/gem5/gem5/build/ARM/gem5.opt")
BIN = "build/gemm_gem5"
CFG = "gem5-configs/gemm_system.py"
OUT = "results/week4"

M = N = K = 256
L1I = "32kB"
L1D = "32kB"
WORKERS = 5

WANT = {
    "sim_seconds":  "simSeconds",
    "sim_insts":    "simInsts",
    "cycles":       "system.cpu.numCycles",
    "l1d_missrate": "system.cpu.dcache.overallMissRate::total",
    "l2_missrate":  "system.cpu.l2cache.overallMissRate::total",
    "l1d_misses":   "system.cpu.dcache.overallMisses::total",
    "l2_misses":    "system.cpu.l2cache.overallMisses::total",
}


def parse_roi(path):
    vals, block = {}, 0
    with open(path) as f:
        for line in f:
            if "Begin Simulation Statistics" in line:
                block += 1
                if block > 1:
                    break
                continue
            if block == 1:
                parts = line.split()
                if len(parts) >= 2:
                    for short, stat in WANT.items():
                        if parts[0] == stat:
                            try:
                                vals[short] = float(parts[1])
                            except ValueError:
                                pass
    return vals


def one_run(exp, vl, mc, nc, kc, l2, l2_lat):
    tag = f"{exp}_vl{vl}_mc{mc}_nc{nc}_kc{kc}_l2{l2}_lat{l2_lat}"
    outdir = f"{OUT}/{tag}"
    cmd = [GEM5, f"--outdir={outdir}", CFG,
           "--binary", BIN, "--kernel", "tiled",
           "--m", str(M), "--n", str(N), "--k", str(K),
           "--mc", str(mc), "--nc", str(nc), "--kc", str(kc),
           "--sve-vl", str(vl), "--l1i", L1I, "--l1d", L1D,
           "--l2", l2, "--l2-lat", str(l2_lat)]
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = round(time.time() - t0, 1)
    if r.returncode != 0:
        print(f"  {tag}: FAILED rc={r.returncode}")
        return None
    m = parse_roi(f"{outdir}/stats.txt")
    m.update(experiment=exp, kernel="tiled", vl_qw=vl, vl_bits=vl * 128,
             mc=mc, nc=nc, kc=kc, bpanel_kb=round(kc * nc * 4 / 1024, 1),
             l1d_kb=32, l2=l2, l2_kb=int(l2.replace("kB", "")),
             l2_lat=l2_lat, host_s=dt)
    m["ipc"] = round(m.get("sim_insts", 0) / m["cycles"], 3) if m.get("cycles") else 0
    print(f"  done {tag:40s} Bpanel={m['bpanel_kb']:>5}kB "
          f"L1D_miss={m.get('l1d_missrate', 0):.3f} IPC={m['ipc']:.2f} ({dt}s)")
    return m


NCS = [32, 64, 128, 256]
KCS = [64, 128, 256]
TILE_VLS = [4, 16]
tile_jobs = [("tile", vl, 64, nc, kc, "256kB", 12)
             for vl in TILE_VLS for nc in NCS for kc in KCS]

GOOD = (64, 64)
BAD = (256, 256)
l2_jobs = []
for (nc, kc) in (GOOD, BAD):
    for l2 in ["128kB", "256kB", "512kB", "1024kB"]:
        l2_jobs.append(("l2", 4, 64, nc, kc, l2, 12))
    for lat in [6, 24]:
        l2_jobs.append(("l2", 4, 64, nc, kc, "256kB", lat))


def run_set(name, jobs, cols, out_csv):
    print(f">>> {name}: {len(jobs)} runs on {WORKERS} workers")
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(one_run, *j): j for j in jobs}
        for fut in as_completed(futs):
            m = fut.result()
            if m:
                rows.append(m)
    rows.sort(key=lambda r: (r["vl_bits"], r["kc"], r["nc"],
                             r["l2_kb"], r["l2_lat"]))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f">>> wrote {out_csv} ({len(rows)} rows) in {round(time.time()-t0)}s\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    cols = ["experiment", "kernel", "vl_qw", "vl_bits", "mc", "nc", "kc",
            "bpanel_kb", "l1d_kb", "l2", "l2_kb", "l2_lat", "cycles",
            "sim_insts", "ipc", "l1d_missrate", "l2_missrate",
            "l1d_misses", "l2_misses", "sim_seconds", "host_s"]
    run_set("Exp1 tile", tile_jobs, cols, "results/tile_sweep.csv")
    run_set("Exp2 L2", l2_jobs, cols, "results/l2_sweep.csv")


if __name__ == "__main__":
    main()
