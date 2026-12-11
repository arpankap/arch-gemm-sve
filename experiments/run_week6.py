#!/usr/bin/env python3
import csv
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

GEM5 = os.environ.get("GEM5", "/gem5/gem5/build/ARM/gem5.opt")
BIN = "build/gemm_gem5"
CFG = "gem5-configs/gemm_system.py"
OUT = "results/week6"

M = N = K = 512
L1I = "32kB"
L1D = "32kB"
L2 = "256kB"
L2_LAT = 12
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


def one_run(exp, vl, mc, nc, kc):
    tag = f"{exp}_vl{vl}_mc{mc}_nc{nc}_kc{kc}"
    outdir = f"{OUT}/{tag}"
    cmd = [GEM5, f"--outdir={outdir}", CFG,
           "--binary", BIN, "--kernel", "tiled",
           "--m", str(M), "--n", str(N), "--k", str(K),
           "--mc", str(mc), "--nc", str(nc), "--kc", str(kc),
           "--sve-vl", str(vl), "--l1i", L1I, "--l1d", L1D,
           "--l2", L2, "--l2-lat", str(L2_LAT)]
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = round(time.time() - t0, 1)
    if r.returncode != 0:
        print(f"  {tag}: FAILED rc={r.returncode}", flush=True)
        return None
    m = parse_roi(f"{outdir}/stats.txt")
    if "cycles" not in m:
        print(f"  {tag}: no cycles in stats", flush=True)
        return None
    m.update(experiment=exp, kernel="tiled", vl_qw=vl, vl_bits=vl * 128,
             m=M, n=N, k=K, mc=mc, nc=nc, kc=kc,
             breuse_kb=round(kc * N * 4 / 1024, 1),
             l1d_kb=32, l2=L2, l2_kb=int(L2.replace("kB", "")),
             l2_lat=L2_LAT, host_s=dt)
    m["ipc"] = round(m.get("sim_insts", 0) / m["cycles"], 3) if m.get("cycles") else 0
    print(f"  done {tag:34s} Breuse={m['breuse_kb']:>6}kB "
          f"L1D_miss={m.get('l1d_missrate', 0):.3f} IPC={m['ipc']:.2f} ({dt}s)",
          flush=True)
    return m


VL_SWEEP = [1, 2, 4, 8, 16]
GOOD = (64, 32)

KC_CLIFF = [16, 32, 48, 64, 96, 128]

UNSEEN = [(96, 96), (192, 48), (128, 96)]

jobs = {}
for vl in VL_SWEEP:
    jobs[(vl, GOOD[0], GOOD[1])] = ("vl", vl, 64, GOOD[0], GOOD[1])
for kc in KC_CLIFF:
    jobs[(4, 64, kc)] = ("tilecliff", 4, 64, 64, kc)
for kc in (32, 128):
    jobs.setdefault((16, 64, kc), ("tilecliff", 16, 64, 64, kc))
for (nc, kc) in UNSEEN:
    jobs.setdefault((4, nc, kc), ("unseen", 4, 64, nc, kc))

JOBS = list(jobs.values())


def main():
    os.makedirs(OUT, exist_ok=True)
    cols = ["experiment", "kernel", "vl_qw", "vl_bits", "m", "n", "k",
            "mc", "nc", "kc", "breuse_kb", "l1d_kb", "l2", "l2_kb", "l2_lat",
            "cycles", "sim_insts", "ipc", "l1d_missrate", "l2_missrate",
            "l1d_misses", "l2_misses", "sim_seconds", "host_s"]
    print(f">>> held-out {M}x{N}x{K}: {len(JOBS)} runs on {WORKERS} workers",
          flush=True)
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(one_run, *j): j for j in JOBS}
        for fut in as_completed(futs):
            m = fut.result()
            if m:
                rows.append(m)
    rows.sort(key=lambda r: (r["experiment"], r["vl_bits"], r["kc"], r["nc"]))
    with open("results/heldout.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f">>> wrote results/heldout.csv ({len(rows)} rows) in "
          f"{round(time.time()-t0)}s", flush=True)


if __name__ == "__main__":
    main()
