#!/usr/bin/env python3
import csv
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

GEM5 = os.environ.get("GEM5", "/gem5/gem5/build/ARM/gem5.opt")
BIN = "build/gemm_gem5"
CFG = "gem5-configs/gemm_system.py"
OUT = "results/dataiter"

M = N = K = 256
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


def one_run(exp, vl, mc, nc, kc, l1d_kb, l2_kb, l2_lat):
    tag = f"{exp}_vl{vl}_nc{nc}_kc{kc}_l1d{l1d_kb}_l2{l2_kb}"
    outdir = f"{OUT}/{tag}"
    cmd = [GEM5, f"--outdir={outdir}", CFG,
           "--binary", BIN, "--kernel", "tiled",
           "--m", str(M), "--n", str(N), "--k", str(K),
           "--mc", str(mc), "--nc", str(nc), "--kc", str(kc),
           "--sve-vl", str(vl), "--l1i", "32kB", "--l1d", f"{l1d_kb}kB",
           "--l2", f"{l2_kb}kB", "--l2-lat", str(l2_lat)]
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
             l1d_kb=l1d_kb, l2_kb=l2_kb, l2_lat=l2_lat, host_s=dt)
    m["ipc"] = round(m.get("sim_insts", 0) / m["cycles"], 3) if m.get("cycles") else 0
    print(f"  done {tag:40s} Breuse={m['breuse_kb']:>6}kB "
          f"IPC={m['ipc']:.2f} cyc/MNK={m['cycles']/(M*N*K):.4f} ({dt}s)",
          flush=True)
    return m


VL = [1, 2, 4, 8, 16]
JOBS = []
for vl in VL:
    JOBS.append(("floorL1", vl, 64, 64, 16, 32, 1024, 12))
    JOBS.append(("floorL2", vl, 64, 64, 64, 32, 1024, 12))
for kc in [128, 144, 160, 176, 192, 208, 224]:
    JOBS.append(("flgap", 4, 64, 64, kc, 32, 256, 12))


def main():
    os.makedirs(OUT, exist_ok=True)
    cols = ["experiment", "kernel", "vl_qw", "vl_bits", "m", "n", "k",
            "mc", "nc", "kc", "breuse_kb", "l1d_kb", "l2_kb", "l2_lat",
            "cycles", "sim_insts", "ipc", "l1d_missrate", "l2_missrate",
            "l1d_misses", "l2_misses", "sim_seconds", "host_s"]
    print(f">>> data-iteration: {len(JOBS)} runs on {WORKERS} workers", flush=True)
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(one_run, *j): j for j in JOBS}
        for fut in as_completed(futs):
            m = fut.result()
            if m:
                rows.append(m)
    rows.sort(key=lambda r: (r["experiment"], r["vl_bits"], r["kc"]))
    with open("results/dataiter.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f">>> wrote results/dataiter.csv ({len(rows)} rows) in "
          f"{round(time.time()-t0)}s", flush=True)


if __name__ == "__main__":
    main()
