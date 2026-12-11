#!/usr/bin/env python3
import csv
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

GEM5 = os.environ.get("GEM5", "/gem5/gem5/build/ARM/gem5.opt")
BIN = "build/gemm_gem5"
CFG = "gem5-configs/gemm_system.py"
OUT = "results/l1_sweep"

M = N = K = 256
L1I, L2 = "32kB", "256kB"
KERNELS = ["naive", "tiled"]
VLS = [1, 2, 4, 8, 16]
L1D_SIZES = ["16kB", "32kB", "64kB", "128kB", "256kB"]
WORKERS = 5

WANT = {
    "sim_seconds":  "simSeconds",
    "sim_insts":    "simInsts",
    "cycles":       "system.cpu.numCycles",
    "l1d_missrate": "system.cpu.dcache.overallMissRate::total",
    "l1i_missrate": "system.cpu.icache.overallMissRate::total",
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


def one_run(kernel, vl, l1d):
    tag = f"{kernel}_vl{vl}_l1d{l1d}"
    outdir = f"{OUT}/{tag}"
    cmd = [GEM5, f"--outdir={outdir}", CFG,
           "--binary", BIN, "--kernel", kernel,
           "--m", str(M), "--n", str(N), "--k", str(K),
           "--sve-vl", str(vl), "--l1i", L1I, "--l1d", l1d, "--l2", L2]
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = round(time.time() - t0, 1)
    if r.returncode != 0:
        print(f"  {tag}: FAILED rc={r.returncode}")
        return None
    m = parse_roi(f"{outdir}/stats.txt")
    m.update(kernel=kernel, vl_qw=vl, vl_bits=vl * 128,
             l1d=l1d, l1d_kb=int(l1d.replace("kB", "")), host_s=dt)
    m["ipc"] = round(m.get("sim_insts", 0) / m["cycles"], 3) if m.get("cycles") else 0
    print(f"  done {tag:24s} cycles={int(m.get('cycles', 0)):>9d} "
          f"L1D_miss={m.get('l1d_missrate', 0):.3f} ({dt}s)")
    return m


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(k, vl, l1d) for k in KERNELS for vl in VLS for l1d in L1D_SIZES]
    print(f">>> {len(jobs)} runs on {WORKERS} workers")
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(one_run, *j): j for j in jobs}
        for fut in as_completed(futs):
            m = fut.result()
            if m:
                rows.append(m)
    rows.sort(key=lambda r: (r["kernel"], r["l1d_kb"], r["vl_bits"]))
    cols = ["kernel", "vl_qw", "vl_bits", "l1d", "l1d_kb", "cycles",
            "sim_insts", "ipc", "l1d_missrate", "l1i_missrate", "l2_missrate",
            "l1d_misses", "l2_misses", "sim_seconds", "host_s"]
    with open("results/l1_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f">>> wrote results/l1_sweep.csv ({len(rows)} rows) in "
          f"{round(time.time() - t0)}s wall")


if __name__ == "__main__":
    main()
