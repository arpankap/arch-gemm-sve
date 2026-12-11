import argparse

import m5
from m5.objects import *

p = argparse.ArgumentParser(description="Arm O3 + L1/L2/DRAM GEMM config")
p.add_argument("--binary", required=True, help="static aarch64 GEMM binary")
p.add_argument("--kernel", default="tiled", choices=["ref", "naive", "tiled"])
p.add_argument("--m", type=int, default=256)
p.add_argument("--n", type=int, default=256)
p.add_argument("--k", type=int, default=256)
p.add_argument("--mc", type=int, default=64)
p.add_argument("--nc", type=int, default=256)
p.add_argument("--kc", type=int, default=256)
p.add_argument("--reps", type=int, default=1)
p.add_argument("--sve-vl", type=int, default=1,
               help="SVE vector length in 128-bit quadwords (1..16)")
p.add_argument("--freq", default="2GHz")
p.add_argument("--l1i", default="32kB")
p.add_argument("--l1d", default="32kB")
p.add_argument("--l2", default="256kB")
p.add_argument("--l1-assoc", type=int, default=8)
p.add_argument("--l2-assoc", type=int, default=16)
p.add_argument("--l2-lat", type=int, default=12,
               help="L2 tag/data/response latency in cycles (DRAM-side knob)")
p.add_argument("--cpu", default="o3", choices=["o3", "atomic"],
               help="o3 = timing OoO (real study); atomic = fast functional check")
args = p.parse_args()

# cache types
class L1ICache(Cache):
    assoc = args.l1_assoc
    tag_latency = 2
    data_latency = 2
    response_latency = 2
    mshrs = 16
    tgts_per_mshr = 20
    size = args.l1i


class L1DCache(Cache):
    assoc = args.l1_assoc
    tag_latency = 2
    data_latency = 2
    response_latency = 2
    mshrs = 16
    tgts_per_mshr = 20
    size = args.l1d


class L2Cache(Cache):
    assoc = args.l2_assoc
    tag_latency = args.l2_lat
    data_latency = args.l2_lat
    response_latency = args.l2_lat
    mshrs = 32
    tgts_per_mshr = 12
    size = args.l2

# system
system = System()
system.clk_domain = SrcClockDomain(clock=args.freq,
                                   voltage_domain=VoltageDomain())
system.mem_mode = "atomic" if args.cpu == "atomic" else "timing"
system.mem_ranges = [AddrRange("2GB")]

if args.cpu == "atomic":
    system.cpu = AtomicSimpleCPU()
else:
    system.cpu = ArmO3CPU()

system.cpu.isa = [ArmISA(sve_vl_se=args.sve_vl)]

system.membus = SystemXBar()
if args.cpu == "atomic":
    system.cpu.icache_port = system.membus.cpu_side_ports
    system.cpu.dcache_port = system.membus.cpu_side_ports
else:
    system.cpu.addTwoLevelCacheHierarchy(L1ICache(), L1DCache(), L2Cache())
    system.cpu.connectCachedPorts(system.membus.cpu_side_ports)

system.cpu.createInterruptController()
system.system_port = system.membus.cpu_side_ports

system.mem_ctrl = MemCtrl()
system.mem_ctrl.dram = DDR4_2400_16x4()
system.mem_ctrl.dram.range = system.mem_ranges[0]
system.mem_ctrl.port = system.membus.mem_side_ports

# workload
process = Process()
process.cmd = [args.binary, args.kernel,
               str(args.m), str(args.n), str(args.k),
               "--mc", str(args.mc), "--nc", str(args.nc), "--kc", str(args.kc),
               "--reps", str(args.reps)]
system.cpu.workload = process
system.cpu.createThreads()
system.workload = SEWorkload.init_compatible(args.binary)

root = Root(full_system=False, system=system)
m5.instantiate()
print(f"[config] cpu={args.cpu} SVE={args.sve_vl}qw({args.sve_vl*128}b) "
      f"L1D={args.l1d} L2={args.l2} freq={args.freq} "
      f"kernel={args.kernel} {args.m}x{args.n}x{args.k}")
exit_event = m5.simulate()
print(f"[config] exited @ tick {m5.curTick()} : {exit_event.getCause()}")
