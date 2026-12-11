import argparse

import m5
from m5.objects import *

parser = argparse.ArgumentParser(description="Arm SE config that prints SVE VL.")
parser.add_argument("binary", help="static aarch64 binary to run")
parser.add_argument(
    "--sve-vl", type=int, default=1,
    help="SVE vector length in 128-bit quadwords (1..16 => 128..2048 bits)",
)
args = parser.parse_args()

system = System()
system.clk_domain = SrcClockDomain(clock="1GHz", voltage_domain=VoltageDomain())
system.mem_mode = "atomic"
system.mem_ranges = [AddrRange("512MB")]

system.cpu = AtomicSimpleCPU()
system.cpu.isa = [ArmISA(sve_vl_se=args.sve_vl)]

system.membus = SystemXBar()
system.cpu.icache_port = system.membus.cpu_side_ports
system.cpu.dcache_port = system.membus.cpu_side_ports
system.cpu.createInterruptController()

system.mem_ctrl = MemCtrl()
system.mem_ctrl.dram = DDR4_2400_16x4()
system.mem_ctrl.dram.range = system.mem_ranges[0]
system.mem_ctrl.port = system.membus.mem_side_ports

system.system_port = system.membus.cpu_side_ports

process = Process()
process.cmd = [args.binary]
system.cpu.workload = process
system.cpu.createThreads()
system.workload = SEWorkload.init_compatible(args.binary)

root = Root(full_system=False, system=system)
m5.instantiate()
print(f"[config] requested SVE VL = {args.sve_vl} quadwords "
      f"= {args.sve_vl * 128} bits")
exit_event = m5.simulate()
print(f"[config] exited @ tick {m5.curTick()} : {exit_event.getCause()}")
