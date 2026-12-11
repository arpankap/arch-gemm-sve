#!/usr/bin/env bash
set -euo pipefail
GEM5="${GEM5:-/gem5/gem5/build/ARM/gem5.opt}"
cd /work
mkdir -p build results

echo ">>> compiling sve_vl_probe (aarch64, static, armv8-a+sve)"
aarch64-linux-gnu-gcc -O2 -march=armv8-a+sve -static \
    src/sve_vl_probe.c -o build/sve_vl_probe
aarch64-linux-gnu-readelf -h build/sve_vl_probe | grep -E 'Class|Machine|Type'

echo ">>> native sanity via qemu-user (its VL is NOT gem5's -- just proves SVE runs):"
qemu-aarch64-static build/sve_vl_probe || echo "(qemu run failed; non-fatal)"

echo ""
echo ">>> running under gem5 at VL = 1,2,4,8,16 quadwords"
: > results/vl_probe.txt
for q in 1 2 4 8 16; do
  out=$("$GEM5" --outdir="results/m5_vl${q}" gem5-configs/se_probe.py \
            build/sve_vl_probe --sve-vl "$q" 2>/dev/null)
  rep=$(echo "$out" | grep "SVE vector length" || echo "NO OUTPUT")
  chk=$(echo "$out" | grep "SVE reduction"     || echo "")
  printf "requested %2s qw (%4s bits) -> %s\n" "$q" "$((q*128))" "$rep" \
      | tee -a results/vl_probe.txt
  [ -n "$chk" ] && echo "    $chk" | tee -a results/vl_probe.txt
done
echo ""
echo ">>> done. Summary in results/vl_probe.txt"
