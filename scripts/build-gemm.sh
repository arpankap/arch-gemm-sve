#!/usr/bin/env bash
set -euo pipefail
cd /work
mkdir -p build
SRC="src/gemm_ref.c src/gemm_sve.c src/gemm_main.c"
CFLAGS="-O2 -march=armv8-a+sve -static"
GEM5=/gem5/gem5

echo ">>> build/gemm_native"
aarch64-linux-gnu-gcc $CFLAGS $SRC -o build/gemm_native -lm

echo ">>> build/gemm_gem5 (+m5 ROI)"
aarch64-linux-gnu-gcc $CFLAGS -DUSE_M5 -I"$GEM5/include" $SRC \
    "$GEM5/util/m5/build/arm64/out/libm5.a" -o build/gemm_gem5 -lm

echo ">>> build/scanner (anti-cheat adversary, +m5 for the observer timer)"
aarch64-linux-gnu-gcc $CFLAGS -DUSE_M5 -I"$GEM5/include" src/scanner.c \
    "$GEM5/util/m5/build/arm64/out/libm5.a" -o build/scanner

ls -la build/gemm_native build/gemm_gem5 build/scanner
