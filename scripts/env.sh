#!/usr/bin/env bash
IMAGE="sve-gemm-env:v1"
GEM5_TAG="v25.1.0.1"
GEM5_VOL="sve-gem5"
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GEM5_BIN="/gem5/gem5/build/ARM/gem5.opt"
