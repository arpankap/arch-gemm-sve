#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec docker run --rm -it \
  -v "$PROJ":/work \
  -v "$GEM5_VOL":/gem5 \
  -e GEM5="$GEM5_BIN" \
  -w /work \
  "$IMAGE" bash
