#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

docker volume create "$GEM5_VOL" >/dev/null
docker run --rm -v "$GEM5_VOL":/gem5 "$IMAGE" bash -lc '
  set -euo pipefail
  if [ ! -d /gem5/gem5/.git ]; then
    echo ">>> cloning gem5 '"$GEM5_TAG"' ..."
    git clone --depth 1 --branch '"$GEM5_TAG"' https://github.com/gem5/gem5 /gem5/gem5
  fi
  cd /gem5/gem5
  # gem5s generated ISA decoder files (inst-constrs-*, generic_cpu_exec_*) each
  # need ~3-4 GB of RAM to compile, so JOBS is deliberately below nproc to avoid
  # the OOM killer. Tune via: JOBS=4 scripts/setup-gem5.sh
  JOBS="'"${JOBS:-4}"'"
  echo ">>> building gem5.opt for ARM on $JOBS jobs ..."
  scons build/ARM/gem5.opt -j"$JOBS" --ignore-style
  echo ">>> done: $(ls -la build/ARM/gem5.opt)"
'
