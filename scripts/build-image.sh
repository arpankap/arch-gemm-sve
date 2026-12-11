#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
docker build -t "$IMAGE" -f "$PROJ/Dockerfile" "$PROJ"
echo "Built $IMAGE"
