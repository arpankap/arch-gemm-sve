# Pinned build/run environment for the SVE-GEMM cache study.
#
# Contains ONLY the toolchain (gem5 build deps + the aarch64 compiler).
# gem5 itself is cloned at a pinned tag and built into a Docker volume by
# scripts/setup-gem5.sh, so this image stays small and rebuilds fast.
#
# Runs NATIVELY on arm64 hosts (Apple Silicon via Colima) and as a true
# cross-compile toolchain on x86 hosts -- the kernel is always compiled with
# aarch64-linux-gnu-gcc, so the command is identical either way.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# --- gem5 build dependencies (official list, Ubuntu 24.04) -------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential scons python3-dev git pre-commit \
      zlib1g zlib1g-dev \
      libprotobuf-dev protobuf-compiler libprotoc-dev libgoogle-perftools-dev \
      libboost-all-dev libhdf5-dev \
      python3-pydot python3-venv python3-tk mypy \
      m4 libcapstone-dev libpng-dev libelf-dev pkg-config wget cmake \
      doxygen clang-format \
    # --- aarch64 toolchain for compiling the SVE GEMM kernel ----------------
    && apt-get install -y --no-install-recommends \
      gcc-aarch64-linux-gnu g++-aarch64-linux-gnu \
    # --- handy for quick correctness checks + debugging --------------------
      qemu-user-static gdb-multiarch \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
CMD ["/bin/bash"]
