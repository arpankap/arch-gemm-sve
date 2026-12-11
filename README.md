# Leveraging AI to Model Cache Bottlenecks for Wide Vector GEMM

Characterizes and models the cache bottlenecks of a tiled SVE GEMM kernel as the
vector width scales from 128 to 2048 bits, using cycle level gem5 simulation and
a lightweight analytical model.

## Requirements

- **Docker** (native on Linux; Colima or Docker Desktop on macOS / Apple Silicon).
  All kernel compilation and gem5 simulation run inside a pinned image.
- **Python 3 with `numpy` and `matplotlib`** on the host, used only to fit the
  model and render the figures.

## Reproducing the results

The pipeline has four stages: build the environment, build the kernels, run the
gem5 sweeps, then fit the model and render the figures. Everything involving gem5
runs inside the Docker image; only the plotting runs on the host. Run all commands
from the repository root.

### 1. Build the toolchain image and gem5

```bash
./scripts/build-image.sh
```

```bash
./scripts/setup-gem5.sh
```

`build-image.sh` builds the Ubuntu + `aarch64` cross-compiler image from
`Dockerfile`. `setup-gem5.sh` clones gem5 at a pinned tag and builds `gem5.opt`
into a Docker volume; this is the slow step. Tune parallelism if you hit memory
limits: `JOBS=4 ./scripts/setup-gem5.sh`.

### 2. Build the GEMM kernels

```bash
./scripts/run.sh "bash scripts/build-gemm.sh"
```

Produces `build/gemm_gem5` (instrumented with m5 ROI markers), `build/gemm_native`,
and `build/scanner`.

### 3. Run the gem5 experiments

Each driver sweeps a set of parameters and writes a CSV into `results/`:

```bash
./scripts/run.sh "python3 experiments/run_baseline.py"
```

```bash
./scripts/run.sh "python3 experiments/run_l1_sweep.py"
```

```bash
./scripts/run.sh "python3 experiments/run_week4.py"
```

```bash
./scripts/run.sh "python3 experiments/run_week6.py"
```

```bash
./scripts/run.sh "python3 experiments/run_dataiter.py"
```

For an interactive container shell instead, use `./scripts/shell.sh`.

### 4. Fit the model and generate the figures

On the host (needs `numpy` and `matplotlib`), the plotting scripts read the CSVs
and write PNGs back into `results/`:

```bash
python3 model/plot_baseline.py
```

```bash
python3 model/plot_model.py
```

```bash
python3 model/plot_l1_sweep.py
```

```bash
python3 model/plot_week4.py
```

```bash
python3 model/validate_week6.py
```

`plot_baseline.py` produces the characterization plot (`results/baseline.png`), and
`plot_model.py` produces the bottleneck region map and the predicted-vs-measured
validation plot (`results/bottleneck_map.png`, `results/model_validation.png`). The
analytical model itself (calibration and prediction) lives in
`model/bottleneck_model.py`, which the plotting scripts import.

## Layout

- `src/` — tiled and naive SVE GEMM kernels (C with SVE intrinsics) plus a scalar reference
- `gem5-configs/` — gem5 system configuration
- `experiments/` — parameter-sweep drivers that run gem5 and parse ROI stats into `results/*.csv`
- `model/` — the analytical model, its calibration/iteration code, and the plotting scripts
- `results/` — collected CSV datasets and generated figures
- `scripts/` — Docker build/run helpers (`Dockerfile` pins the build environment)\
