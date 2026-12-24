# SpGEMM Benchmark (`GALATIC` CUDA vs `spla` OpenCL vs `SuiteSparse:GraphBLAS` CPU)

## Quick Start (Default Tile: `256, 1, 2, 4, 2, 16, 256, 8`)
```bash
git clone -b mxm-opencl https://github.com/fox56tm/spla.git
cd spla/mxm_bench
./run_bench.py
```
This builds all 3 benchmarks, downloads any missing matrices, runs 5 warmup + 30 timed iterations on all graphs and 5 semirings, verifies every iteration across all 3 implementations, prints detected CPU/GPU info, and writes `mxm_bench_results.md` / `.csv` (plus `mismatch.md` only if any discrepancy is found).

## Prerequisites (Must Be Installed on Machine)
- **CUDA Toolkit** (`nvcc`, `nvidia-smi`), **OpenCL** runtime/ICD, **CMake**, **g++**, **git**, **python3**

## Auto-Downloaded / Reused on First Run
- Uses the parent `spla` repository directly
- Clones `GALATIC/` (`https://github.com/richardlett/GALATIC.git`) into `mxm_bench/GALATIC`
- Uses an installed **SuiteSparse:GraphBLAS** (or `--graphblas-dir` / `GRAPHBLAS_DIR`); if not found, clones `SuiteSparse:GraphBLAS` (`stable`) into `mxm_bench/GraphBLAS` and builds it locally
- Checks `$SPLA_BENCH_DATA` (`~/spla-bench-data`) and `mxm_bench/matrices/` for existing `.mtx` files; downloads missing graphs from SuiteSparse (`sparse.tamu.edu` with `suitesparse-collection-website.herokuapp.com` fallback)

---

## Optional Parameters & Examples

### Run Variants
```bash
# Tile
./run_bench.py --retain-per-thread 4

# Run only selected graphs and semirings
./run_bench.py --graphs "amazon-2008 coPapersDBLP" --semirings "plus_times pair_min"

# Resume after a failure or interruption (automatic by default; skips completed pairs)
./run_bench.py

# Start from a specific graph/semiring, or stop immediately on first error
./run_bench.py --from-graph cit-Patents --from-semiring pair_min --stop-on-error

# Use a custom SuiteSparse:GraphBLAS installation prefix
./run_bench.py --graphblas-dir /path/to/graphblas

# Clean start (ignore previous CSVs)
./run_bench.py --fresh

# Remove downloaded repos (GALATIC, GraphBLAS), matrices, and binaries (keeps CSVs and results)
./run_bench.py --clean
```

### All CLI Flags / Environment Variables
- `--graphs "..."` / `GRAPHS` — graph names or `.mtx` paths (default: `road_usa road_central rgg_n_2_24_s0 nlpkkt160 nlpkkt200 Flan_1565 amazon-2008 amazon0302 roadNet-CA coAuthorsCiteseer belgium_osm cit-Patents coPapersDBLP`)
- `--semirings "..."` / `SEMIRINGS` — default: `"plus_times min_plus lor_land pair_min pair_plus"`
- `--warmup N` / `WARMUP` — warmup iterations (default: `5`)
- `--niters N` / `NITERS` — timed iterations (default: `30`)
- `--verify-each-iter 0|1` / `VERIFY_EACH_ITER` — check `nnz`, `checksum`, `hash` on every iteration (default: `1`)
- `--skip-download` / `SKIP_DOWNLOAD=1` — do not download missing matrices
- `--fresh` / `RESUME=0` — wipe previous CSVs and run from scratch
- `--clean` — remove downloaded repos (`GALATIC`, `GraphBLAS`), matrices, binaries, and temp files (keeps raw CSVs and `mxm_bench_results.*`), then exit
- `--from-graph NAME` / `--from-semiring SR` — start from a specific graph/semiring
- `--stop-on-error` / `STOP_ON_ERROR=1` — stop on first failure

**GPU Tile Parameters** (applied identically to both `GALATIC` and `spla`):
- `--threads N` (`THREADS=256`)
- `--blocks-per-mp N` (`BLOCKS_PER_MP=1`)
- `--nnz-per-thread N` (`NNZ_PER_THREAD=2`)
- `--input-per-thread N` (`INPUT_PER_THREAD=4`)
- `--retain-per-thread N` (`RETAIN_PER_THREAD=2`)
- `--max-chunks N` (`MAX_CHUNKS=16`)
- `--max-chunks-gen N` (`MAX_CHUNKS_GEN=256`)
- `--path-options N` (`PATH_OPTIONS=8`)

**GraphBLAS / Repo Overrides:** `--graphblas-dir PATH` (or `GRAPHBLAS_DIR`), `ENABLE_GALATIC`, `ENABLE_SPLA`, `ENABLE_GRAPHBLAS`, `GALATIC_REPO`, `GALATIC_DIR`, `GRAPHBLAS_REPO`, `GRAPHBLAS_SRC_DIR`, `SPLA_BENCH_DATA`, `MATRICES_DIR`, `CUDA_ARCH`

### GPU / OpenCL Device Selection
- **Default:** `GALATIC` uses CUDA device `0` (respecting `CUDA_VISIBLE_DEVICES`). If `SPLA_OPENCL_PLATFORM` is unset, `run_bench.py` auto-selects the NVIDIA OpenCL platform/device matching the active CUDA GPU by name (`nvidia-smi` + `clinfo -l`), avoiding accidental iGPU selection. Otherwise `spla` defaults to OpenCL platform `0`, GPU device `0`.
- **Manual override:**
  - `CUDA_VISIBLE_DEVICES=1 ./run_bench.py` — run both on GPU `1` (auto-matches `spla` by name for distinct GPU models).
  - `CUDA_VISIBLE_DEVICES=1 SPLA_OPENCL_DEVICE=1 ./run_bench.py` — required for two identical NVIDIA GPUs (matched by name otherwise).
  - `SPLA_OPENCL_PLATFORM=<P> SPLA_OPENCL_DEVICE=<D> ./run_bench.py` — force exact OpenCL platform/device for `spla` (see `clinfo -l`).

## Outputs (stored in `results/` by default, override via `RESULTS_DIR`)
- `results/results_{galatic,spla,graphblas}.csv` — per-case summary (`mean_ms`, `min_ms`, `nnz_R`, `checksum`, `hash`)
- `results/iter_checks_{galatic,spla,graphblas}.csv` — raw per-iteration measurements (`iter`, `warmup`, `time_ms`, `nnz_R`, `checksum`, `hash`)
- `results/mxm_bench_results.md` / `results/mxm_bench_results.csv` (includes detected CPU & GPU hardware info)
- `results/mismatch.md` (created **only** if any iteration or final result differs across the 3 implementations)
- `results/bench_errors.log` (details on failed runs, if any)
