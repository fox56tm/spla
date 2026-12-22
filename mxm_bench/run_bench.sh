#!/usr/bin/env bash
# Run GALATIC (CUDA), spla (OpenCL), and SuiteSparse:GraphBLAS (CPU) SpGEMM benchmarks
# Lives inside spla/mxm_bench/ (uses the parent spla repo directly).
# Usage: ./run_bench.sh [options] [graph1|path1.mtx ...]
#
# Options / Env:
#   --graphs "..."             Space-separated graph names or .mtx paths
#                              (default: 13 graphs from mismatch_spla_galatic.md)
#   --semirings "..."          (default: "plus_times min_plus lor_land pair_min pair_plus")
#   --warmup N                 (default: 5)
#   --niters N                 (default: 30)
#   --verify-each-iter 0|1     (default: 1)
#   --skip-download            Do not download missing matrices via wget
#   --fresh                    Ignore previous CSVs and run everything from scratch (default: resume)
#   --clean                    Remove downloaded repos, matrices, binaries, and temp files (keeps CSVs and results), then exit
#   --from-graph NAME          Skip graphs before NAME
#   --from-semiring SR         Skip semirings before SR (on the starting graph)
#   --stop-on-error            Stop immediately if any benchmark run fails
#
# Tile parameters (default: 256, 1, 2, 4, 2, 16, 256, 8):
#   --threads N                THREADS=256
#   --blocks-per-mp N          BLOCKS_PER_MP=1
#   --nnz-per-thread N         NNZ_PER_THREAD=2
#   --input-per-thread N       INPUT_PER_THREAD=4
#   --retain-per-thread N      RETAIN_PER_THREAD=2
#   --max-chunks N             MAX_CHUNKS=16
#   --max-chunks-gen N         MAX_CHUNKS_GEN=256
#   --path-options N           PATH_OPTIONS=8
#
# GraphBLAS / Repo overrides:
#   --graphblas-dir PATH       Root prefix of custom SuiteSparse:GraphBLAS (CMAKE_PREFIX_PATH)
#   GRAPHBLAS_DIR=...          Same as --graphblas-dir
#   ENABLE_GALATIC=0|1         (default: 1)
#   ENABLE_SPLA=0|1            (default: 1)
#   ENABLE_GRAPHBLAS=0|1       (default: 1)
#   GALATIC_REPO=https://github.com/richardlett/GALATIC.git

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$DIR/$(basename "${BASH_SOURCE[0]}")"
SPLA_DIR="$(cd "$DIR/.." && pwd)"
cd "$DIR"

WARMUP="${WARMUP:-5}"
NITERS="${NITERS:-30}"
SEMIRINGS="${SEMIRINGS:-plus_times min_plus lor_land pair_min pair_plus}"
VERIFY_EACH_ITER="${VERIFY_EACH_ITER:-1}"
ENABLE_GALATIC="${ENABLE_GALATIC:-1}"
ENABLE_SPLA="${ENABLE_SPLA:-1}"
ENABLE_GRAPHBLAS="${ENABLE_GRAPHBLAS:-1}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
RESUME="${RESUME:-1}"
FROM_GRAPH="${FROM_GRAPH:-}"
FROM_SEMIRING="${FROM_SEMIRING:-}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"

# Tile parameters
THREADS="${THREADS:-256}"
BLOCKS_PER_MP="${BLOCKS_PER_MP:-1}"
NNZ_PER_THREAD="${NNZ_PER_THREAD:-2}"
INPUT_PER_THREAD="${INPUT_PER_THREAD:-4}"
RETAIN_PER_THREAD="${RETAIN_PER_THREAD:-2}"
MAX_CHUNKS="${MAX_CHUNKS:-16}"
MAX_CHUNKS_GEN="${MAX_CHUNKS_GEN:-256}"
PATH_OPTIONS="${PATH_OPTIONS:-8}"

GALATIC_REPO="${GALATIC_REPO:-https://github.com/richardlett/GALATIC.git}"
GALATIC_DIR="${GALATIC_DIR:-$DIR/GALATIC}"
SPLA_BENCH_DATA="${SPLA_BENCH_DATA:-$HOME/spla-bench-data}"
MATRICES_DIR="${MATRICES_DIR:-$DIR/matrices}"

DEFAULT_GRAPHS=(road_usa road_central rgg_n_2_24_s0 nlpkkt160 nlpkkt200 Flan_1565 amazon-2008 amazon0302 roadNet-CA coAuthorsCiteseer belgium_osm cit-Patents coPapersDBLP)
CLI_GRAPHS=()

usage() {
    sed -n '2,36p' "$SCRIPT_PATH" | sed 's/^# \{0,1\}//'
    exit 0
}

clean_bench() {
    echo "Cleaning downloaded repo (GALATIC), matrices, binaries, and temp files in $DIR (keeping results and raw CSVs)..."
    rm -rf \
        "$DIR/GALATIC" \
        "$DIR/build" \
        "$DIR/matrices" \
        "$DIR/compat_inc" \
        "$DIR/__pycache__" \
        "$DIR/mxm_galatic" \
        "$DIR/mxm_spla" \
        "$DIR/mxm_graphblas" \
        "$DIR"/*.tar.gz \
        "$DIR/bench_errors.log"
    echo "Clean complete."
    exit 0
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help) usage ;;
        --clean) clean_bench ;;
        --graphs) GRAPHS="$2"; shift 2 ;;
        --semirings) SEMIRINGS="$2"; shift 2 ;;
        --warmup) WARMUP="$2"; shift 2 ;;
        --niters) NITERS="$2"; shift 2 ;;
        --verify-each-iter) VERIFY_EACH_ITER="$2"; shift 2 ;;
        --skip-download) SKIP_DOWNLOAD=1; shift ;;
        --fresh) RESUME=0; shift ;;
        --from-graph) FROM_GRAPH="$2"; shift 2 ;;
        --from-semiring) FROM_SEMIRING="$2"; shift 2 ;;
        --stop-on-error) STOP_ON_ERROR=1; shift ;;
        --threads) THREADS="$2"; shift 2 ;;
        --blocks-per-mp) BLOCKS_PER_MP="$2"; shift 2 ;;
        --nnz-per-thread) NNZ_PER_THREAD="$2"; shift 2 ;;
        --input-per-thread) INPUT_PER_THREAD="$2"; shift 2 ;;
        --retain-per-thread) RETAIN_PER_THREAD="$2"; shift 2 ;;
        --max-chunks) MAX_CHUNKS="$2"; shift 2 ;;
        --max-chunks-gen) MAX_CHUNKS_GEN="$2"; shift 2 ;;
        --path-options) PATH_OPTIONS="$2"; shift 2 ;;
        --graphblas-dir) GRAPHBLAS_DIR="$2"; shift 2 ;;
        --) shift; CLI_GRAPHS+=("$@"); break ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) CLI_GRAPHS+=("$1"); shift ;;
    esac
done

OUT_GAL_CSV="$DIR/results_galatic.csv"
OUT_SPLA_CSV="$DIR/results_spla.csv"
OUT_GB_CSV="$DIR/results_graphblas.csv"
OUT_GAL_ITERS_CSV="$DIR/iter_checks_galatic.csv"
OUT_SPLA_ITERS_CSV="$DIR/iter_checks_spla.csv"
OUT_GB_ITERS_CSV="$DIR/iter_checks_graphblas.csv"
ERR_LOG="$DIR/bench_errors.log"

echo "=== Tile config: Threads=$THREADS BlocksPerMP=$BLOCKS_PER_MP NNZPerThread=$NNZ_PER_THREAD InputPerThread=$INPUT_PER_THREAD RetainPerThread=$RETAIN_PER_THREAD MaxChunks=$MAX_CHUNKS MaxChunksGen=$MAX_CHUNKS_GEN PathOpts=$PATH_OPTIONS ==="

missing_tools=()
required_tools=(git cmake g++ wget tar python3)
[ "$ENABLE_GALATIC" = "1" ] && required_tools+=(nvcc)
for tool in "${required_tools[@]}"; do
    command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
done
if [ "${#missing_tools[@]}" -gt 0 ]; then
    echo "ERROR: missing required tool(s) in PATH: ${missing_tools[*]}" >&2
    exit 1
fi

if [ "$ENABLE_GALATIC" = "1" ]; then
    echo "=== [1/3] Preparing GALATIC (using spla at $SPLA_DIR) ==="
    if [ ! -d "$GALATIC_DIR/.git" ] && [ ! -d "$GALATIC_DIR/include" ]; then
        git clone --depth 1 "$GALATIC_REPO" "$GALATIC_DIR"
    fi
    # Silence upstream GALATIC unconditional debug printf when (colBits + rowBits > 32)
    if [ -f "$GALATIC_DIR/include/device/acSpGEMM_SpGEMM.cuh" ]; then
        sed -i 's|^\([[:space:]]*\)printf("colRange: %u rowRange: %u|\1// printf("colRange: %u rowRange: %u|' \
            "$GALATIC_DIR/include/device/acSpGEMM_SpGEMM.cuh"
    fi
else
    echo "=== [1/3] Skipping GALATIC (ENABLE_GALATIC=0) ==="
fi

echo "=== [2/3] Building benchmarks via CMake ==="
cmake_args=(
    -DCMAKE_BUILD_TYPE=Release
    -DENABLE_GALATIC="$( [ "$ENABLE_GALATIC" = "1" ] && echo ON || echo OFF )"
    -DENABLE_SPLA="$( [ "$ENABLE_SPLA" = "1" ] && echo ON || echo OFF )"
    -DENABLE_GRAPHBLAS="$( [ "$ENABLE_GRAPHBLAS" = "1" ] && echo ON || echo OFF )"
    -DGALATIC_DIR="$GALATIC_DIR"
    -DGALATIC_THREADS="$THREADS"
    -DGALATIC_BLOCKS_PER_MP="$BLOCKS_PER_MP"
    -DGALATIC_NNZ_PER_THREAD="$NNZ_PER_THREAD"
    -DGALATIC_INPUT_PER_THREAD="$INPUT_PER_THREAD"
    -DGALATIC_RETAIN_PER_THREAD="$RETAIN_PER_THREAD"
    -DGALATIC_MAX_CHUNKS="$MAX_CHUNKS"
    -DGALATIC_MAX_CHUNKS_GEN="$MAX_CHUNKS_GEN"
    -DGALATIC_PATH_OPTIONS="$PATH_OPTIONS"
)
if [ -n "${CUDA_ARCH:-}" ]; then
    cmake_args+=(-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH#sm_}")
fi
if [ -n "${GRAPHBLAS_DIR:-}" ]; then
    cmake_args+=(-UGraphBLAS_DIR -DCMAKE_PREFIX_PATH="$GRAPHBLAS_DIR" -DGraphBLAS_ROOT="$GRAPHBLAS_DIR")
fi

cmake -S "$DIR" -B "$DIR/build" "${cmake_args[@]}"
cmake --build "$DIR/build" -j"$(nproc)"

suitesparse_group() {
    case "$1" in
        amazon-2008) echo "LAW" ;;
        amazon0302|roadNet-CA|cit-Patents) echo "SNAP" ;;
        road_usa|road_central|rgg_n_2_24_s0|coAuthorsCiteseer|belgium_osm|coPapersDBLP) echo "DIMACS10" ;;
        nlpkkt160|nlpkkt200) echo "Schenk" ;;
        Flan_1565) echo "Janna" ;;
        *) return 1 ;;
    esac
}

find_existing_mtx() {
    local name="$1"
    for cand in \
        "$MATRICES_DIR/$name/$name.mtx" \
        "$MATRICES_DIR/$name.mtx" \
        "$SPLA_BENCH_DATA/$name.mtx" \
        "$SPLA_BENCH_DATA/$name/$name.mtx"; do
        if [ -f "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

resolve_or_download_mtx() {
    local item="$1"
    if [ -f "$item" ]; then
        echo "$item"
        return 0
    fi

    local name="${item%.mtx}"
    local existing=""
    if existing="$(find_existing_mtx "$name")"; then
        echo ">>> Using existing matrix: $existing" >&2
        echo "$existing"
        return 0
    fi

    if [ "$SKIP_DOWNLOAD" = "1" ]; then
        echo "ERROR: matrix '$item' not found and SKIP_DOWNLOAD=1" >&2
        return 1
    fi

    local group
    if [[ "$name" == */* ]]; then
        group="${name%%/*}"
        name="${name##*/}"
        if existing="$(find_existing_mtx "$name")"; then
            echo ">>> Using existing matrix: $existing" >&2
            echo "$existing"
            return 0
        fi
    else
        group="$(suitesparse_group "$name")" || {
            echo "ERROR: unknown SuiteSparse group for '$item' (pass Group/Name or .mtx path)" >&2
            return 1
        }
    fi

    mkdir -p "$MATRICES_DIR"
    local tmp_tgz="$MATRICES_DIR/${name}.tar.gz"
    local downloaded=0
    for host in "https://sparse.tamu.edu" "https://suitesparse-collection-website.herokuapp.com"; do
        local url="${host}/MM/${group}/${name}.tar.gz"
        echo ">>> Downloading $group/$name from $host..." >&2
        if wget -q --show-progress -O "$tmp_tgz" "$url" && [ -s "$tmp_tgz" ]; then
            downloaded=1
            break
        fi
        rm -f "$tmp_tgz"
    done

    if [ "$downloaded" -ne 1 ]; then
        echo "ERROR: failed to download $group/$name from all SuiteSparse mirrors" >&2
        return 1
    fi

    tar -xzf "$tmp_tgz" -C "$MATRICES_DIR"
    rm -f "$tmp_tgz"

    if [ -f "$MATRICES_DIR/$name/$name.mtx" ]; then
        echo "$MATRICES_DIR/$name/$name.mtx"
        return 0
    fi
    echo "ERROR: extracted archive did not contain $MATRICES_DIR/$name/$name.mtx" >&2
    return 1
}

declare -a GRAPH_SPECS=()
if [ "${#CLI_GRAPHS[@]}" -gt 0 ]; then
    GRAPH_SPECS=("${CLI_GRAPHS[@]}")
elif [ -n "${GRAPHS:-}" ]; then
    read -r -a GRAPH_SPECS <<< "$GRAPHS"
else
    GRAPH_SPECS=("${DEFAULT_GRAPHS[@]}")
fi

declare -a GRAPH_FILES=()
for spec in "${GRAPH_SPECS[@]}"; do
    GRAPH_FILES+=("$(resolve_or_download_mtx "$spec")")
done

read -r -a SEMIRING_LIST <<< "$SEMIRINGS"

init_csv_files() {
    local force="$1"
    for f in "$OUT_GAL_CSV" "$OUT_SPLA_CSV" "$OUT_GB_CSV"; do
        if [ "$force" = "1" ] || [ ! -s "$f" ]; then
            echo "graph,semiring,N,nnz_A,nnz_R,checksum,hash,mean_ms,min_ms" > "$f"
        fi
    done
    for f in "$OUT_GAL_ITERS_CSV" "$OUT_SPLA_ITERS_CSV" "$OUT_GB_ITERS_CSV"; do
        if [ "$force" = "1" ] || [ ! -s "$f" ]; then
            echo "graph,semiring,iter,warmup,time_ms,nnz_R,checksum,hash" > "$f"
        fi
    done
    if [ "$force" = "1" ]; then
        : > "$ERR_LOG"
    fi
}

if [ "$RESUME" = "0" ]; then
    init_csv_files 1
else
    init_csv_files 0
fi

is_completed() {
    local csv_file="$1"
    local gname="$2"
    local sr="$3"
    [ "$RESUME" = "1" ] || return 1
    [ -f "$csv_file" ] || return 1
    awk -F, -v g="$gname" -v s="$sr" '
        NR > 1 && $1 == g && $2 == s && ($3 == "OOM" || ($3 != "FAILED" && $8 != "")) { found = 1 }
        END { exit(found ? 0 : 1) }
    ' "$csv_file"
}

purge_pair_rows() {
    local csv_file="$1"
    local gname="$2"
    local sr="$3"
    [ -f "$csv_file" ] || return 0
    local tmp
    tmp="$(mktemp)"
    awk -F, -v g="$gname" -v s="$sr" 'NR == 1 || !($1 == g && $2 == s)' "$csv_file" > "$tmp"
    mv "$tmp" "$csv_file"
}

record_row() {
    local prefix="$1"
    local gname="$2"
    local sr="$3"
    local line="$4"
    local out_csv="$5"
    if [ -z "$line" ]; then
        echo "FAILED ($prefix): $gname [$sr]" >&2
        echo "$gname,$sr,FAILED,,,,,," >> "$out_csv"
        return 1
    fi
    local N nnzA nnzR csum hval mean minv
    N="$(echo "$line" | sed -n 's/.* N=\([^ ]*\).*/\1/p')"
    nnzA="$(echo "$line" | sed -n 's/.* nnz(A)=\([^ ]*\).*/\1/p')"
    nnzR="$(echo "$line" | sed -n 's/.* nnz(R)=\([^ ]*\).*/\1/p')"
    csum="$(echo "$line" | sed -n 's/.* checksum=\([^ ]*\).*/\1/p')"
    hval="$(echo "$line" | sed -n 's/.* hash=\([^ ]*\).*/\1/p')"
    mean="$(echo "$line" | sed -n 's/.* mean_ms=\([^ ]*\).*/\1/p')"
    minv="$(echo "$line" | sed -n 's/.* min_ms=\([^ ]*\).*/\1/p')"
    echo "$gname,$sr,$N,$nnzA,$nnzR,$csum,$hval,$mean,$minv" >> "$out_csv"
    return 0
}

record_iters() {
    local gname="$1"
    local sr="$2"
    local log_file="$3"
    local out_csv="$4"
    grep '^iter_check ' "$log_file" | while IFS= read -r line; do
        local it wup tms nnzR csum hval
        it="$(echo "$line" | sed -n 's/.* iter=\([^ ]*\).*/\1/p')"
        wup="$(echo "$line" | sed -n 's/.* warmup=\([^ ]*\).*/\1/p')"
        tms="$(echo "$line" | sed -n 's/.* time_ms=\([^ ]*\).*/\1/p')"
        nnzR="$(echo "$line" | sed -n 's/.* nnz=\([^ ]*\).*/\1/p')"
        csum="$(echo "$line" | sed -n 's/.* checksum=\([^ ]*\).*/\1/p')"
        hval="$(echo "$line" | sed -n 's/.* hash=\([^ ]*\).*/\1/p')"
        echo "$gname,$sr,$it,$wup,$tms,$nnzR,$csum,$hval" >> "$out_csv"
    done || true
}

VERIFY_FLAG=""
if [ "$VERIFY_EACH_ITER" = "1" ]; then
    VERIFY_FLAG="--verify-each-iter"
fi

TMP_LOG="$(mktemp)"
trap 'rm -f "$TMP_LOG"' EXIT

declare -a FAILED_ITEMS=()

run_one_impl() {
    local impl="$1"
    local prefix="$2"
    local gname="$3"
    local sr="$4"
    local out_csv="$5"
    local out_iters_csv="$6"
    shift 6

    if is_completed "$out_csv" "$gname" "$sr"; then
        echo "[SKIP] $gname [$sr] ($impl) — already completed"
        return 0
    fi

    purge_pair_rows "$out_csv" "$gname" "$sr"
    purge_pair_rows "$out_iters_csv" "$gname" "$sr"

    echo ">>> $gname [$sr] ($impl)..."
    local rc=0
    "$@" 2>&1 | tee "$TMP_LOG" || rc=$?
    local summary_line
    summary_line="$(grep "^${prefix} " "$TMP_LOG" | tail -n1 || true)"
    if [ "$rc" -eq 3 ] || grep -qiE '\[OOM\]|out of memory|cudaErrorMemoryAllocation|CL_MEM_OBJECT_ALLOCATION_FAILURE|CL_OUT_OF_RESOURCES|CL_OUT_OF_HOST_MEMORY' "$TMP_LOG"; then
        {
            echo "[OOM] $gname [$sr] ($impl) ran out of memory (exit=$rc) — recorded as OOM and skipping."
            tail -n 10 "$TMP_LOG" 2>/dev/null | sed 's/^/    /' || true
        } | tee -a "$ERR_LOG" >&2
        echo "$gname,$sr,OOM,,,,,," >> "$out_csv"
        return 0
    fi

    if [ "$rc" -ne 0 ] || [ -z "$summary_line" ]; then
        {
            echo "[FAIL] $gname [$sr] ($impl) exit=$rc"
            echo "  cmd: $*"
            echo "  tail:"
            tail -n 10 "$TMP_LOG" 2>/dev/null | sed 's/^/    /' || true
        } | tee -a "$ERR_LOG" >&2
        record_row "$prefix" "$gname" "$sr" "" "$out_csv" || true
        FAILED_ITEMS+=("$impl:$gname:$sr")
        if [ "$STOP_ON_ERROR" = "1" ]; then
            echo "Stopping on error. Full log: $ERR_LOG" >&2
            echo "Resume later with: ./run_bench.sh --from-graph $gname --from-semiring $sr" >&2
            exit 1
        fi
        return 0
    fi

    record_row "$prefix" "$gname" "$sr" "$summary_line" "$out_csv"
    record_iters "$gname" "$sr" "$TMP_LOG" "$out_iters_csv"
}

echo "=== [3/3] Running benchmarks (verify_each_iter=$VERIFY_EACH_ITER, resume=$RESUME) ==="
started_graph=1
[ -n "$FROM_GRAPH" ] && started_graph=0
started_sr=1
[ -n "$FROM_SEMIRING" ] && started_sr=0

for mtx in "${GRAPH_FILES[@]}"; do
    gname="$(basename "$mtx" .mtx)"
    if [ "$started_graph" = "0" ]; then
        if [ "$gname" = "$FROM_GRAPH" ]; then
            started_graph=1
        else
            continue
        fi
    fi

    for sr in "${SEMIRING_LIST[@]}"; do
        if [ "$started_sr" = "0" ]; then
            if [ "$sr" = "$FROM_SEMIRING" ]; then
                started_sr=1
            else
                continue
            fi
        fi

        if [ "$ENABLE_GALATIC" = "1" ]; then
            run_one_impl "GALATIC CUDA" "galatic" "$gname" "$sr" "$OUT_GAL_CSV" "$OUT_GAL_ITERS_CSV" \
                ./mxm_galatic "$mtx" "$sr" "$WARMUP" "$NITERS" $VERIFY_FLAG
        fi

        if [ "$ENABLE_SPLA" = "1" ]; then
            run_one_impl "spla OpenCL" "spla" "$gname" "$sr" "$OUT_SPLA_CSV" "$OUT_SPLA_ITERS_CSV" \
                env \
                    SPLA_MXM_THREADS="$THREADS" \
                    SPLA_MXM_BLOCKS_PER_MP="$BLOCKS_PER_MP" \
                    SPLA_MXM_NNZ_PER_THREAD="$NNZ_PER_THREAD" \
                    SPLA_MXM_INPUT_ELEMENTS_PER_THREAD="$INPUT_PER_THREAD" \
                    SPLA_MXM_RETAIN_ELEMENTS_PER_THREAD="$RETAIN_PER_THREAD" \
                    SPLA_MXM_MAX_CHUNKS="$MAX_CHUNKS" \
                    SPLA_MXM_MAX_CHUNKS_GENERALIZED="$MAX_CHUNKS_GEN" \
                    SPLA_MXM_PATH_OPTIONS="$PATH_OPTIONS" \
                    ./mxm_spla "$mtx" "$sr" "$WARMUP" "$NITERS" $VERIFY_FLAG
        fi

        if [ "$ENABLE_GRAPHBLAS" = "1" ]; then
            run_one_impl "GraphBLAS CPU" "graphblas" "$gname" "$sr" "$OUT_GB_CSV" "$OUT_GB_ITERS_CSV" \
                ./mxm_graphblas "$mtx" "$sr" "$WARMUP" "$NITERS" $VERIFY_FLAG
        fi
    done
    started_sr=1
done

GB_ARG1=""
GB_ARG2=""
if [ "$ENABLE_GRAPHBLAS" = "1" ]; then
    GB_ARG1="$OUT_GB_CSV"
    GB_ARG2="$OUT_GB_ITERS_CSV"
fi

if [ "$ENABLE_GALATIC" = "1" ] && [ "$ENABLE_SPLA" = "1" ]; then
    THREADS="$THREADS" \
    BLOCKS_PER_MP="$BLOCKS_PER_MP" \
    NNZ_PER_THREAD="$NNZ_PER_THREAD" \
    INPUT_PER_THREAD="$INPUT_PER_THREAD" \
    RETAIN_PER_THREAD="$RETAIN_PER_THREAD" \
    MAX_CHUNKS="$MAX_CHUNKS" \
    MAX_CHUNKS_GEN="$MAX_CHUNKS_GEN" \
    PATH_OPTIONS="$PATH_OPTIONS" \
    python3 "$DIR/compare_results.py" \
        "$OUT_GAL_CSV" "$OUT_SPLA_CSV" \
        "$DIR/mxm_bench_results.md" \
        "$DIR/mxm_bench_results.csv" \
        "$OUT_GAL_ITERS_CSV" "$OUT_SPLA_ITERS_CSV" \
        "$GB_ARG1" "$GB_ARG2" \
        "$DIR/mismatch.md"
fi

echo ""
echo "=== Benchmark finished ==="
echo "Main results:"
if [ "$ENABLE_SPLA" = "1" ]; then
    echo "  $DIR/mxm_bench_results.md   — summary table (mean ± std, speedups, 3-way verification)"
    echo "  $DIR/mxm_bench_results.csv  — summary table in CSV"
    if [ -f "$DIR/mismatch.md" ]; then
        echo "  $DIR/mismatch.md            — per-iteration mismatch details (which fields differed)"
    fi
else
    echo "  $OUT_GAL_CSV  — GALATIC summary results"
fi

if [ "${#FAILED_ITEMS[@]}" -gt 0 ]; then
    echo "" >&2
    echo "WARNING: ${#FAILED_ITEMS[@]} benchmark run(s) failed (see $ERR_LOG):" >&2
    for item in "${FAILED_ITEMS[@]}"; do
        echo "  - $item" >&2
    done
    echo "Re-run './run_bench.sh' to automatically retry only failed/missing runs." >&2
    exit 1
fi
