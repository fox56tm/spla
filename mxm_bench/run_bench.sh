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
#   GRAPHBLAS_DIR=...          Root containing include/GraphBLAS.h and lib/libgraphblas.so
#   GRAPHBLAS_INC=...          Include dir containing GraphBLAS.h
#   GRAPHBLAS_LIB=...          Library dir containing libgraphblas.so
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
for tool in git cmake g++ nvcc wget tar python3; do
    command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
done
if [ "${#missing_tools[@]}" -gt 0 ]; then
    echo "ERROR: missing required tool(s) in PATH: ${missing_tools[*]}" >&2
    exit 1
fi

echo "=== [1/5] Preparing GALATIC (using spla at $SPLA_DIR) ==="
if [ ! -d "$GALATIC_DIR/.git" ] && [ ! -d "$GALATIC_DIR/include" ]; then
    git clone --depth 1 "$GALATIC_REPO" "$GALATIC_DIR"
fi
# Silence upstream GALATIC unconditional debug printf when (colBits + rowBits > 32)
if [ -f "$GALATIC_DIR/include/device/acSpGEMM_SpGEMM.cuh" ]; then
    sed -i 's|^\([[:space:]]*\)printf("colRange: %u rowRange: %u|\1// printf("colRange: %u rowRange: %u|' \
        "$GALATIC_DIR/include/device/acSpGEMM_SpGEMM.cuh"
fi

if [ -z "${CUDA_ARCH:-}" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        SM="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.\r ')"
        CUDA_ARCH="sm_${SM:-75}"
    else
        CUDA_ARCH="sm_75"
    fi
fi

CCCL_INC=""
if command -v nvcc >/dev/null 2>&1; then
    NVCC_ROOT="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
    for d in \
        "$NVCC_ROOT/include/cccl" \
        "$NVCC_ROOT/targets/x86_64-linux/include/cccl" \
        "/usr/local/cuda/include/cccl" \
        "/usr/local/cuda/targets/x86_64-linux/include/cccl"; do
        if [ -f "$d/cub/cub.cuh" ]; then
            CCCL_INC="-I$d"
            break
        fi
    done
    if [ -z "$CCCL_INC" ]; then
        found_hdr="$(find -L /usr/local/cuda* /usr/include -name cub.cuh 2>/dev/null | head -n1 || true)"
        if [ -n "$found_hdr" ]; then
            CCCL_INC="-I$(cd "$(dirname "$found_hdr")/.." && pwd)"
        fi
    fi
    # CUDA 13.0 (CCCL 3.0) removed unused <cub/iterator/transform_input_iterator.cuh>
    if ! find -L /usr/local/cuda* /usr/include -name transform_input_iterator.cuh 2>/dev/null | grep -q .; then
        mkdir -p "$DIR/compat_inc/cub/iterator"
        printf '#pragma once\n' > "$DIR/compat_inc/cub/iterator/transform_input_iterator.cuh"
        CCCL_INC="$CCCL_INC -I$DIR/compat_inc"
    fi
else
    echo "ERROR: nvcc not found in PATH" >&2
    exit 1
fi

echo "=== [2/5] Building mxm_galatic (CUDA, $CUDA_ARCH ${CCCL_INC}) ==="
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch="$CUDA_ARCH" \
    -DGALATIC_THREADS="$THREADS" \
    -DGALATIC_BLOCKS_PER_MP="$BLOCKS_PER_MP" \
    -DGALATIC_NNZ_PER_THREAD="$NNZ_PER_THREAD" \
    -DGALATIC_INPUT_PER_THREAD="$INPUT_PER_THREAD" \
    -DGALATIC_RETAIN_PER_THREAD="$RETAIN_PER_THREAD" \
    -DGALATIC_MAX_CHUNKS="$MAX_CHUNKS" \
    -DGALATIC_MAX_CHUNKS_GEN="$MAX_CHUNKS_GEN" \
    -DGALATIC_PATH_OPTIONS="$PATH_OPTIONS" \
    $CCCL_INC -I"$GALATIC_DIR/include" -I"$GALATIC_DIR/source" \
    "$DIR/mxm_galatic.cu" -o "$DIR/mxm_galatic"

if [ "$ENABLE_SPLA" = "1" ]; then
    echo "=== [3/5] Building spla (OpenCL) + mxm_spla ==="
    cmake -S "$SPLA_DIR" -B "$SPLA_DIR/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DSPLA_BUILD_TESTS=OFF \
        -DSPLA_BUILD_EXAMPLES=OFF \
        -DSPLA_BUILD_OPENCL=ON \
        -DSPLA_FORCE_SIMD16=OFF
    cmake --build "$SPLA_DIR/build" --target spla -j"$(nproc)"
    g++ -O2 -std=c++17 "$DIR/mxm_spla.cpp" \
        -I"$SPLA_DIR/include" -L"$SPLA_DIR/build" -lspla_x64 \
        -Wl,-rpath,"$SPLA_DIR/build" -o "$DIR/mxm_spla"
else
    echo "=== [3/5] Skipping spla (OpenCL) (ENABLE_SPLA=0) ==="
fi

if [ "$ENABLE_GRAPHBLAS" = "1" ]; then
    echo "=== [4/5] Locating SuiteSparse:GraphBLAS (prefer v10) + building mxm_graphblas ==="
else
    echo "=== [4/5] Skipping SuiteSparse:GraphBLAS (ENABLE_GRAPHBLAS=0) ==="
fi
find_graphblas() {
    local gb_inc="" gb_lib="" gb_ver=""
    if [ -n "${GRAPHBLAS_DIR:-}" ]; then
        [ -f "$GRAPHBLAS_DIR/include/GraphBLAS.h" ] && gb_inc="$GRAPHBLAS_DIR/include"
        for ld in "$GRAPHBLAS_DIR/lib" "$GRAPHBLAS_DIR/lib64"; do
            if ls "$ld"/libgraphblas.so* >/dev/null 2>&1; then
                gb_lib="$ld"
                break
            fi
        done
    fi
    [ -n "${GRAPHBLAS_INC:-}" ] && gb_inc="$GRAPHBLAS_INC"
    [ -n "${GRAPHBLAS_LIB:-}" ] && gb_lib="$GRAPHBLAS_LIB"

    if [ -z "$gb_inc" ] || [ -z "$gb_lib" ]; then
        local search_roots=("$HOME/.local" "/usr/local" "/opt" "/usr")

        local best_inc="" best_lib="" best_major=0
        for root in "${search_roots[@]}"; do
            [ -d "$root" ] || continue
            while IFS= read -r hdr; do
                local inc_dir maj
                inc_dir="$(dirname "$hdr")"
                maj="$(grep -E '^#define[[:space:]]+GxB_IMPLEMENTATION_MAJOR[[:space:]]+' "$hdr" 2>/dev/null | awk '{print $3}' | head -n1 || echo 0)"
                maj="${maj:-0}"
                local lib_cand=""
                local parent_dir
                parent_dir="$(dirname "$inc_dir")"
                for ld in "$root/lib" "$root/lib64" "$root/lib/x86_64-linux-gnu" "$parent_dir/lib" "$parent_dir/lib64" "$parent_dir/lib/x86_64-linux-gnu" "/usr/local/lib" "/usr/lib/x86_64-linux-gnu" "/usr/lib"; do
                    if ls "$ld"/libgraphblas.so.10* >/dev/null 2>&1 || ls "$ld"/libgraphblas.so* >/dev/null 2>&1; then
                        lib_cand="$ld"
                        break
                    fi
                done
                if [ -n "$lib_cand" ] && [ "$maj" -ge "$best_major" ]; then
                    best_major="$maj"
                    best_inc="$inc_dir"
                    best_lib="$lib_cand"
                    if [ "$maj" -ge 10 ] && ls "$lib_cand"/libgraphblas.so.10* >/dev/null 2>&1; then
                        break 2
                    fi
                fi
            done < <(find -L "$root" -maxdepth 4 -name "GraphBLAS.h" 2>/dev/null)
        done
        [ -z "$gb_inc" ] && gb_inc="$best_inc"
        [ -z "$gb_lib" ] && gb_lib="$best_lib"
    fi

    if [ -n "$gb_inc" ] && [ -f "$gb_inc/GraphBLAS.h" ]; then
        local maj min sub
        maj="$(grep -E '^#define[[:space:]]+GxB_IMPLEMENTATION_MAJOR[[:space:]]+' "$gb_inc/GraphBLAS.h" 2>/dev/null | awk '{print $3}' | head -n1 || echo "?")"
        min="$(grep -E '^#define[[:space:]]+GxB_IMPLEMENTATION_MINOR[[:space:]]+' "$gb_inc/GraphBLAS.h" 2>/dev/null | awk '{print $3}' | head -n1 || echo "?")"
        sub="$(grep -E '^#define[[:space:]]+GxB_IMPLEMENTATION_SUB[[:space:]]+' "$gb_inc/GraphBLAS.h" 2>/dev/null | awk '{print $3}' | head -n1 || echo "?")"
        gb_ver="${maj}.${min}.${sub}"
        echo "Found SuiteSparse:GraphBLAS v${gb_ver} (inc=$gb_inc, lib=$gb_lib)" >&2
        if [ "$maj" != "?" ] && [ "$maj" -lt 10 ]; then
            echo "WARNING: GraphBLAS major version is $maj (< 10); continuing anyway." >&2
        fi
        echo "${gb_inc}|${gb_lib}"
        return 0
    fi

    if pkg-config --exists GraphBLAS 2>/dev/null; then
        echo "Found SuiteSparse:GraphBLAS via pkg-config ($(pkg-config --modversion GraphBLAS 2>/dev/null || echo unknown))" >&2
        echo "PKGCONFIG|"
        return 0
    fi

    echo "ERROR: SuiteSparse:GraphBLAS (GraphBLAS.h / libgraphblas.so) not found on this machine." >&2
    echo "       Install SuiteSparse:GraphBLAS (v10+ preferred) or set GRAPHBLAS_DIR=/path/to/prefix (or GRAPHBLAS_INC=... GRAPHBLAS_LIB=...)." >&2
    return 1
}

if [ "$ENABLE_GRAPHBLAS" = "1" ]; then
    GB_LOC="$(find_graphblas)"
    GB_INC="${GB_LOC%%|*}"
    GB_LIB="${GB_LOC##*|}"

    if [ "$GB_INC" = "PKGCONFIG" ]; then
        g++ -O2 -std=c++17 "$DIR/mxm_graphblas.cpp" \
            -I"$SPLA_DIR/include" -L"$SPLA_DIR/build" -lspla_x64 -Wl,-rpath,"$SPLA_DIR/build" \
            $(pkg-config --cflags --libs GraphBLAS) \
            -o "$DIR/mxm_graphblas"
    else
        g++ -O2 -std=c++17 "$DIR/mxm_graphblas.cpp" \
            -I"$SPLA_DIR/include" -L"$SPLA_DIR/build" -lspla_x64 -Wl,-rpath,"$SPLA_DIR/build" \
            -I"$GB_INC" -L"$GB_LIB" -lgraphblas -Wl,-rpath,"$GB_LIB" \
            -o "$DIR/mxm_graphblas"
    fi
fi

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

echo "=== [5/5] Running benchmarks (verify_each_iter=$VERIFY_EACH_ITER, resume=$RESUME) ==="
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

        run_one_impl "GALATIC CUDA" "galatic" "$gname" "$sr" "$OUT_GAL_CSV" "$OUT_GAL_ITERS_CSV" \
            ./mxm_galatic "$mtx" "$sr" "$WARMUP" "$NITERS" $VERIFY_FLAG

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

if [ "$ENABLE_SPLA" = "1" ]; then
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
