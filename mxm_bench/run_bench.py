#!/usr/bin/env python3
"""Build and run GALATIC (CUDA), spla (OpenCL), and SuiteSparse:GraphBLAS (CPU) SpGEMM benchmarks."""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from hw_info import find_nvidia_opencl_target, get_hardware_info
from matrices import DEFAULT_GRAPHS, resolve_or_download_mtx

DIR = Path(__file__).resolve().parent

SUMMARY_HEADER = ["graph", "semiring", "N", "nnz_A", "nnz_R", "checksum", "hash", "mean_ms", "min_ms"]
ITERS_HEADER = ["graph", "semiring", "iter", "warmup", "time_ms", "nnz_R", "checksum", "hash"]
OOM_RE = re.compile(
    r"\[OOM\]|out of memory|cudaErrorMemoryAllocation|CL_MEM_OBJECT_ALLOCATION_FAILURE|CL_OUT_OF_RESOURCES|CL_OUT_OF_HOST_MEMORY",
    re.IGNORECASE,
)


def env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val else default


def env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val == "1"


def parse_args():
    parser = argparse.ArgumentParser(
        prog="run_bench.py",
        description="Run GALATIC (CUDA), spla (OpenCL), and SuiteSparse:GraphBLAS (CPU) SpGEMM benchmarks.",
    )
    parser.add_argument("cli_graphs", nargs="*", metavar="GRAPH", help="Graph names or .mtx paths")
    parser.add_argument("--graphs", default=os.environ.get("GRAPHS", ""), help="Space-separated graph names or .mtx paths")
    parser.add_argument(
        "--semirings",
        default=os.environ.get("SEMIRINGS", "plus_times min_plus lor_land pair_min pair_plus"),
        help="Space-separated semirings",
    )
    parser.add_argument("--warmup", type=int, default=env_int("WARMUP", 5), help="Warmup iterations (default: 5)")
    parser.add_argument("--niters", type=int, default=env_int("NITERS", 30), help="Timed iterations (default: 30)")
    parser.add_argument(
        "--verify-each-iter",
        type=int,
        choices=[0, 1],
        default=env_int("VERIFY_EACH_ITER", 1),
        help="Verify nnz/checksum/hash on every iteration (default: 1)",
    )
    parser.add_argument("--skip-download", action="store_true", default=env_bool("SKIP_DOWNLOAD", False), help="Do not download missing matrices")
    parser.add_argument("--fresh", action="store_true", default=not env_bool("RESUME", True), help="Ignore previous CSVs and run from scratch")
    parser.add_argument("--clean", action="store_true", help="Remove downloaded repos, matrices, binaries, and temp files (keeps CSVs and results), then exit")
    parser.add_argument("--from-graph", default=os.environ.get("FROM_GRAPH", ""), help="Skip graphs before NAME")
    parser.add_argument("--from-semiring", default=os.environ.get("FROM_SEMIRING", ""), help="Skip semirings before SR (on the starting graph)")
    parser.add_argument("--stop-on-error", action="store_true", default=env_bool("STOP_ON_ERROR", False), help="Stop immediately if any benchmark run fails")

    tile = parser.add_argument_group("GPU tile parameters")
    tile.add_argument("--threads", type=int, default=env_int("THREADS", 256))
    tile.add_argument("--blocks-per-mp", type=int, default=env_int("BLOCKS_PER_MP", 1))
    tile.add_argument("--nnz-per-thread", type=int, default=env_int("NNZ_PER_THREAD", 2))
    tile.add_argument("--input-per-thread", type=int, default=env_int("INPUT_PER_THREAD", 4))
    tile.add_argument("--retain-per-thread", type=int, default=env_int("RETAIN_PER_THREAD", 2))
    tile.add_argument("--max-chunks", type=int, default=env_int("MAX_CHUNKS", 16))
    tile.add_argument("--max-chunks-gen", type=int, default=env_int("MAX_CHUNKS_GEN", 256))
    tile.add_argument("--path-options", type=int, default=env_int("PATH_OPTIONS", 8))

    parser.add_argument("--graphblas-dir", default=os.environ.get("GRAPHBLAS_DIR", ""), help="Root prefix of custom SuiteSparse:GraphBLAS")
    return parser.parse_args()


def clean_bench():
    print(f"Cleaning build artifacts, downloaded repos, and matrices in {DIR} (keeping CSVs and results)...")
    build_dir = DIR / "build"
    if build_dir.exists() and shutil.which("cmake"):
        subprocess.run(["cmake", "--build", str(build_dir), "--target", "clean_bench"], check=False)
    for target in ["GALATIC", "GraphBLAS", "build", "matrices", "__pycache__", "mxm_galatic", "mxm_spla", "mxm_graphblas", "bench_errors.log"]:
        path = DIR / target
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
    for tgz in DIR.glob("*.tar.gz"):
        tgz.unlink(missing_ok=True)
    print("Clean complete.")


def build_benchmarks(args, enable_galatic: bool, enable_spla: bool, enable_graphblas: bool):
    if not shutil.which("cmake"):
        print("ERROR: missing required tool in PATH: cmake", file=sys.stderr)
        sys.exit(1)

    galatic_repo = os.environ.get("GALATIC_REPO", "https://github.com/richardlett/GALATIC.git")
    galatic_dir = os.environ.get("GALATIC_DIR", str(DIR / "GALATIC"))
    graphblas_repo = os.environ.get("GRAPHBLAS_REPO", "https://github.com/DrTimothyAldenDavis/GraphBLAS.git")
    graphblas_src_dir = os.environ.get("GRAPHBLAS_SRC_DIR", str(DIR / "GraphBLAS"))
    build_dir = DIR / "build"

    cmake_args = [
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DENABLE_GALATIC={'ON' if enable_galatic else 'OFF'}",
        f"-DENABLE_SPLA={'ON' if enable_spla else 'OFF'}",
        f"-DENABLE_GRAPHBLAS={'ON' if enable_graphblas else 'OFF'}",
        f"-DGALATIC_REPO={galatic_repo}",
        f"-DGALATIC_DIR={galatic_dir}",
        f"-DGRAPHBLAS_REPO={graphblas_repo}",
        f"-DGRAPHBLAS_SRC_DIR={graphblas_src_dir}",
        f"-DGALATIC_THREADS={args.threads}",
        f"-DGALATIC_BLOCKS_PER_MP={args.blocks_per_mp}",
        f"-DGALATIC_NNZ_PER_THREAD={args.nnz_per_thread}",
        f"-DGALATIC_INPUT_PER_THREAD={args.input_per_thread}",
        f"-DGALATIC_RETAIN_PER_THREAD={args.retain_per_thread}",
        f"-DGALATIC_MAX_CHUNKS={args.max_chunks}",
        f"-DGALATIC_MAX_CHUNKS_GEN={args.max_chunks_gen}",
        f"-DGALATIC_PATH_OPTIONS={args.path_options}",
    ]
    if args.graphblas_dir:
        cmake_args.append(f"-DGRAPHBLAS_DIR={args.graphblas_dir}")

    print("=== [1/2] Building benchmarks ===")
    subprocess.run(["cmake", "-S", str(DIR), "-B", str(build_dir), *cmake_args], check=True)
    jobs = str(os.cpu_count() or 4)
    subprocess.run(["cmake", "--build", str(build_dir), "--parallel", jobs], check=True)


def init_csv_files(paths, header, force: bool):
    for p in paths:
        if force or not p.exists() or p.stat().st_size == 0:
            with p.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(header)


def is_completed(csv_path: Path, gname: str, sr: str) -> bool:
    if not csv_path.is_file():
        return False
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("graph") == gname and row.get("semiring") == sr:
                n_val = row.get("N", "")
                if n_val == "OOM" or (n_val != "FAILED" and row.get("mean_ms", "") != ""):
                    return True
    return False


def purge_pair_rows(csv_path: Path, gname: str, sr: str):
    if not csv_path.is_file():
        return
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    filtered = [rows[0]] + [r for r in rows[1:] if not (len(r) >= 2 and r[0] == gname and r[1] == sr)]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(filtered)


def parse_kv_tokens(line: str) -> dict:
    kv = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    return kv


def append_csv_row(csv_path: Path, row):
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(row)


def run_one_impl(
    impl: str,
    prefix: str,
    gname: str,
    sr: str,
    out_csv: Path,
    out_iters_csv: Path,
    err_log: Path,
    cmd: list,
    env: dict,
    resume: bool,
    stop_on_error: bool,
    failed_items: list,
    observed_envs: dict,
):
    if resume and is_completed(out_csv, gname, sr):
        print(f"[SKIP] {gname} [{sr}] ({impl}) — already completed")
        return

    purge_pair_rows(out_csv, gname, sr)
    purge_pair_rows(out_iters_csv, gname, sr)

    print(f">>> {gname} [{sr}] ({impl})...")
    proc = subprocess.Popen(
        cmd,
        cwd=str(DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        stripped = line.rstrip("\n")
        lines.append(stripped)
        if impl not in observed_envs and stripped.startswith("env: "):
            observed_envs[impl] = stripped[5:]
    rc = proc.wait()

    full_output = "\n".join(lines)
    summary_line = next((ln for ln in reversed(lines) if ln.startswith(f"{prefix} ")), "")

    if rc == 3 or OOM_RE.search(full_output):
        tail = "\n".join(f"    {ln}" for ln in lines[-10:])
        msg = f"[OOM] {gname} [{sr}] ({impl}) ran out of memory (exit={rc}) — recorded as OOM and skipping.\n{tail}\n"
        sys.stderr.write(msg)
        with err_log.open("a", encoding="utf-8") as ef:
            ef.write(msg)
        append_csv_row(out_csv, [gname, sr, "OOM", "", "", "", "", "", ""])
        return

    if rc != 0 or not summary_line:
        tail = "\n".join(f"    {ln}" for ln in lines[-10:])
        msg = f"[FAIL] {gname} [{sr}] ({impl}) exit={rc}\n  cmd: {' '.join(cmd)}\n  tail:\n{tail}\n"
        sys.stderr.write(msg)
        with err_log.open("a", encoding="utf-8") as ef:
            ef.write(msg)
        sys.stderr.write(f"FAILED ({prefix}): {gname} [{sr}]\n")
        append_csv_row(out_csv, [gname, sr, "FAILED", "", "", "", "", "", ""])
        failed_items.append(f"{impl}:{gname}:{sr}")
        if stop_on_error:
            print(f"Stopping on error. Full log: {err_log}", file=sys.stderr)
            print(f"Resume later with: ./run_bench.py --from-graph {gname} --from-semiring {sr}", file=sys.stderr)
            sys.exit(1)
        return

    sv = parse_kv_tokens(summary_line)
    append_csv_row(
        out_csv,
        [gname, sr, sv.get("N", ""), sv.get("nnz(A)", ""), sv.get("nnz(R)", ""), sv.get("checksum", ""), sv.get("hash", ""), sv.get("mean_ms", ""), sv.get("min_ms", "")],
    )
    iter_rows = []
    for ln in lines:
        if ln.startswith("iter_check "):
            iv = parse_kv_tokens(ln)
            iter_rows.append([gname, sr, iv.get("iter", ""), iv.get("warmup", ""), iv.get("time_ms", ""), iv.get("nnz", ""), iv.get("checksum", ""), iv.get("hash", "")])
    if iter_rows:
        with out_iters_csv.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(iter_rows)


def main():
    args = parse_args()
    if args.clean:
        clean_bench()
        return

    enable_galatic = env_bool("ENABLE_GALATIC", True)
    enable_spla = env_bool("ENABLE_SPLA", True)
    enable_graphblas = env_bool("ENABLE_GRAPHBLAS", True)
    resume = not args.fresh

    print(
        f"=== Tile config: Threads={args.threads} BlocksPerMP={args.blocks_per_mp} "
        f"NNZPerThread={args.nnz_per_thread} InputPerThread={args.input_per_thread} "
        f"RetainPerThread={args.retain_per_thread} MaxChunks={args.max_chunks} "
        f"MaxChunksGen={args.max_chunks_gen} PathOpts={args.path_options} ==="
    )

    build_benchmarks(args, enable_galatic, enable_spla, enable_graphblas)

    graph_specs = args.cli_graphs or (args.graphs.split() if args.graphs else DEFAULT_GRAPHS)
    matrices_dir = Path(os.environ.get("MATRICES_DIR", str(DIR / "matrices")))
    bench_data_dir = Path(os.environ.get("SPLA_BENCH_DATA", str(Path.home() / "spla-bench-data")))
    graph_files = [
        resolve_or_download_mtx(spec, matrices_dir, bench_data_dir, args.skip_download)
        for spec in graph_specs
    ]
    semirings = args.semirings.split()

    results_dir = Path(os.environ.get("RESULTS_DIR", str(DIR / "results")))
    results_dir.mkdir(parents=True, exist_ok=True)
    build_dir = DIR / "build"

    out_gal_csv = results_dir / "results_galatic.csv"
    out_spla_csv = results_dir / "results_spla.csv"
    out_gb_csv = results_dir / "results_graphblas.csv"
    out_gal_iters = results_dir / "iter_checks_galatic.csv"
    out_spla_iters = results_dir / "iter_checks_spla.csv"
    out_gb_iters = results_dir / "iter_checks_graphblas.csv"
    err_log = results_dir / "bench_errors.log"
    out_md = results_dir / "mxm_bench_results.md"
    out_csv = results_dir / "mxm_bench_results.csv"
    mismatch_md = results_dir / "mismatch.md"

    init_csv_files([out_gal_csv, out_spla_csv, out_gb_csv], SUMMARY_HEADER, force=args.fresh)
    init_csv_files([out_gal_iters, out_spla_iters, out_gb_iters], ITERS_HEADER, force=args.fresh)
    if args.fresh:
        err_log.write_text("", encoding="utf-8")

    verify_args = ["--verify-each-iter"] if args.verify_each_iter == 1 else []
    failed_items = []
    observed_envs = {}

    print(f"=== [2/2] Running benchmarks (verify_each_iter={args.verify_each_iter}, resume={int(resume)}) ===")
    started_graph = not bool(args.from_graph)
    started_sr = not bool(args.from_semiring)

    spla_env = os.environ.copy()
    spla_env.update({
        "SPLA_MXM_THREADS": str(args.threads),
        "SPLA_MXM_BLOCKS_PER_MP": str(args.blocks_per_mp),
        "SPLA_MXM_NNZ_PER_THREAD": str(args.nnz_per_thread),
        "SPLA_MXM_INPUT_ELEMENTS_PER_THREAD": str(args.input_per_thread),
        "SPLA_MXM_RETAIN_ELEMENTS_PER_THREAD": str(args.retain_per_thread),
        "SPLA_MXM_MAX_CHUNKS": str(args.max_chunks),
        "SPLA_MXM_MAX_CHUNKS_GENERALIZED": str(args.max_chunks_gen),
        "SPLA_MXM_PATH_OPTIONS": str(args.path_options),
    })
    if enable_spla and "SPLA_OPENCL_PLATFORM" not in spla_env:
        nv_target = find_nvidia_opencl_target()
        if nv_target is not None:
            plat_idx, dev_idx, dev_name = nv_target
            spla_env["SPLA_OPENCL_PLATFORM"] = str(plat_idx)
            spla_env.setdefault("SPLA_OPENCL_DEVICE", str(dev_idx))
            print(
                f"=== OpenCL target for spla: platform={plat_idx} "
                f"device={spla_env['SPLA_OPENCL_DEVICE']} ({dev_name}) ==="
            )

    for mtx in graph_files:
        gname = mtx.stem
        if not started_graph:
            if gname == args.from_graph:
                started_graph = True
            else:
                continue

        for sr in semirings:
            if not started_sr:
                if sr == args.from_semiring:
                    started_sr = True
                else:
                    continue

            common_args = [str(mtx), sr, str(args.warmup), str(args.niters), *verify_args]
            if enable_galatic:
                run_one_impl(
                    "GALATIC CUDA", "galatic", gname, sr, out_gal_csv, out_gal_iters, err_log,
                    [str(build_dir / "mxm_galatic"), *common_args], os.environ.copy(),
                    resume, args.stop_on_error, failed_items, observed_envs,
                )
            if enable_spla:
                run_one_impl(
                    "spla OpenCL", "spla", gname, sr, out_spla_csv, out_spla_iters, err_log,
                    [str(build_dir / "mxm_spla"), *common_args], spla_env,
                    resume, args.stop_on_error, failed_items, observed_envs,
                )
            if enable_graphblas:
                run_one_impl(
                    "GraphBLAS CPU", "graphblas", gname, sr, out_gb_csv, out_gb_iters, err_log,
                    [str(build_dir / "mxm_graphblas"), *common_args], os.environ.copy(),
                    resume, args.stop_on_error, failed_items, observed_envs,
                )
        started_sr = True

    cpu_info, gpu_info = get_hardware_info()

    if enable_galatic and enable_spla:
        comp_env = os.environ.copy()
        comp_env.update({
            "THREADS": str(args.threads),
            "BLOCKS_PER_MP": str(args.blocks_per_mp),
            "NNZ_PER_THREAD": str(args.nnz_per_thread),
            "INPUT_PER_THREAD": str(args.input_per_thread),
            "RETAIN_PER_THREAD": str(args.retain_per_thread),
            "MAX_CHUNKS": str(args.max_chunks),
            "MAX_CHUNKS_GEN": str(args.max_chunks_gen),
            "PATH_OPTIONS": str(args.path_options),
            "CPU_INFO": cpu_info,
            "GPU_INFO": gpu_info,
            "GALATIC_GPU": observed_envs.get("GALATIC CUDA", ""),
            "SPLA_GPU": observed_envs.get("spla OpenCL", ""),
        })
        subprocess.run(
            [
                sys.executable,
                str(DIR / "compare_results.py"),
                str(out_gal_csv),
                str(out_spla_csv),
                str(out_md),
                str(out_csv),
                str(out_gal_iters),
                str(out_spla_iters),
                str(out_gb_csv) if enable_graphblas else "",
                str(out_gb_iters) if enable_graphblas else "",
                str(mismatch_md),
            ],
            env=comp_env,
            check=True,
        )

    print("")
    print("=== Benchmark finished ===")
    print("Hardware:")
    print(f"  CPU: {cpu_info}")
    print(f"  GPU: {gpu_info}")
    if "GALATIC CUDA" in observed_envs:
        print(f"  GALATIC device: {observed_envs['GALATIC CUDA']}")
    if "spla OpenCL" in observed_envs:
        print(f"  spla device:    {observed_envs['spla OpenCL']}")
    print("Main results:")
    if enable_spla and enable_galatic:
        print(f"  {out_md}   — summary table (mean ± std, speedups, verification)")
        print(f"  {out_csv}  — summary table in CSV")
        if mismatch_md.exists():
            print(f"  {mismatch_md}            — per-iteration mismatch details (which fields differed)")
    else:
        if enable_galatic:
            print(f"  {out_gal_csv}  — GALATIC summary results")
        if enable_spla:
            print(f"  {out_spla_csv}  — spla summary results")
        if enable_graphblas:
            print(f"  {out_gb_csv}  — GraphBLAS summary results")

    if failed_items:
        print(f"\nWARNING: {len(failed_items)} benchmark run(s) failed (see {err_log}):", file=sys.stderr)
        for item in failed_items:
            print(f"  - {item}", file=sys.stderr)
        print("Re-run './run_bench.py' to automatically retry only failed/missing runs.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
