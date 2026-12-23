#!/usr/bin/env python3
"""Compare GALATIC (CUDA), spla (OpenCL), and SuiteSparse:GraphBLAS (CPU) SpGEMM results."""

import csv
import math
import os
import sys
from pathlib import Path

from hw_info import get_hardware_info


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def load_summary(path):
    rows = []
    by_key = {}
    if path is None or not path.exists():
        return rows, by_key
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["graph"], row["semiring"])
            rows.append(row)
            by_key[key] = row
    return rows, by_key


def load_iters(path):
    iters = {}
    timed_laps = {}
    if path is None or not path.exists():
        return iters, timed_laps
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["graph"], row["semiring"])
            it = to_int(row.get("iter"))
            nnz = to_int(row.get("nnz_R"))
            wup = to_int(row.get("warmup"))
            tms = to_float(row.get("time_ms"))
            if wup == 0 and tms is not None:
                timed_laps.setdefault(key, []).append(tms)
            if it is not None and nnz is not None:
                iters.setdefault(key, {})[it] = {
                    "nnz": nnz,
                    "checksum": to_int(row.get("checksum")),
                    "hash": (row.get("hash") or "").strip().lower(),
                }
    return iters, timed_laps


def calc_stats(laps, fallback_row):
    """Return (mean_ms, std_ms, min_ms) from timed (warmup=0) laps, or fallback summary."""
    if laps:
        n = len(laps)
        m = sum(laps) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in laps) / (n - 1)) if n > 1 else 0.0
        return m, sd, min(laps)
    if fallback_row:
        return to_float(fallback_row.get("mean_ms")), None, to_float(fallback_row.get("min_ms"))
    return None, None, None


def metrics_equal(items):
    """Return True if all metric dicts in `items` are valid and identical."""
    if not items or any(x is None for x in items):
        return False
    ref = items[0]
    if ref["nnz"] is None or ref["checksum"] is None or not ref["hash"]:
        return False
    return all(
        x["nnz"] == ref["nnz"]
        and x["checksum"] == ref["checksum"]
        and x["hash"] == ref["hash"]
        for x in items[1:]
    )


def diff_fields(items):
    """Return list of field names ('nnz', 'checksum', 'hash', or 'missing') that differ across items."""
    if not items or any(x is None or x.get("nnz") is None for x in items):
        return ["missing"]
    diffs = []
    if len({x["nnz"] for x in items}) > 1:
        diffs.append("nnz")
    if len({x["checksum"] for x in items}) > 1:
        diffs.append("checksum")
    hashes = {x["hash"] for x in items}
    if any(not h for h in hashes) or len(hashes) > 1:
        diffs.append("hash")
    return diffs


def fmt_metric(item):
    if item is None or item.get("nnz") is None:
        return "MISSING / FAILED"
    h = item.get("hash") or "-"
    return f"`nnz={item['nnz']}` / `cs={item['checksum']}` / `hash={h}`"


def fmt_metric_plain(item):
    if item is None or item.get("nnz") is None:
        return "MISSING"
    h = item.get("hash") or "-"
    return f"nnz={item['nnz']}, cs={item['checksum']}, hash={h}"


def main():
    gal_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results_galatic.csv")
    spla_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results_spla.csv")
    out_md = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("mxm_bench_results.md")
    out_csv = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("mxm_bench_results.csv")
    gal_iters_path = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    spla_iters_path = Path(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] else None
    gb_path = Path(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] else None
    gb_iters_path = Path(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8] else None
    mismatch_md = Path(sys.argv[9]) if len(sys.argv) > 9 and sys.argv[9] else out_md.parent / "mismatch.md"

    if not gal_path.exists():
        print(f"ERROR: {gal_path} not found", file=sys.stderr)
        sys.exit(1)
    if not spla_path.exists():
        print(f"ERROR: {spla_path} not found", file=sys.stderr)
        sys.exit(1)

    gal_rows, gal_map = load_summary(gal_path)
    spla_rows, spla_map = load_summary(spla_path)
    gb_rows, gb_map = load_summary(gb_path)
    has_gb = gb_path is not None and gb_path.exists()

    # Preserve order across all observed (graph, semiring) pairs
    ordered_keys = []
    seen = set()
    for row in gal_rows + spla_rows + gb_rows:
        key = (row["graph"], row["semiring"])
        if key not in seen:
            seen.add(key)
            ordered_keys.append(key)

    gal_iters_map, gal_laps_map = load_iters(gal_iters_path)
    spla_iters_map, spla_laps_map = load_iters(spla_iters_path)
    gb_iters_map, gb_laps_map = load_iters(gb_iters_path)
    has_iter_checks = bool(gal_iters_map) and bool(spla_iters_map) and (not has_gb or bool(gb_iters_map))

    csv_fields = [
        "graph",
        "semiring",
        "N",
        "nnz_A",
        "galatic_mean_ms",
        "galatic_std_ms",
        "galatic_min_ms",
        "spla_mean_ms",
        "spla_std_ms",
        "spla_min_ms",
        "gb_mean_ms",
        "gb_std_ms",
        "gb_min_ms",
        "spla_vs_galatic_mean_x",
        "spla_vs_galatic_min_x",
        "spla_vs_gb_mean_x",
        "spla_vs_gb_min_x",
        "galatic_nnz_R",
        "spla_nnz_R",
        "gb_nnz_R",
        "galatic_checksum",
        "spla_checksum",
        "gb_checksum",
        "galatic_hash",
        "spla_hash",
        "gb_hash",
        "iters_matched",
        "iters_total",
        "failed_iters",
        "match",
    ]

    tile_desc = (
        f"Threads={os.environ.get('THREADS', '256')}, "
        f"BlocksPerMP={os.environ.get('BLOCKS_PER_MP', '1')}, "
        f"NNZPerThread={os.environ.get('NNZ_PER_THREAD', '2')}, "
        f"InputPerThread={os.environ.get('INPUT_PER_THREAD', '4')}, "
        f"RetainPerThread={os.environ.get('RETAIN_PER_THREAD', '2')}, "
        f"MaxChunks={os.environ.get('MAX_CHUNKS', '16')}, "
        f"MaxChunksGen={os.environ.get('MAX_CHUNKS_GEN', '256')}, "
        f"PathOpts={os.environ.get('PATH_OPTIONS', '8')}"
    )

    hw_cpu, hw_gpu = get_hardware_info()
    cpu_info = os.environ.get("CPU_INFO") or hw_cpu
    gpu_info = os.environ.get("GPU_INFO") or hw_gpu
    gal_gpu = os.environ.get("GALATIC_GPU", "")
    spla_gpu = os.environ.get("SPLA_GPU", "")

    hw_lines = [
        f"- Процессор (CPU): `{cpu_info}`",
        f"- Видеокарта (GPU): `{gpu_info}`",
    ]
    if gal_gpu:
        hw_lines.append(f"- GALATIC: `{gal_gpu}`")
    if spla_gpu:
        hw_lines.append(f"- spla: `{spla_gpu}`")

    if has_gb:
        md_lines = [
            "# Сравнение GALATIC (CUDA) vs spla (OpenCL) vs SuiteSparse:GraphBLAS (CPU)",
            "",
            *hw_lines,
            f"- Общий тайл GPU: `{tile_desc}`",
            "",
            "| Граф | Полукольцо | GALATIC (`mean ± std`) | spla OpenCL (`mean ± std`) | GraphBLAS CPU (`mean ± std`) | spla / GALATIC (`mean` / `min`) | spla / GB (`mean` / `min`) | Совпадение 3-way (`nnz` / `checksum` / `hash`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    else:
        md_lines = [
            "# Сравнение GALATIC (CUDA) vs spla (OpenCL) на одной GPU",
            "",
            *hw_lines,
            f"- Общий тайл: `{tile_desc}`",
            "",
            "| Граф | Полукольцо | GALATIC (`mean ± std`) | spla OpenCL (`mean ± std`) | spla / GALATIC (`mean`) | spla / GALATIC (`min`) | Совпадение (`nnz` / `checksum` / `hash`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]

    last_graph = None
    matches = 0
    total = 0
    mismatch_records = []

    with out_csv.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=csv_fields)
        writer.writeheader()

        for graph, sr in ordered_keys:
            g = gal_map.get((graph, sr), {})
            s = spla_map.get((graph, sr), {})
            b = gb_map.get((graph, sr), {})

            g_oom = (g.get("N") == "OOM")
            s_oom = (s.get("N") == "OOM")
            b_oom = (b.get("N") == "OOM")

            g_mean, g_std, g_min = calc_stats(gal_laps_map.get((graph, sr), []), None if g_oom else g)
            s_mean, s_std, s_min = calc_stats(spla_laps_map.get((graph, sr), []), None if s_oom else s)
            b_mean, b_std, b_min = calc_stats(gb_laps_map.get((graph, sr), []), None if b_oom else b)

            g_final = {
                "nnz": to_int(g.get("nnz_R")),
                "checksum": to_int(g.get("checksum")),
                "hash": (g.get("hash") or "").strip().lower(),
            } if g_mean is not None else None
            s_final = {
                "nnz": to_int(s.get("nnz_R")),
                "checksum": to_int(s.get("checksum")),
                "hash": (s.get("hash") or "").strip().lower(),
            } if s_mean is not None else None
            b_final = {
                "nnz": to_int(b.get("nnz_R")),
                "checksum": to_int(b.get("checksum")),
                "hash": (b.get("hash") or "").strip().lower(),
            } if b_mean is not None else None

            finals_to_check = [g_final, s_final] + ([b_final] if has_gb else [])
            final_match = metrics_equal(finals_to_check)

            g_it = gal_iters_map.get((graph, sr), {})
            s_it = spla_iters_map.get((graph, sr), {})
            b_it = gb_iters_map.get((graph, sr), {})
            iters_matched = None
            iters_total = None
            failed_iters = []

            if has_iter_checks and (g_it or s_it or b_it):
                all_iters = sorted(set(g_it.keys()) | set(s_it.keys()) | (set(b_it.keys()) if has_gb else set()))
                iters_total = len(all_iters)
                iters_matched = 0
                for it in all_iters:
                    items = [g_it.get(it), s_it.get(it)] + ([b_it.get(it)] if has_gb else [])
                    if metrics_equal(items):
                        iters_matched += 1
                    else:
                        failed_iters.append(it)
                        mismatch_records.append((graph, sr, str(it), diff_fields(items), g_it.get(it), s_it.get(it), b_it.get(it)))
                is_match = (iters_total > 0 and iters_matched == iters_total and final_match)
                if not final_match and not failed_iters:
                    mismatch_records.append((graph, sr, "final", diff_fields(finals_to_check), g_final, s_final, b_final))
            else:
                is_match = final_match
                if not final_match:
                    mismatch_records.append((graph, sr, "final", diff_fields(finals_to_check), g_final, s_final, b_final))

            all_present = (g_mean is not None) and (s_mean is not None) and (not has_gb or b_mean is not None)
            if all_present:
                total += 1
                if is_match:
                    matches += 1

            mean_x = (s_mean / g_mean) if (s_mean and g_mean) else None
            min_x = (s_min / g_min) if (s_min and g_min) else None
            gb_mean_x = (s_mean / b_mean) if (s_mean and b_mean) else None
            gb_min_x = (s_min / b_min) if (s_min and b_min) else None

            writer.writerow(
                {
                    "graph": graph,
                    "semiring": sr,
                    "N": g.get("N") or s.get("N") or b.get("N") or "",
                    "nnz_A": g.get("nnz_A") or s.get("nnz_A") or b.get("nnz_A") or "",
                    "galatic_mean_ms": "OOM" if g_oom else (f"{g_mean:.6f}" if g_mean is not None else "FAILED"),
                    "galatic_std_ms": f"{g_std:.6f}" if g_std is not None else "",
                    "galatic_min_ms": "OOM" if g_oom else (f"{g_min:.6f}" if g_min is not None else "FAILED"),
                    "spla_mean_ms": "OOM" if s_oom else (f"{s_mean:.6f}" if s_mean is not None else "FAILED"),
                    "spla_std_ms": f"{s_std:.6f}" if s_std is not None else "",
                    "spla_min_ms": "OOM" if s_oom else (f"{s_min:.6f}" if s_min is not None else "FAILED"),
                    "gb_mean_ms": "OOM" if b_oom else (f"{b_mean:.6f}" if b_mean is not None else ("FAILED" if has_gb else "")),
                    "gb_std_ms": f"{b_std:.6f}" if b_std is not None else "",
                    "gb_min_ms": "OOM" if b_oom else (f"{b_min:.6f}" if b_min is not None else ("FAILED" if has_gb else "")),
                    "spla_vs_galatic_mean_x": f"{mean_x:.3f}" if mean_x is not None else "",
                    "spla_vs_galatic_min_x": f"{min_x:.3f}" if min_x is not None else "",
                    "spla_vs_gb_mean_x": f"{gb_mean_x:.3f}" if gb_mean_x is not None else "",
                    "spla_vs_gb_min_x": f"{gb_min_x:.3f}" if gb_min_x is not None else "",
                    "galatic_nnz_R": g_final["nnz"] if g_final and g_final["nnz"] is not None else "",
                    "spla_nnz_R": s_final["nnz"] if s_final and s_final["nnz"] is not None else "",
                    "gb_nnz_R": b_final["nnz"] if b_final and b_final["nnz"] is not None else "",
                    "galatic_checksum": g_final["checksum"] if g_final and g_final["checksum"] is not None else "",
                    "spla_checksum": s_final["checksum"] if s_final and s_final["checksum"] is not None else "",
                    "gb_checksum": b_final["checksum"] if b_final and b_final["checksum"] is not None else "",
                    "galatic_hash": g_final["hash"] if g_final else "",
                    "spla_hash": s_final["hash"] if s_final else "",
                    "gb_hash": b_final["hash"] if b_final else "",
                    "iters_matched": iters_matched if iters_matched is not None else "",
                    "iters_total": iters_total if iters_total is not None else "",
                    "failed_iters": " ".join(str(x) for x in failed_iters),
                    "match": str(is_match) if all_present else "incomplete",
                }
            )

            g_col = f"**{graph}**" if graph != last_graph else ""
            last_graph = graph
            def fmt_ms_std(m_val, sd_val, is_oom=False):
                if is_oom:
                    return "**OOM**"
                if m_val is None:
                    return "FAILED"
                if sd_val is not None:
                    return f"{m_val:.2f} ± {sd_val:.2f} мс"
                return f"{m_val:.2f} мс"

            gal_str = fmt_ms_std(g_mean, g_std, g_oom)
            sp_str = fmt_ms_std(s_mean, s_std, s_oom)
            gb_str = fmt_ms_std(b_mean, b_std, b_oom)
            mx_str = f"{mean_x:.2f}×" if mean_x is not None else "n/a"
            mn_str = f"{min_x:.2f}×" if min_x is not None else "n/a"
            gmx_str = f"{gb_mean_x:.2f}×" if gb_mean_x is not None else "n/a"
            gmn_str = f"{gb_min_x:.2f}×" if gb_min_x is not None else "n/a"

            ref_nnz = g_final["nnz"] if g_final else None
            ref_cs = g_final["checksum"] if g_final else None
            if not all_present:
                missing = []
                if g_mean is None:
                    missing.append("GALATIC (OOM)" if g_oom else "GALATIC")
                if s_mean is None:
                    missing.append("spla (OOM)" if s_oom else "spla")
                if has_gb and b_mean is None:
                    missing.append("GraphBLAS (OOM)" if b_oom else "GraphBLAS")
                match_str = f"нет данных ({', '.join(missing)})"
            elif iters_total is not None:
                if is_match:
                    match_str = f"**Да ({iters_matched}/{iters_total})** (`{ref_nnz:,}` / `{ref_cs:,}`)".replace(",", " ")
                else:
                    fail_preview = ",".join(str(x) for x in failed_iters[:5])
                    if len(failed_iters) > 5:
                        fail_preview += ",..."
                    match_str = f"**Нет ({iters_matched}/{iters_total}, fail: [{fail_preview}])**"
            elif is_match:
                match_str = f"**Да (100%)** (`{ref_nnz:,}` / `{ref_cs:,}`)".replace(",", " ")
            else:
                match_str = "**Нет** (расхождение итогов)"

            if has_gb:
                md_lines.append(
                    f"| {g_col} | `{sr}` | {gal_str} | {sp_str} | {gb_str} | {mx_str} / {mn_str} | {gmx_str} / {gmn_str} | {match_str} |"
                )
            else:
                md_lines.append(
                    f"| {g_col} | `{sr}` | {gal_str} | {sp_str} | {mx_str} | {mn_str} | {match_str} |"
                )

    label = "3-way (GALATIC vs spla vs GraphBLAS)" if has_gb else "GALATIC vs spla"
    md_lines.extend(["", f"- **Совпадение `nnz(R)`, `checksum` и `hash` ({label}):** {matches}/{total}"])
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if mismatch_records:
        print(f"\n=== MISMATCHES DETECTED ({len(mismatch_records)}) ===", file=sys.stderr)
        mm_lines = [
            "# Несовпадения результатов (GALATIC vs spla vs GraphBLAS)" if has_gb else "# Несовпадения результатов (GALATIC vs spla)",
            "",
        ]
        if has_gb:
            mm_lines.extend([
                "| Граф | Полукольцо | Итерация | Что не совпало | GALATIC (`nnz` / `checksum` / `hash`) | spla (`nnz` / `checksum` / `hash`) | GraphBLAS (`nnz` / `checksum` / `hash`) |",
                "| :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
            ])
        else:
            mm_lines.extend([
                "| Граф | Полукольцо | Итерация | Что не совпало | GALATIC (`nnz` / `checksum` / `hash`) | spla (`nnz` / `checksum` / `hash`) |",
                "| :--- | :--- | :---: | :--- | :--- | :--- |",
            ])

        for graph, sr, it_lbl, diffs, gi, si, bi in mismatch_records:
            diff_str = ", ".join(diffs)
            if has_gb:
                print(
                    f"[MISMATCH] {graph} [{sr}] iter={it_lbl} diff=[{diff_str}] | "
                    f"GALATIC=({fmt_metric_plain(gi)}) | "
                    f"spla=({fmt_metric_plain(si)}) | "
                    f"GraphBLAS=({fmt_metric_plain(bi)})",
                    file=sys.stderr,
                )
                mm_lines.append(
                    f"| **{graph}** | `{sr}` | `{it_lbl}` | `{diff_str}` | {fmt_metric(gi)} | {fmt_metric(si)} | {fmt_metric(bi)} |"
                )
            else:
                print(
                    f"[MISMATCH] {graph} [{sr}] iter={it_lbl} diff=[{diff_str}] | "
                    f"GALATIC=({fmt_metric_plain(gi)}) | "
                    f"spla=({fmt_metric_plain(si)})",
                    file=sys.stderr,
                )
                mm_lines.append(
                    f"| **{graph}** | `{sr}` | `{it_lbl}` | `{diff_str}` | {fmt_metric(gi)} | {fmt_metric(si)} |"
                )
        mismatch_md.write_text("\n".join(mm_lines) + "\n", encoding="utf-8")
        print(f"Mismatch details written to {mismatch_md}", file=sys.stderr)
    else:
        mismatch_md.unlink(missing_ok=True)
        print("All iterations and final results matched! (mismatch.md not created)")

    print(f"Comparison written to {out_md} and {out_csv} ({matches}/{total} matched)")


if __name__ == "__main__":
    main()
