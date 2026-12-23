#!/usr/bin/env python3
"""SuiteSparse Matrix Market (.mtx) discovery and download helpers."""

import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_GRAPHS = [
    # "road_usa",
    # "road_central",
    # "rgg_n_2_24_s0",
    # "nlpkkt160",
    # "nlpkkt200",
    # "Flan_1565",
    # "amazon-2008",
    # "amazon0302",
    "roadNet-CA",
    "coAuthorsCiteseer",
    "belgium_osm",
    "cit-Patents",
    "coPapersDBLP",
]

SUITESPARSE_GROUPS = {
    "amazon-2008": "LAW",
    "amazon0302": "SNAP",
    "roadNet-CA": "SNAP",
    "cit-Patents": "SNAP",
    "road_usa": "DIMACS10",
    "road_central": "DIMACS10",
    "rgg_n_2_24_s0": "DIMACS10",
    "coAuthorsCiteseer": "DIMACS10",
    "belgium_osm": "DIMACS10",
    "coPapersDBLP": "DIMACS10",
    "nlpkkt160": "Schenk",
    "nlpkkt200": "Schenk",
    "Flan_1565": "Janna",
}

MIRRORS = [
    "https://sparse.tamu.edu",
    "https://suitesparse-collection-website.herokuapp.com",
]


def find_existing_mtx(name: str, matrices_dir: Path, bench_data_dir: Path):
    """Search known local directories for `<name>.mtx`."""
    candidates = [
        matrices_dir / name / f"{name}.mtx",
        matrices_dir / f"{name}.mtx",
        bench_data_dir / f"{name}.mtx",
        bench_data_dir / name / f"{name}.mtx",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _download_with_progress(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0
            chunk_size = 1024 * 256
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes and sys.stderr.isatty():
                    pct = downloaded * 100 // total_bytes
                    print(f"\r    {downloaded // (1024 * 1024)} MB / {total_bytes // (1024 * 1024)} MB ({pct}%)", end="", file=sys.stderr)
            if total_bytes and sys.stderr.isatty():
                print("", file=sys.stderr)
        return dest.is_file() and dest.stat().st_size > 0
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        print(f"    warning: {url} failed ({exc})", file=sys.stderr)
        dest.unlink(missing_ok=True)
        return False


def resolve_or_download_mtx(
    spec: str,
    matrices_dir: Path,
    bench_data_dir: Path,
    skip_download: bool = False,
) -> Path:
    """Resolve a graph name, Group/Name, or .mtx path, downloading if needed."""
    spec_path = Path(spec)
    if spec_path.is_file():
        return spec_path

    name = spec[:-4] if spec.endswith(".mtx") else spec
    if "/" in name:
        group, name = name.split("/", 1)
    else:
        group = SUITESPARSE_GROUPS.get(name)

    existing = find_existing_mtx(name, matrices_dir, bench_data_dir)
    if existing is not None:
        print(f">>> Using existing matrix: {existing}", file=sys.stderr)
        return existing

    if skip_download:
        raise FileNotFoundError(f"Matrix '{spec}' not found and skip_download=1")

    if not group:
        raise ValueError(
            f"Unknown SuiteSparse group for '{spec}' (pass Group/Name or .mtx path)"
        )

    matrices_dir.mkdir(parents=True, exist_ok=True)
    tmp_tgz = matrices_dir / f"{name}.tar.gz"
    downloaded = False
    for host in MIRRORS:
        url = f"{host}/MM/{group}/{name}.tar.gz"
        print(f">>> Downloading {group}/{name} from {host}...", file=sys.stderr)
        if _download_with_progress(url, tmp_tgz):
            downloaded = True
            break

    if not downloaded:
        raise RuntimeError(f"Failed to download {group}/{name} from all SuiteSparse mirrors")

    try:
        with tarfile.open(tmp_tgz, "r:gz") as tar:
            tar.extractall(matrices_dir)
    finally:
        tmp_tgz.unlink(missing_ok=True)

    extracted = matrices_dir / name / f"{name}.mtx"
    if extracted.is_file():
        return extracted
    raise FileNotFoundError(f"Extracted archive did not contain {extracted}")
