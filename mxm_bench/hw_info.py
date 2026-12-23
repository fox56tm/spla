#!/usr/bin/env python3
"""Portable CPU and GPU hardware detection for benchmark reports."""

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path


def _run_cmd(cmd, timeout=5):
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def detect_cpu():
    """Return a human-readable CPU description."""
    threads = os.cpu_count()
    model = ""

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith(("model name", "Hardware", "Processor")):
                    _, _, val = line.partition(":")
                    if val.strip():
                        model = val.strip()
                        break
        except OSError:
            pass

    if not model and shutil.which("lscpu"):
        out = _run_cmd(["lscpu"])
        for line in out.splitlines():
            if line.lower().startswith("model name:"):
                model = line.split(":", 1)[1].strip()
                break

    if not model and platform.system() == "Darwin" and shutil.which("sysctl"):
        model = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])

    if not model:
        model = platform.processor() or platform.machine() or "Unknown CPU"

    if threads:
        return f"{model} ({threads} threads)"
    return model


def detect_gpu():
    """Return a human-readable GPU description (CUDA / OpenCL / PCI)."""
    gpus = []

    if shutil.which("nvidia-smi"):
        out = _run_cmd(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
        )
        for line in out.splitlines():
            line = line.strip()
            if line:
                gpus.append(line)

    if shutil.which("clinfo"):
        out = _run_cmd(["clinfo", "-l"])
        for line in out.splitlines():
            m = re.search(r"Device #\d+:\s*(.+)$", line)
            if m:
                dev = m.group(1).strip()
                if dev and not any(dev in g for g in gpus):
                    gpus.append(f"{dev} (OpenCL)")

    if not gpus and shutil.which("lspci"):
        out = _run_cmd(["lspci"])
        for line in out.splitlines():
            if re.search(r"(VGA compatible controller|3D controller|Display controller)", line, re.I):
                desc = line.split(": ", 1)[1].strip() if ": " in line else line.strip()
                if desc:
                    gpus.append(desc)

    if not gpus:
        return "Unknown GPU"
    return "; ".join(gpus)


def get_hardware_info():
    """Return (cpu_str, gpu_str)."""
    return detect_cpu(), detect_gpu()


def _active_cuda_gpu_name():
    """Return the name of CUDA device 0 (respecting CUDA_VISIBLE_DEVICES)."""
    if not shutil.which("nvidia-smi"):
        return ""
    out = _run_cmd(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    names = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not names:
        return ""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        first = vis.split(",")[0].strip()
        if first.isdigit() and int(first) < len(names):
            return names[int(first)]
    return names[0]


def _parse_clinfo_platforms():
    if not shutil.which("clinfo"):
        return []
    out = _run_cmd(["clinfo", "-l"])
    if not out:
        return []
    platforms = []
    cur = None
    for line in out.splitlines():
        pm = re.match(r"^\s*Platform #(\d+):\s*(.+?)\s*$", line)
        if pm:
            cur = {"idx": int(pm.group(1)), "name": pm.group(2), "devices": []}
            platforms.append(cur)
            continue
        dm = re.search(r"Device #(\d+):\s*(.+?)\s*$", line)
        if dm and cur is not None:
            cur["devices"].append((int(dm.group(1)), dm.group(2)))
    return platforms


def find_nvidia_opencl_target():
    """Return (platform_idx, device_idx, device_name) for the NVIDIA OpenCL device matching CUDA device 0, or None."""
    platforms = _parse_clinfo_platforms()
    nv_plat = next((p for p in platforms if "nvidia" in p["name"].lower() and p["devices"]), None)
    if nv_plat is None:
        return None

    cuda_name = _active_cuda_gpu_name().lower()
    if cuda_name:
        for dev_idx, dev_name in nv_plat["devices"]:
            if cuda_name in dev_name.lower() or dev_name.lower() in cuda_name:
                return nv_plat["idx"], dev_idx, dev_name

    dev_idx, dev_name = nv_plat["devices"][0]
    return nv_plat["idx"], dev_idx, dev_name
