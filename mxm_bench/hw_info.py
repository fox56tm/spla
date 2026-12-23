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
