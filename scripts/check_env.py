"""Print a quick report of the GPU / Python / PyTorch environment.

Meant for Colab/Kaggle T4 sessions; also runs locally (where "no GPU" is expected).
Never fails: every check reports its problem and the script exits 0.

Usage:  python scripts/check_env.py
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_nvidia_smi() -> None:
    section("nvidia-smi")
    exe = shutil.which("nvidia-smi")
    if exe is None:
        print("nvidia-smi not found on PATH (no NVIDIA driver, or not a GPU machine).")
        return
    try:
        result = subprocess.run([exe], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"nvidia-smi failed to run: {exc}")
        return
    print(result.stdout.rstrip() or result.stderr.rstrip())


def check_python() -> None:
    section("Python")
    print(f"Version:    {sys.version.split()[0]} ({platform.python_implementation()})")
    print(f"Executable: {sys.executable}")
    print(f"Platform:   {platform.platform()}")


def check_torch() -> None:
    section("PyTorch")
    try:
        import torch  # type: ignore[import-not-found, unused-ignore]
    except ImportError:
        print("PyTorch is not installed. For CUDA 12.6:")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu126")
        return

    print(f"torch:            {torch.__version__}")
    print(f"Built for CUDA:   {torch.version.cuda or 'none (CPU-only wheel)'}")
    available = torch.cuda.is_available()
    print(f"CUDA available:   {available}")
    if available:
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            major, minor = torch.cuda.get_device_capability(i)
            print(f"  GPU {i}: {name} (compute capability {major}.{minor})")


def main() -> int:
    check_nvidia_smi()
    check_python()
    check_torch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
