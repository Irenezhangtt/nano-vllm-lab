"""Read-only hardware report. Never downloads models or installs packages."""

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def inspect():
    report = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "python_supported_by_upstream": (3, 10) <= sys.version_info[:2] < (3, 13),
        "system": platform.system(),
        "architecture": platform.machine(),
        "packages": {},
    }
    for name in ("torch", "transformers", "triton", "flash-attn", "numpy", "xxhash", "pytest"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    report["cuda_available"] = False
    report["mps_available"] = False
    if importlib.util.find_spec("torch"):
        try:
            import torch
            report["cuda_available"] = torch.cuda.is_available()
            report["torch_cuda_runtime"] = torch.version.cuda
            report["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
            if report["cuda_available"]:
                props = torch.cuda.get_device_properties(0)
                report["gpu"] = {"name": props.name, "vram_gib": props.total_memory / 1024**3,
                                 "compute_capability": list(torch.cuda.get_device_capability(0))}
        except Exception as exc:
            report["torch_error"] = f"{type(exc).__name__}: {exc}"
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            result = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=10, check=False)
            report["nvidia_smi"] = {"returncode": result.returncode, "output": result.stdout.strip(),
                                    "error": result.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["nvidia_smi_error"] = str(exc)
    report["cpu_lessons_ready"] = report["python_supported_by_upstream"] and all(
        report["packages"][p] for p in ("numpy", "xxhash", "pytest", "transformers"))
    report["gpu_dependencies_ready"] = bool(report["cuda_available"]) and all(
        report["packages"][p] for p in ("triton", "flash-attn"))
    report["note"] = "MPS is an Apple backend, not CUDA. GPU readiness still requires a real kernel smoke test."
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect()
    content = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    print(content, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
