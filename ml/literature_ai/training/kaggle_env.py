"""Inspect a Kaggle runtime and locate attached inputs.

python -m literature_ai.training.kaggle_env check
python -m literature_ai.training.kaggle_env find-dataset
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError

REQUIRED_PYTHON = (3, 12)
REQUIRED_TORCH = (2, 5)


def load_secrets(names: list[str]) -> dict[str, bool]:
    """Copy Kaggle Secrets into the environment. Only whether each was found is reported."""
    found: dict[str, bool] = {}
    client = None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        client = UserSecretsClient()
    except Exception:  # noqa: BLE001 - outside Kaggle the module is absent
        client = None
    for name in names:
        if not os.environ.get(name) and client is not None:
            try:
                value = client.get_secret(name)
            except Exception:  # noqa: BLE001 - a missing secret is optional
                value = None
            if value:
                os.environ[name] = value
        found[name] = bool(os.environ.get(name))
    return found


def _torch_version() -> tuple[int, int]:
    major, minor = torch.__version__.split("+")[0].split(".")[:2]
    return int(major), int(minor)


def repository_commit() -> str | None:
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def check_environment(require_cuda: bool = True, commit: str | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cudaAvailable": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "cpuCount": os.cpu_count(),
        "commit": repository_commit(),
    }
    problems = []
    if sys.version_info[:2] < REQUIRED_PYTHON:
        problems.append(f"Python {'.'.join(map(str, REQUIRED_PYTHON))} or newer is required")
    if _torch_version() < REQUIRED_TORCH:
        problems.append(f"PyTorch {'.'.join(map(str, REQUIRED_TORCH))} or newer is required")
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        report["gpu"] = properties.name
        report["vramGb"] = round(properties.total_memory / 2**30, 1)
        report["gpuCount"] = torch.cuda.device_count()
        from literature_ai.training.precision import resolve_precision

        report["precision"] = resolve_precision("auto", torch.device("cuda"))
    elif require_cuda:
        problems.append("CUDA is not available; enable a GPU accelerator")
    if commit and not (report["commit"] or "").startswith(commit):
        problems.append(f"repository is at {report['commit']}, expected {commit}")
    report["problems"] = problems
    return report


def find_dataset(root: str | Path = "/kaggle/input", depth: int = 4) -> Path:
    """The outermost training-view bundle under `root`."""
    base = Path(root)
    found: list[Path] = []
    for current, directories, files in os.walk(base):
        here = Path(current)
        if "manifest.json" in files:
            try:
                manifest = json.loads((here / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
            if isinstance(manifest, dict) and manifest.get("schemaVersion") == (
                "literature-training-view/3"
            ):
                found.append(here)
                directories.clear()
                continue
        if len(here.relative_to(base).parts) >= depth:
            directories.clear()
    if len(found) != 1:
        listed = ", ".join(str(path) for path in found) or "none"
        raise ContractError(f"expected one training-view bundle under {base}, found {listed}")
    return found[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaggle environment checks")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--allow-cpu", action="store_true")
    check.add_argument("--commit")
    find = commands.add_parser("find-dataset")
    find.add_argument("--root", default="/kaggle/input")
    args = parser.parse_args(argv)
    if args.command == "check":
        report = check_environment(not args.allow_cpu, args.commit)
        print(json.dumps(report, indent=2))
        return 1 if report["problems"] else 0
    print(find_dataset(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
