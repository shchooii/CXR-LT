#!/usr/bin/env python3
"""Validate the training environment before starting an experiment."""

from __future__ import annotations

import argparse
import importlib
from importlib import metadata
import sys
from types import ModuleType
from typing import Callable, Mapping, Sequence


EXPECTED_PYTHON = (3, 10)
EXPECTED_CUDA = "12.8"

# Distribution name: (import name, distribution version, imported version).
EXPECTED_PACKAGES: Mapping[str, tuple[str, str, str]] = {
    "torch": ("torch", "2.10.0", "2.10.0+cu128"),
    "torchvision": ("torchvision", "0.25.0", "0.25.0+cu128"),
    "lightning": ("lightning", "2.0.9", "2.0.9"),
    "pytorch-lightning": ("pytorch_lightning", "2.6.1", "2.6.1"),
    "jsonargparse": ("jsonargparse", "4.47.0", "4.47.0"),
}


def check_python(version_info: Sequence[int] = sys.version_info) -> tuple[list[str], list[str]]:
    """Return errors and informational lines for the Python runtime."""
    actual = tuple(version_info[:2])
    version = ".".join(str(part) for part in version_info[:3])
    errors: list[str] = []
    if actual != EXPECTED_PYTHON:
        errors.append(
            f"Python {version} is installed; expected {EXPECTED_PYTHON[0]}."
            f"{EXPECTED_PYTHON[1]}.x"
        )
    return errors, [f"Python: {version}"]


def check_core_packages(
    *,
    version_getter: Callable[[str], str] = metadata.version,
    importer: Callable[[str], ModuleType] = importlib.import_module,
) -> tuple[list[str], list[str], dict[str, ModuleType]]:
    """Check exact distribution versions and that their public imports work."""
    errors: list[str] = []
    details: list[str] = []
    modules: dict[str, ModuleType] = {}

    for distribution, (module_name, expected_dist, expected_import) in EXPECTED_PACKAGES.items():
        try:
            installed = version_getter(distribution)
        except Exception as exc:  # PackageNotFoundError and broken metadata.
            errors.append(f"{distribution}: package metadata unavailable ({exc})")
            continue

        if installed != expected_dist:
            errors.append(
                f"{distribution}: installed {installed}, expected {expected_dist}"
            )

        try:
            module = importer(module_name)
        except Exception as exc:
            errors.append(f"{distribution}: cannot import {module_name} ({exc})")
            continue

        modules[module_name] = module
        imported = getattr(module, "__version__", None)
        if imported != expected_import:
            errors.append(
                f"{distribution}: imported version {imported!r}, "
                f"expected {expected_import!r}"
            )
        details.append(
            f"{distribution}: distribution={installed}, import={imported}"
        )

    return errors, details, modules


def check_accelerator(
    torch_module: ModuleType,
    *,
    require_cuda: bool,
) -> tuple[list[str], list[str]]:
    """Inspect CUDA, and enforce CUDA 12.8 plus BF16 when requested."""
    errors: list[str] = []
    cuda_build = getattr(getattr(torch_module, "version", None), "cuda", None)

    try:
        cuda_available = bool(torch_module.cuda.is_available())
    except Exception as exc:
        cuda_available = False
        if require_cuda:
            errors.append(f"CUDA availability check failed ({exc})")

    if not require_cuda:
        state = "available" if cuda_available else "unavailable"
        return errors, [f"CUDA: optional ({state}); PyTorch build={cuda_build}"]

    if cuda_build != EXPECTED_CUDA:
        errors.append(
            f"PyTorch CUDA build is {cuda_build!r}; expected {EXPECTED_CUDA!r}"
        )
    if not cuda_available:
        errors.append("CUDA was required, but torch.cuda.is_available() is false")
        return errors, [f"CUDA: unavailable; PyTorch build={cuda_build}"]

    try:
        bf16_supported = bool(torch_module.cuda.is_bf16_supported())
    except Exception as exc:
        bf16_supported = False
        errors.append(f"BF16 capability check failed ({exc})")

    if not bf16_supported:
        errors.append("CUDA device does not support BF16")

    try:
        device_name = torch_module.cuda.get_device_name(0)
    except Exception:
        device_name = "unknown device"
    return errors, [
        f"CUDA: available; PyTorch build={cuda_build}; "
        f"device={device_name}; BF16={bf16_supported}"
    ]


def validate_environment(*, require_cuda: bool = False) -> tuple[list[str], list[str]]:
    """Run every environment check and return errors plus details."""
    errors, details = check_python()
    package_errors, package_details, modules = check_core_packages()
    errors.extend(package_errors)
    details.extend(package_details)

    torch_module = modules.get("torch")
    if torch_module is None:
        if require_cuda:
            errors.append("CUDA cannot be checked because torch did not import")
    else:
        accelerator_errors, accelerator_details = check_accelerator(
            torch_module,
            require_cuda=require_cuda,
        )
        errors.extend(accelerator_errors)
        details.extend(accelerator_details)

    return errors, details


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="fail unless a CUDA 12.8 device with native BF16 support is usable",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    errors, details = validate_environment(require_cuda=args.require_cuda)
    for line in details:
        print(f"[INFO] {line}")
    if errors:
        for line in errors:
            print(f"[FAIL] {line}", file=sys.stderr)
        return 1
    print("[OK] Environment check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
