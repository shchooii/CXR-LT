#!/usr/bin/env python3
"""Resolve and verify the immutable pretrained backbone artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "artifacts" / "backbone.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version", "model_name", "repository", "revision",
        "filename", "sha256",
    }
    if payload.get("schema_version") != 1 or set(payload) != required:
        raise ValueError(f"invalid backbone manifest: {path}")
    if len(payload["sha256"]) != 64:
        raise ValueError("backbone sha256 must contain 64 hexadecimal characters")
    int(payload["sha256"], 16)
    return payload


def resolve_backbone(manifest: dict, *, download: bool = False) -> Path:
    override = os.environ.get("CXR_BACKBONE_CHECKPOINT")
    if override:
        path = Path(override).expanduser().absolute()
    else:
        try:
            path = Path(
                hf_hub_download(
                    repo_id=manifest["repository"],
                    filename=manifest["filename"],
                    revision=manifest["revision"],
                    local_files_only=not download,
                )
            ).absolute()
        except Exception as exc:
            mode = "download" if download else "local cache lookup"
            raise RuntimeError(
                f"backbone {mode} failed; run this script once with --download "
                "or set CXR_BACKBONE_CHECKPOINT to the pinned file"
            ) from exc
    if not path.is_file():
        raise FileNotFoundError(f"backbone checkpoint does not exist: {path}")
    if path.suffix != Path(manifest["filename"]).suffix:
        raise ValueError(
            f"backbone path must preserve its {Path(manifest['filename']).suffix} "
            "suffix so timm selects the safe loader; point to the snapshot symlink, "
            "not its extensionless cache blob"
        )
    actual = sha256(path)
    expected = manifest["sha256"].lower()
    if actual != expected:
        raise ValueError(
            f"backbone checksum mismatch: expected={expected}, actual={actual}, "
            f"path={path}"
        )
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--download",
        action="store_true",
        help="allow a pinned-revision download when the local cache is empty",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        manifest = load_manifest(args.manifest.resolve())
        path = resolve_backbone(manifest, download=args.download)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
