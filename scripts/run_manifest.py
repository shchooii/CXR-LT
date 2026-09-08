#!/usr/bin/env python3
"""Create a stable trial identity and an auditable local run manifest."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
IDENTITY_IGNORED_ARGS = {"--ckpt_path"}
SOURCE_ROOTS = (
    ROOT / "main.py",
    ROOT / "run_experiment.sh",
    ROOT / "artifacts",
    ROOT / "model",
    ROOT / "dataset",
    ROOT / "callbacks",
)
SOURCE_SUFFIXES = {".json", ".py", ".sh", ".yaml", ".yml"}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_extra(arguments):
    arguments = list(arguments)
    if arguments[:1] == ["--"]:
        arguments.pop(0)
    output = []
    skip_value = False
    for argument in arguments:
        if skip_value:
            skip_value = False
            continue
        if argument in IDENTITY_IGNORED_ARGS:
            skip_value = True
            continue
        if any(argument.startswith(name + "=") for name in IDENTITY_IGNORED_ARGS):
            continue
        output.append(argument)
    if skip_value:
        raise ValueError("--ckpt_path is missing its value")
    return output


def _source_sha256():
    """Hash the executable training sources, including untracked files.

    A git diff alone cannot identify an untracked model/callback.  Hashing the
    bytes that training imports keeps dirty-worktree trials from sharing a run
    directory merely because their checked-out commit is the same.
    """
    files = []
    for source_root in SOURCE_ROOTS:
        if source_root.is_file():
            files.append(source_root)
        elif source_root.is_dir():
            files.extend(
                path for path in source_root.rglob("*")
                if path.is_file()
                and path.suffix in SOURCE_SUFFIXES
                and "__pycache__" not in path.parts
            )
    digest = hashlib.sha256()
    for path in sorted(set(files), key=lambda item: item.relative_to(ROOT).as_posix()):
        relative = path.relative_to(ROOT).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _read_existing_summary(run_dir):
    path = run_dir / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _identity_payload(args):
    config_path = Path(args.config).resolve()
    requirements_path = Path(args.requirements).resolve()
    return {
        "schema": 2,
        "model": args.model,
        "loss": args.loss,
        "protocol": args.protocol,
        "config_sha256": _sha256(config_path),
        "requirements_sha256": _sha256(requirements_path),
        "source_sha256": _source_sha256(),
        "extra_args": _canonical_extra(args.extra),
    }


def _identity(args):
    encoded = json.dumps(
        _identity_payload(args), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _git(*arguments):
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _package_versions():
    names = (
        "torch", "torchvision", "lightning", "pytorch-lightning",
        "jsonargparse", "timm", "transformers", "torchmetrics",
        "numpy", "pandas", "opencv-python-headless", "albumentations",
        "iterative-stratification", "positional-encodings", "wandb",
    )
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _data_manifest(config_path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_config = config.get("data", {}).get("datamodule_cfg", {})
    manifest = {
        "split_group": data_config.get("split_group"),
        "split_seed": data_config.get("seed"),
        "val_split": data_config.get("val_split"),
    }
    for name in ("train_df_path", "val_df_path", "test_df_path", "pred_df_path"):
        value = data_config.get(name)
        if not value:
            continue
        path = (ROOT / value).resolve() if not Path(value).is_absolute() else Path(value)
        manifest[name] = {
            "path": str(path),
            "sha256": _sha256(path) if path.is_file() else None,
        }
    return manifest


def _atomic_write(path, payload):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def command_identity(args):
    print(_identity(args))


def command_start(args):
    expected = _identity(args)
    if args.trial_id != expected:
        raise ValueError(
            f"trial identity mismatch: launcher={args.trial_id}, resolved={expected}"
        )
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    payload = {
        "identity": _identity_payload(args),
        "trial_id": expected,
        "seed": args.seed,
        "auto_test": bool(args.auto_test),
        "gpu": args.gpu,
        "data_dir": str(Path(args.data_dir).resolve()),
        "command": [
            str(ROOT / "run_experiment.sh"), args.model, args.loss, args.gpu,
            str(args.seed), str(args.auto_test),
            *list(args.extra[1:] if args.extra[:1] == ["--"] else args.extra),
        ],
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "python": sys.version.replace("\n", " "),
        "packages": _package_versions(),
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("branch", "--show-current"),
            "status": _git("status", "--short"),
            "tracked_diff_sha256": hashlib.sha256(
                (_git("diff", "--binary", "HEAD") or "").encode("utf-8")
            ).hexdigest(),
        },
        "data": _data_manifest(Path(args.config).resolve()),
    }
    backbone_path = os.environ.get("CXR_BACKBONE_CHECKPOINT")
    if backbone_path:
        backbone_path = Path(backbone_path).expanduser().absolute()
        payload["backbone"] = {
            "path": str(backbone_path),
            "sha256": _sha256(backbone_path),
        }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("trial_id") != expected or existing.get("seed") != args.seed:
            raise RuntimeError(f"refusing to reuse mismatched run manifest: {path}")
        payload["first_started_at"] = existing.get(
            "first_started_at", existing.get("started_at")
        )
    else:
        payload["first_started_at"] = payload["started_at"]
    _atomic_write(path, payload)


def command_finish(args):
    path = Path(args.run_dir).resolve() / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = _read_existing_summary(path.parent)
    has_checkpoint = any((path.parent / "checkpoints").glob("*.ckpt"))
    extra_args = payload.get("identity", {}).get("extra_args", [])
    fast_dev_run = any(
        argument in {"--trainer.fast_dev_run=true", "--trainer.fast_dev_run=1"}
        for argument in extra_args
    )
    summary_is_fresh = bool(
        summary
        and summary.get("status") == "completed"
        and summary.get("finished_at", "") >= payload.get("started_at", "")
    )
    if args.exit_code != 0:
        status = "failed"
    elif summary_is_fresh and (has_checkpoint or fast_dev_run):
        status = "completed"
    else:
        # `--print_config` and interrupted/no-op invocations exit zero too; they
        # must never be mistaken for completed training trials.
        status = "dry-run"
    payload.update(
        status=status,
        exit_code=args.exit_code,
        finished_at=datetime.now(timezone.utc).isoformat(),
    )
    _atomic_write(path, payload)


def add_identity_arguments(parser):
    parser.add_argument("--model", required=True)
    parser.add_argument("--loss", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--requirements", default=str(ROOT / "requirements.txt"))
    parser.add_argument("extra", nargs=argparse.REMAINDER)


def build_parser():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="subcommand", required=True)
    identity = commands.add_parser("identity")
    add_identity_arguments(identity)
    identity.set_defaults(handler=command_identity)

    start = commands.add_parser("start")
    add_identity_arguments(start)
    start.add_argument("--run-dir", required=True)
    start.add_argument("--trial-id", required=True)
    start.add_argument("--seed", type=int, required=True)
    start.add_argument("--auto-test", type=int, choices=(0, 1), required=True)
    start.add_argument("--gpu", required=True)
    start.add_argument("--data-dir", required=True)
    start.add_argument("--command", action="append", default=[])
    start.set_defaults(handler=command_start)

    finish = commands.add_parser("finish")
    finish.add_argument("--run-dir", required=True)
    finish.add_argument("--exit-code", type=int, required=True)
    finish.set_defaults(handler=command_finish)
    return parser


def main():
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
