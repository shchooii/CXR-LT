#!/usr/bin/env python3
"""Copy publishable working-tree files into a new directory, without Git history.

Read-only Git commands select files; this tool never stages, commits, or pushes.
Ignored files are excluded even when they are tracked (for example .idea/).
"""

import argparse
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 10 * 1024 * 1024


def source_files():
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE,
    )
    candidates = sorted(set(filter(None, result.stdout.split(b"\0"))))
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin", "-z"],
        cwd=ROOT, input=b"\0".join(candidates) + b"\0",
        stdout=subprocess.PIPE, check=False,
    )
    if ignored.returncode not in (0, 1):
        raise RuntimeError("git check-ignore failed; no snapshot was created")
    excluded = set(ignored.stdout.split(b"\0"))
    files = []
    for raw in candidates:
        if raw in excluded:
            continue
        relative = Path(raw.decode("utf-8", errors="surrogateescape"))
        if relative.is_absolute() or ".." in relative.parts or ".git" in relative.parts:
            raise ValueError(f"Unsafe source path: {relative}")
        source = ROOT / relative
        if any(part.is_symlink() for part in [source, *source.parents]):
            raise ValueError(f"Review symlink before export: {relative}")
        if not source.exists():
            continue  # Keep pre-existing working-tree deletions in the snapshot.
        if not source.is_file():
            raise ValueError(f"Expected a regular source file: {relative}")
        if source.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"Review file larger than 10 MiB before export: {relative}")
        files.append(relative)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory outside this repository")
    parser.add_argument("--dry-run", action="store_true", help="List files without copying")
    args = parser.parse_args()
    destination = args.destination.expanduser().resolve()
    if destination == ROOT or ROOT in destination.parents:
        parser.error("destination must be outside the source repository")
    if destination.exists():
        parser.error("destination must not already exist; existing files are never overwritten")
    files = source_files()
    if not files:
        parser.error("no source files found")
    total = sum((ROOT / relative).stat().st_size for relative in files)
    if args.dry_run:
        for relative in files:
            print(relative)
    else:
        destination.mkdir(parents=True, exist_ok=False)
        for relative in files:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
    action = "Would export" if args.dry_run else "Exported"
    print(f"{action} {len(files)} files ({total / 1024**2:.2f} MiB) to {destination}")
    print("Git history, ignored files, and missing files are excluded.")


if __name__ == "__main__":
    main()
