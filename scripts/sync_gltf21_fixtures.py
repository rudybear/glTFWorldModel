#!/usr/bin/env python3
"""Copy the shared glTF 2.1 fixtures from the gltf-interactivity repo.

    python scripts/sync_gltf21_fixtures.py --src /path/to/gltf-interactivity[/fixtures/gltf-2.1]

Copies ``fixtures/gltf-2.1/**`` (incl. ``manifest.json``) into
``tests/fixtures/gltf21/`` and records where it came from in
``tests/fixtures/gltf21/SOURCE.json`` (source git commit, spec pin, file list
with sha256). The fixtures are generated there (``pnpm gen:gltf21-fixtures``);
never edit the copies here -- re-run this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "gltf21"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="gltf-interactivity checkout (or its fixtures/gltf-2.1 dir)")
    ap.add_argument("--dest", default=str(DEST))
    args = ap.parse_args(argv)

    src = Path(args.src).resolve()
    fixtures = src if (src / "manifest.json").exists() else src / "fixtures" / "gltf-2.1"
    if not (fixtures / "manifest.json").exists():
        print(f"no manifest.json under {fixtures}", file=sys.stderr)
        return 2
    repo = Path(_git(fixtures, "rev-parse", "--show-toplevel"))
    commit = _git(repo, "rev-parse", "HEAD")
    dirty = bool(_git(repo, "status", "--porcelain", "--", str(fixtures)))
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")

    dest = Path(args.dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(fixtures, dest)

    manifest = json.loads((fixtures / "manifest.json").read_text())
    files = {
        str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(dest.rglob("*"))
        if p.is_file()
    }
    (dest / "SOURCE.json").write_text(
        json.dumps(
            {
                "source_repo": "gltf-interactivity (local checkout)",
                "source_commit": commit,
                "source_branch": branch,
                "source_fixtures_dir_dirty": dirty,
                "spec_commit": manifest.get("specCommit"),
                "files_sha256": files,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"copied {len(files)} files from {fixtures} (commit {commit[:7]}, branch {branch}) to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
