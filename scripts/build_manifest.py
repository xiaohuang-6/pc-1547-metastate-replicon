"""Deterministic SHA-256 manifest builder and verifier for PC-1547."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_math as cm  # noqa: E402


EXCLUDE_NAMES = {"manifest.json", "crosscheck"}
EXCLUDE_PARTS = {".git", "__pycache__"}


def iter_tracked_files(root: Path) -> list[Path]:
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in EXCLUDE_PARTS for part in rel.parts):
            continue
        if p.name in EXCLUDE_NAMES or p.suffix in (".pyc", ".pyo", ".o"):
            continue
        if rel.as_posix() == "data/tamper_report.json":
            continue
        files.append(p)
    return files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: Path) -> dict:
    entries = {}
    for p in iter_tracked_files(root):
        rel = p.relative_to(root).as_posix()
        entries[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    return {
        "schema": "pc-manifest/1",
        "file_count": len(entries),
        "files": entries,
    }


def verify_manifest(root: Path) -> tuple[bool, list[str]]:
    mp = root / "manifest.json"
    if not mp.is_file():
        return False, ["manifest.json missing"]
    expected = json.loads(mp.read_text(encoding="utf-8"))
    actual = build_manifest(root)
    errs = []
    exp_files = expected.get("files", {})
    act_files = actual.get("files", {})
    for k in sorted(set(exp_files) | set(act_files)):
        if k not in exp_files:
            errs.append(f"unexpected file: {k}")
        elif k not in act_files:
            errs.append(f"missing file: {k}")
        elif exp_files[k] != act_files[k]:
            errs.append(f"hash/size mismatch: {k}")
    if expected.get("file_count") != len(exp_files):
        errs.append("file_count mismatch")
    return (len(errs) == 0), errs


def main() -> None:
    root = cm.repo_root()
    mode = sys.argv[1] if len(sys.argv) > 1 else "build"
    if mode == "build":
        m = build_manifest(root)
        cm.write_json_deterministic(root / "manifest.json", m)
        print(f"MANIFEST BUILT: {m['file_count']} files")
    elif mode == "verify":
        ok, errs = verify_manifest(root)
        if not ok:
            for e in errs:
                sys.stderr.write(f"MANIFEST ERROR: {e}\n")
            raise SystemExit(1)
        m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        print(f"MANIFEST VERIFIED: {m['file_count']} files")
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
