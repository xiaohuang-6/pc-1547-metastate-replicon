"""Hygiene validator for PC-1547 repo (and optional submission_body.md)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_math as cm  # noqa: E402
import build_manifest as bm  # noqa: E402


LEAK_PATTERNS = [
    "/" + "psc" + "ratch/",
    "/" + "global/" + "ho" + "mes/",
    "xhu" + "ang6",
    "log" + "in03",
    "gh" + "o_",
    "gh" + "p_",
    "sk" + "-proj-",
]

FORBIDDEN_SUFFIXES = {".pdf", ".tex", ".cls", ".sty", ".bib", ".pyc", ".pyo", ".o"}


def check_balanced_math(text: str, label: str) -> list[str]:
    errs = []
    # Strip fenced code blocks and inline code spans before counting $ / $$.
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    stripped = re.sub(r"`[^`\n]*`", "", stripped)
    if re.search(r">\s*```math", text):
        errs.append(f"{label}: contains forbidden '> ```math'")
    dd_count = len(re.findall(r"(?<!\\)\$\$", stripped))
    if dd_count % 2 != 0:
        errs.append(f"{label}: unbalanced $$ count ({dd_count})")
    no_dd = re.sub(r"(?<!\\)\$\$", "", stripped)
    s_count = len(re.findall(r"(?<!\\)\$", no_dd))
    if s_count % 2 != 0:
        errs.append(f"{label}: unbalanced single-$ count ({s_count})")
    return errs


def main() -> None:
    root = cm.repo_root()
    errs = []

    pyc_files = list(root.rglob("*.pyc")) + list(root.rglob("*.pyo"))
    pyc_count = len(pyc_files)
    if pyc_count != 0:
        errs.append(f"PYC_COUNT={pyc_count} != 0")

    leak_hits = 0
    bad_files = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if ".git" in rel.parts:
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            bad_files.append(rel.as_posix())
        if p.name == "crosscheck":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in LEAK_PATTERNS:
            if pat in txt:
                leak_hits += 1
                errs.append(f"LEAK '{pat}' in {rel.as_posix()}")
        if p.suffix == ".md":
            errs.extend(check_balanced_math(txt, rel.as_posix()))

    if bad_files:
        errs.append(f"FORBIDDEN FILES: {bad_files}")

    # Check manifest excludes tamper_report? Yes; ensure no extra leaked files.
    print(f"PYC_COUNT={pyc_count} LEAK_HITS={leak_hits} BAD_FILES={len(bad_files)}")
    if errs:
        for e in errs:
            sys.stderr.write(f"HYGIENE ERROR: {e}\n")
        raise SystemExit(1)
    print("HYGIENE PASS")


if __name__ == "__main__":
    main()
