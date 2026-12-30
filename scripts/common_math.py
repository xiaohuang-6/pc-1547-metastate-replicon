"""Shared high-precision (80-dps python-flint Arb + mpmath) utilities for PC-1547."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def refuse_optimized_python() -> None:
    """Refuse python -O / -OO / PYTHONOPTIMIZE with literal exit code 2."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "").strip()
    if (not __debug__) or (sys.flags.optimize != 0) or (opt_env not in ("", "0")):
        sys.stderr.write(
            "ERROR: optimized Python (-O/-OO or PYTHONOPTIMIZE) is refused (exit 2).\n"
        )
        raise SystemExit(2)


refuse_optimized_python()

import flint  # noqa: E402
import mpmath as mp  # noqa: E402

DPS = 80
flint.ctx.dps = DPS
mp.mp.dps = DPS


def arb_str(x: flint.arb, digits: int = 30) -> str:
    """Deterministic decimal string from an Arb ball (midpoint formatted)."""
    return mp.nstr(mp.mpf(x.str(digits + 20, radius=False)), digits)


def arb_rad_str(x: flint.arb) -> str:
    """Deterministic upper-bound radius string from an Arb ball."""
    val = float(x.rad())
    return f"{val:.3e}"


def mpf_str(x: mp.mpf, digits: int = 30) -> str:
    """Deterministic decimal string from an mpmath mpf value."""
    return mp.nstr(x, digits)


def write_json_deterministic(path: Path, payload: Any) -> None:
    """Write canonical sorted-key UTF-8 JSON with trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def require(condition: bool, message: str) -> None:
    """Unconditional check (never disabled even if assertions were altered)."""
    if not condition:
        raise RuntimeError(f"CHECK FAILED: {message}")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return repo_root() / "data"
