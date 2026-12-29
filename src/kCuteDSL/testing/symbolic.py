"""CrossHair Z3 symbolic execution helpers for kCuteDSL specs and index models."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def symbolic_verified[F: Callable[..., Any]](fn: F) -> F:
    """Marker decorator denoting a pure-Python contract verified by CrossHair."""
    fn.__kcutedsl_symbolic__ = True  # type: ignore[attr-defined]
    return fn


@dataclass(frozen=True)
class CrossHairResult:
    """Outcome of invoking CrossHair on one or more modules/files."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        combined = f"{self.stdout}\n{self.stderr}"
        return self.returncode == 0 and "no checkable functions" not in combined


def run_crosshair(
    targets: list[str],
    *,
    analysis_kind: str = "asserts",
    per_condition_timeout: float = 2.0,
    per_path_timeout: float = 1.0,
) -> CrossHairResult:
    """Run ``crosshair check`` against Python modules or file paths."""
    cmd = [
        sys.executable,
        "-m",
        "crosshair",
        "check",
        f"--analysis_kind={analysis_kind}",
        f"--per_condition_timeout={per_condition_timeout}",
        f"--per_path_timeout={per_path_timeout}",
        *targets,
    ]
    env = os.environ.copy()
    cwd = os.getcwd()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{cwd}{os.pathsep}{existing_pp}" if existing_pp else cwd
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env, timeout=30)
    except subprocess.TimeoutExpired as exc:
        return CrossHairResult(
            returncode=124,
            stdout=str(exc.stdout or ""),
            stderr=f"CrossHair timed out after 30s on {targets}",
        )
    return CrossHairResult(
        returncode=proc.returncode,
        stdout=proc.stdout.strip(),
        stderr=proc.stderr.strip(),
    )
