"""Progressive governance configuration (``[tool.kcutedsl]``) and legacy baseline filtering."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kCuteDSL.linter.models import Diagnostic


@dataclass(frozen=True)
class KCuteConfig:
    """Parsed ``[tool.kcutedsl]`` configuration from ``pyproject.toml``."""

    lint_paths: tuple[str, ...] = ("src", "examples")
    test_paths: tuple[str, ...] = ("tests",)
    symbolic_targets: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    ignore_rules: frozenset[str] = frozenset()
    per_path_select: dict[str, tuple[str, ...]] = field(default_factory=dict)
    baseline: str | None = None
    lightweight_max_lines: int = 80
    strict_ci: bool = False
    enforced_modules: tuple[str, ...] = ()

    @classmethod
    def load(cls, start_dir: str | Path = ".") -> KCuteConfig:
        root = Path(start_dir).resolve()
        pyproject = next(
            (
                p / "pyproject.toml"
                for p in (root, *root.parents)
                if (p / "pyproject.toml").is_file()
            ),
            None,
        )
        if pyproject is None:
            return cls()
        sec = (
            tomllib.loads(pyproject.read_text(encoding="utf-8")).get("tool", {}).get("kcutedsl", {})
        )
        if not isinstance(sec, dict) or not sec:
            return cls()

        def g(k1: str, k2: str, default: Any) -> Any:
            return sec.get(k1, sec.get(k2, default))

        raw_pp = g("per-path-select", "per_path_select", {})
        per_path = {
            str(k): tuple(str(r) for r in v)
            for k, v in (raw_pp.items() if isinstance(raw_pp, dict) else ())
            if isinstance(k, str) and isinstance(v, list)
        }
        return cls(
            lint_paths=tuple(g("lint-paths", "lint_paths", cls.lint_paths)),
            test_paths=tuple(g("test-paths", "test_paths", cls.test_paths)),
            symbolic_targets=tuple(g("symbolic-targets", "symbolic_targets", ())),
            exclude=tuple(sec.get("exclude", ())),
            ignore_rules=frozenset(str(r) for r in g("ignore-rules", "ignore_rules", ())),
            per_path_select=per_path,
            baseline=sec.get("baseline"),
            lightweight_max_lines=int(g("lightweight-max-lines", "lightweight_max_lines", 80)),
            strict_ci=bool(g("strict-ci", "strict_ci", False)),
            enforced_modules=tuple(str(p) for p in g("enforced-modules", "enforced_modules", ())),
        )


def _rel(path_str: str, base_dir: Path | None) -> str:
    p = Path(path_str)
    if base_dir is not None:
        with contextlib.suppress(ValueError):
            p = p.resolve().relative_to(base_dir.resolve())
    return p.as_posix()


def diagnostic_fingerprint(diag: Diagnostic, *, base_dir: Path | None = None) -> str:
    return hashlib.sha256(
        f"{_rel(diag.path, base_dir)}|{diag.code}|{diag.message}".encode()
    ).hexdigest()[:16]


def write_baseline(
    diagnostics: Sequence[Diagnostic], output_path: str | Path, *, base_dir: Path | None = None
) -> Path:
    entries = sorted(
        {
            diagnostic_fingerprint(d, base_dir=base_dir): {
                "path": _rel(d.path, base_dir),
                "code": d.code,
                "message": d.message,
            }
            for d in diagnostics
        }.items()
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "version": 1,
                "count": len(entries),
                "entries": [{"fingerprint": fp, **m} for fp, m in entries],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def load_baseline(path: str | Path) -> set[str]:
    p = Path(path)
    if not p.is_file():
        return set()
    return {
        str(e["fingerprint"])
        for e in json.loads(p.read_text(encoding="utf-8")).get("entries", [])
        if "fingerprint" in e
    }


def filter_diagnostics(
    diagnostics: Sequence[Diagnostic],
    config: KCuteConfig,
    *,
    base_dir: Path | None = None,
    baseline_fingerprints: set[str] | None = None,
) -> list[Diagnostic]:
    baseline = baseline_fingerprints
    if baseline is None and config.baseline:
        bp = Path(config.baseline)
        if base_dir is not None and not bp.is_absolute():
            bp = base_dir / bp
        baseline = load_baseline(bp)
    baseline = baseline or set()
    suppressible_audit = {"KA103", "KA104"}

    def _can_suppress(code: str) -> bool:
        if code == "KC304":
            return False
        if code.startswith("KA"):
            return code in suppressible_audit
        return True

    kept: list[Diagnostic] = []
    for d in diagnostics:
        rel = _rel(d.path, base_dir)
        if any(fnmatch.fnmatch(rel, pat) for pat in config.exclude):
            continue
        if d.code in config.ignore_rules and _can_suppress(d.code):
            continue
        sel = next(
            (r for pat, r in config.per_path_select.items() if fnmatch.fnmatch(rel, pat)), None
        )
        if sel is not None and d.code not in sel and _can_suppress(d.code):
            continue
        if diagnostic_fingerprint(d, base_dir=base_dir) in baseline:
            continue
        kept.append(d)
    return kept
