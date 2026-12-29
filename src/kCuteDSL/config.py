"""Minimal ``[tool.kcutedsl]`` project configuration (no weakening/baseline switches)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KCuteConfig:
    """Parsed ``[tool.kcutedsl]`` configuration from ``pyproject.toml``."""

    lint_paths: tuple[str, ...] = ("src", "examples")
    test_paths: tuple[str, ...] = ("tests",)
    symbolic_targets: tuple[str, ...] = ()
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

        raw_test_paths = g("test-paths", "test_paths", cls.test_paths)
        test_paths = tuple(str(p).strip() for p in raw_test_paths if str(p).strip())
        if not test_paths:
            raise ValueError("[tool.kcutedsl].test_paths cannot be empty.")
        return cls(
            lint_paths=tuple(g("lint-paths", "lint_paths", cls.lint_paths)),
            test_paths=test_paths,
            symbolic_targets=tuple(g("symbolic-targets", "symbolic_targets", ())),
            strict_ci=bool(g("strict-ci", "strict_ci", False)),
            enforced_modules=tuple(str(p) for p in g("enforced-modules", "enforced_modules", ())),
        )
