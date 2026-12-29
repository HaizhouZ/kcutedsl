"""Diagnostic models and audited inline-suppression parsing for kCuteDSL linter."""

from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from kCuteDSL.rules import get_rule


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class Diagnostic:
    """Single static analysis finding produced by ``kcutedsl-lint``."""

    code: str
    message: str
    path: str
    line: int
    col: int
    severity: Severity = Severity.ERROR
    hint: str = ""

    def format_text(self) -> str:
        loc = f"{self.path}:{self.line}:{self.col}"
        base = f"{loc}: {self.severity.value.upper()} [{self.code}] {self.message}"
        hint = self.hint or (spec.fix if (spec := get_rule(self.code)) is not None else "")
        return f"{base}\n    hint: {hint}" if hint else base

    def to_dict(self) -> dict[str, Any]:
        spec = get_rule(self.code)
        return {
            "code": self.code,
            "severity": self.severity.value,
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "message": self.message,
            "hint": self.hint or (spec.fix if spec is not None else ""),
            "skill": spec.skill if spec is not None else None,
        }


_IGNORE_RE = re.compile(
    r"#\s*kcutedsl\s*:\s*ignore\s*=\s*([A-Za-z0-9_,\s-]+?)"
    r"(?:\s+reason\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|(\S+)))?\s*$"
)


def parse_inline_ignores(
    source: str,
    path: str | Path,
) -> tuple[dict[int, set[str]], list[Diagnostic]]:
    """Parse ``# kcutedsl: ignore=KCxxx reason="..."`` directives in Python comments.

    Uses Python's tokenizer so string literals and docstrings are never mistaken
    for suppression comments. Any suppression lacking an explicit non-empty
    ``reason=...`` produces a ``KC304`` error and does NOT suppress the line.
    """
    suppressions: dict[int, set[str]] = {}
    diagnostics: list[Diagnostic] = []
    path_str = str(path)

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError:
        return suppressions, diagnostics

    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        comment = tok.string
        lineno, col = tok.start
        if "kcutedsl" not in comment or "ignore" not in comment:
            continue
        match = _IGNORE_RE.search(comment)
        if not match:
            if re.search(r"#\s*kcutedsl\s*:\s*ignore", comment):
                diagnostics.append(
                    Diagnostic(
                        code="KC304",
                        message="Malformed kcutedsl ignore directive; expected "
                        '`# kcutedsl: ignore=KCxxx reason="..."`.',
                        path=path_str,
                        line=lineno,
                        col=col + 1,
                        hint="Specify rule code(s) and a non-empty reason.",
                    )
                )
            continue

        codes_raw = match.group(1)
        reason = (match.group(2) or match.group(3) or match.group(4) or "").strip()
        codes = {c.strip() for c in codes_raw.split(",") if c.strip()}
        if not reason:
            diagnostics.append(
                Diagnostic(
                    code="KC304",
                    message=f"Inline suppression for {sorted(codes)} must provide a non-empty "
                    '`reason="..."`.',
                    path=path_str,
                    line=lineno,
                    col=col + 1,
                    hint="Auditability requires justifying every lint exemption.",
                )
            )
            continue

        suppressions.setdefault(lineno, set()).update(codes)

    return suppressions, diagnostics
