"""Rust ``ast-grep`` declarative rule runner for kCuteDSL (``sgconfig.yml`` + ``rules/``)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from kCuteDSL.linter.models import Diagnostic, Severity, parse_inline_ignores

_DEFAULT_SG_CONFIG = Path(__file__).resolve().parent / "sgconfig.yml"


def _find_ast_grep_bin() -> str | None:
    venv_bin = Path(sys.executable).parent / "ast-grep"
    if venv_bin.is_file():
        return str(venv_bin)
    return shutil.which("ast-grep") or shutil.which("sg")


def _resolve_config(config_path: str | Path | None = None) -> Path:
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise RuntimeError(f"ast-grep config not found: {p}")
        return p
    if _DEFAULT_SG_CONFIG.is_file():
        return _DEFAULT_SG_CONFIG
    cwd_cfg = Path.cwd() / "sgconfig.yml"
    if cwd_cfg.is_file():
        return cwd_cfg
    raise RuntimeError(f"Bundled ast-grep config missing: {_DEFAULT_SG_CONFIG}")


def run_ast_grep(
    paths: Sequence[str | Path],
    *,
    config_path: str | Path | None = None,
    prefix: str | None = None,
    path_override: str | None = None,
    suppressions: dict[int, set[str]] | None = None,
    suppressible_codes: frozenset[str] | None = None,
) -> list[Diagnostic]:
    """Run Rust ``ast-grep scan`` on ``paths`` and return normalized ``Diagnostic`` objects."""
    if not paths:
        return []
    sg_bin = _find_ast_grep_bin()
    if sg_bin is None:
        raise RuntimeError("ast-grep binary not found; cannot run declarative KC*/KA* rules.")
    cfg = _resolve_config(config_path)
    cmd = [sg_bin, "scan", "-c", str(cfg), "--json=compact", *(str(p) for p in paths)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    raw = proc.stdout.strip()
    if proc.returncode != 0 and not raw:
        raise RuntimeError(
            f"ast-grep scan failed (rc={proc.returncode}): {proc.stderr.strip() or 'no output'}"
        )
    if not raw:
        return []
    matches = json.loads(raw)
    file_suppressions: dict[str, dict[int, set[str]]] = {}
    diags: list[Diagnostic] = []
    for m in matches:
        rule_id = str(m.get("ruleId", "KC000"))
        code = rule_id.split("-", 1)[0]
        if prefix is not None and not code.startswith(prefix):
            continue
        start = m.get("range", {}).get("start", {})
        line = int(start.get("line", 0)) + 1
        raw_file = str(m.get("file", "<unknown>"))
        active_sup = suppressions
        if active_sup is None and raw_file != "<unknown>":
            if raw_file not in file_suppressions:
                fp = Path(raw_file)
                if fp.is_file():
                    file_suppressions[raw_file], _ = parse_inline_ignores(
                        fp.read_text(encoding="utf-8"), raw_file
                    )
                else:
                    file_suppressions[raw_file] = {}
            active_sup = file_suppressions[raw_file]
        if (
            active_sup
            and code in active_sup.get(line, set())
            and (suppressible_codes is None or code in suppressible_codes)
        ):
            continue
        sev = Severity.WARNING if m.get("severity") == "warning" else Severity.ERROR
        diags.append(
            Diagnostic(
                code=code,
                message=str(m.get("message", rule_id)),
                path=path_override or str(m.get("file", "<unknown>")),
                line=line,
                col=int(start.get("column", 0)) + 1,
                severity=sev,
            )
        )
    return diags


def run_ast_grep_source(
    source: str,
    *,
    path: str | Path = "<memory>",
    config_path: str | Path | None = None,
    prefix: str | None = None,
    suppressions: dict[int, set[str]] | None = None,
    suppressible_codes: frozenset[str] | None = None,
) -> list[Diagnostic]:
    """Run Rust ``ast-grep scan`` on an in-memory Python source snippet."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=True) as tmp:
        tmp.write(source)
        tmp.flush()
        return run_ast_grep(
            [tmp.name],
            config_path=config_path,
            prefix=prefix,
            path_override=str(path),
            suppressions=suppressions,
            suppressible_codes=suppressible_codes,
        )
