"""Unified staged verification & Agent triage pipeline (``kcutedsl check``)."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kCuteDSL.audit import audit_paths
from kCuteDSL.linter.analyzer import decorator_names, discover_python_files, lint_paths
from kCuteDSL.linter.models import Diagnostic
from kCuteDSL.testing import run_crosshair

_SYM_DECS = frozenset(
    {
        "symbolic_verified",
        "kCuteDSL.testing.symbolic_verified",
        "require",
        "ensure",
        "invariant",
        "icontract.require",
        "icontract.ensure",
        "icontract.invariant",
    }
)


_PURE_CONTRACT_FILES = frozenset({"model.py"})


def _discover_symbolic_files(targets: list[str]) -> tuple[list[str], dict[str, int]]:
    files = discover_python_files(targets)
    sym_files: list[str] = []
    sym_count = 0
    for p in files:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError:
            continue
        found = sum(
            1
            for s in tree.body
            if isinstance(s, ast.FunctionDef) and (decorator_names(s.decorator_list) & _SYM_DECS)
        )
        if p.name in _PURE_CONTRACT_FILES:
            for s in tree.body:
                if isinstance(s, ast.ClassDef):
                    if decorator_names(s.decorator_list) & _SYM_DECS:
                        found += 1
                    found += sum(
                        1
                        for m in s.body
                        if isinstance(m, ast.FunctionDef)
                        and (decorator_names(m.decorator_list) & _SYM_DECS)
                    )
        if found:
            sym_files.append(str(p))
            sym_count += found
    return sorted(sym_files), {"files": len(files), "symbolic_contracts": sym_count}


@dataclass(frozen=True)
class StageReport:
    """Result of one ordered verification stage."""

    stage: str
    ok: bool
    summary: str
    recommended_skill: str | None = None
    details: Any = field(default_factory=list)


@dataclass(frozen=True)
class PipelineReport:
    """Structured triage report for AI Agents and CI."""

    targets: list[str]
    overall_ok: bool
    graph_summary: dict[str, int]
    stages: list[StageReport]
    next_action: str
    first_error: dict[str, Any] | None = None
    next_command: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": self.targets,
            "overall_ok": self.overall_ok,
            "graph_summary": self.graph_summary,
            "stages": [asdict(s) for s in self.stages],
            "first_error": self.first_error,
            "next_command": self.next_command,
            "next_action": self.next_action,
        }

    def format_text(self) -> str:
        lines = [
            f"kcutedsl-check targets={self.targets} overall_ok={self.overall_ok}",
            f"graph_summary={self.graph_summary}",
        ]
        for st in self.stages:
            status = "PASS" if st.ok else "FAIL"
            skill = f" -> read {st.recommended_skill}" if st.recommended_skill else ""
            lines.append(f"  [{status}] {st.stage}: {st.summary}{skill}")
            if not st.ok and st.details:
                text = (
                    st.details if isinstance(st.details, str) else json.dumps(st.details, indent=2)
                )
                for line in text.splitlines()[:25]:
                    lines.append(f"    {line}")
        if self.next_command:
            lines.append(f"next_command: {self.next_command}")
        lines.append(f"next_action: {self.next_action}")
        return "\n".join(lines)


def _run_subprocess(cmd: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    cwd = os.getcwd()
    env["PYTHONPATH"] = f"{cwd}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else cwd
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    return proc.returncode, "\n".join(p for p in (proc.stdout.strip(), proc.stderr.strip()) if p)


def _extract_first_error(stage: StageReport, targets: list[str]) -> tuple[dict[str, Any], str]:
    tgt_str = " ".join(targets)
    rerun = f"uv run kcutedsl check {tgt_str} --stop-on-fail --format json"
    d = stage.details
    if isinstance(d, list) and d and isinstance(d[0], dict):
        first = dict(d[0])
        code = str(first.get("code", ""))
        cmd = f"uv run kcutedsl explain {code}" if code else rerun
        return first, cmd
    if isinstance(d, dict):
        if stage.stage == "style_and_types":
            for tool in ("ruff_format", "ruff", "basedpyright"):
                out = str(d.get(tool, "")).strip()
                if out and "already formatted" not in out and "All checks passed" not in out:
                    line = next((ln.strip() for ln in out.splitlines() if ln.strip()), out)
                    cmd = (
                        f"uv run kcutedsl check {tgt_str} --fix --stop-on-fail --format json"
                        if tool in {"ruff_format", "ruff"}
                        else rerun
                    )
                    return {"stage": stage.stage, "tool": tool, "message": line}, cmd
        if d.get("tach"):
            line = next((ln.strip() for ln in str(d["tach"]).splitlines() if ln.strip()), "")
            return {"stage": stage.stage, "tool": "tach", "message": line}, "uv run tach check"
        if isinstance(d.get("audit"), list) and d["audit"]:
            first = dict(d["audit"][0])
            return first, f"uv run kcutedsl explain {first.get('code', '')}".strip()
        for key in ("stdout", "stderr"):
            out = str(d.get(key, "")).strip()
            if out:
                return {"stage": stage.stage, "message": out.splitlines()[0]}, rerun
    if isinstance(d, str) and d.strip():
        lines = [ln.strip() for ln in d.splitlines() if ln.strip()]
        failed = next((ln for ln in lines if ln.startswith("FAILED ")), lines[0])
        return {"stage": stage.stage, "message": failed}, rerun
    return {"stage": stage.stage, "message": stage.summary}, rerun


def finalize_report(
    targets: list[str],
    graph_summary: dict[str, int],
    stages: list[StageReport],
) -> PipelineReport:
    failing = [s for s in stages if not s.ok]
    if not failing:
        return PipelineReport(
            targets,
            True,
            graph_summary,
            stages,
            "ALL STAGES PASSED. Ready to commit or open PR.",
            first_error=None,
            next_command="",
        )
    first_err, next_cmd = _extract_first_error(failing[0], targets)
    next_action = (
        f"Fix stage '{failing[0].stage}' first using {failing[0].recommended_skill}, "
        "then re-run kcutedsl check/run."
    )
    return PipelineReport(
        targets,
        False,
        graph_summary,
        stages,
        next_action,
        first_error=first_err,
        next_command=next_cmd,
    )


def _git_changed_python_files() -> list[str]:
    rc, out = _run_subprocess(["git", "status", "--porcelain"])
    if rc != 0:
        return []
    files: list[str] = []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        raw = line[3:].strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1].strip()
        if raw.endswith(".py") and Path(raw).is_file():
            files.append(raw)
    return sorted(set(files))


def run_pipeline(
    targets: list[str],
    *,
    lint_targets: list[str] | None = None,
    symbolic_targets: list[str] | None = None,
    pytest_targets: list[str] | None = None,
    stop_on_fail: bool = False,
    strict_ci: bool = False,
    auto_fix: bool = False,
    changed_only: bool = False,
) -> PipelineReport:
    """Execute the unified 6-stage verification and triage pipeline."""
    stages: list[StageReport] = []
    if changed_only and not strict_ci:
        changed = _git_changed_python_files()
        targets = changed
        lint_targets = [f for f in changed if not f.startswith("tests/")]
    effective_lint = lint_targets if lint_targets is not None else targets

    # Stage 1: File & symbolic-contract discovery
    discovered_sym, summary = _discover_symbolic_files(targets)
    effective_sym = discovered_sym if (strict_ci or symbolic_targets is None) else symbolic_targets
    stages.append(
        StageReport(
            "index",
            True,
            f"Indexed {summary['files']} file(s) and "
            f"{summary['symbolic_contracts']} symbolic contract(s).",
            details=summary,
        )
    )

    if auto_fix and not strict_ci and targets:
        _run_subprocess([sys.executable, "-m", "ruff", "format", *targets])
        _run_subprocess([sys.executable, "-m", "ruff", "check", "--fix", *targets])

    def _stage_style() -> StageReport:
        if not targets:
            style_ok, fmt_out, ruff_out, type_out = True, "", "", ""
        else:
            fmt_rc, fmt_out = _run_subprocess(
                [sys.executable, "-m", "ruff", "format", "--check", *targets]
            )
            ruff_rc, ruff_out = _run_subprocess([sys.executable, "-m", "ruff", "check", *targets])
            type_rc, type_out = _run_subprocess([sys.executable, "-m", "basedpyright", *targets])
            style_ok = fmt_rc == 0 and ruff_rc == 0 and type_rc == 0
        return StageReport(
            "style_and_types",
            style_ok,
            "ruff format, ruff lint & basedpyright passed."
            if style_ok
            else "ruff format, ruff check, or basedpyright reported errors.",
            None if style_ok else "skills/kcutedsl-authoring/SKILL.md",
            []
            if style_ok
            else {"ruff_format": fmt_out, "ruff": ruff_out, "basedpyright": type_out},
        )

    def _stage_lint() -> StageReport:
        lint_diags = lint_paths(effective_lint)
        lint_ok = not lint_diags
        lint_skill = (
            None
            if lint_ok
            else (
                "skills/kcutedsl-aot-graph/SKILL.md"
                if any(d.code.startswith("KC4") for d in lint_diags)
                else "skills/kcutedsl-authoring/SKILL.md"
            )
        )
        return StageReport(
            "ownership_lint",
            lint_ok,
            "0 ownership/AST diagnostics."
            if lint_ok
            else f"{len(lint_diags)} diagnostic(s) found.",
            lint_skill,
            [d.to_dict() for d in lint_diags],
        )

    def _stage_symbolic() -> StageReport:
        if not effective_sym:
            return StageReport("symbolic", True, "No @symbolic_verified targets in scope.")
        ch = run_crosshair(effective_sym, analysis_kind="asserts,icontract")
        return StageReport(
            "symbolic",
            ch.ok,
            f"CrossHair verified {len(effective_sym)} module(s)."
            if ch.ok
            else "CrossHair found symbolic counterexample(s).",
            None if ch.ok else "skills/kcutedsl-testing/SKILL.md",
            [] if ch.ok else {"stdout": ch.stdout, "stderr": ch.stderr},
        )

    def _stage_pytest() -> StageReport:
        pt_cmd = [sys.executable, "-m", "pytest"]
        if changed_only and not strict_ci and importlib.util.find_spec("testmon") is not None:
            pt_cmd.append("--testmon")
        elif not pytest_targets and importlib.util.find_spec("xdist") is not None:
            pt_cmd.extend(["-n", "4", "--dist", "loadscope"])
        if effective_sym and not pytest_targets:
            pt_cmd.extend(["-m", "not symbolic"])
        pt_cmd.extend(pytest_targets or [])
        pt_rc, pt_out = _run_subprocess(pt_cmd)
        pt_ok = pt_rc in (0, 5) if changed_only and not strict_ci else pt_rc == 0
        return StageReport(
            "property_and_runtime",
            pt_ok,
            "pytest suite passed." if pt_ok else "pytest reported test failure(s).",
            None if pt_ok else "skills/kcutedsl-testing/SKILL.md",
            [] if pt_ok else pt_out,
        )

    def _stage_audit() -> StageReport:
        audit_diags = list(
            audit_paths(targets, check_completeness=not changed_only, strict_ci=strict_ci)
        )
        if strict_ci and changed_only:
            audit_diags.append(
                Diagnostic(
                    "KA404",
                    "strict_ci forbids --changed incremental mode.",
                    "pyproject.toml",
                    1,
                    1,
                )
            )
        if strict_ci and symbolic_targets is not None:
            audit_diags.append(
                Diagnostic(
                    "KA404",
                    "strict_ci forbids overriding auto-discovered CrossHair targets "
                    "with --symbolic.",
                    "pyproject.toml",
                    1,
                    1,
                )
            )
        tach_ran = Path("tach.toml").is_file()
        tach_cmd = [sys.executable, "-m", "tach", "check", *(["--exact"] if strict_ci else [])]
        tach_rc, tach_out = _run_subprocess(tach_cmd) if tach_ran else (0, "")
        tach_ok = tach_rc == 0
        lock_ran = strict_ci and Path("pyproject.toml").is_file() and Path("uv.lock").is_file()
        lock_ok = True
        lock_out = ""
        if lock_ran:
            uv_bin = shutil.which("uv")
            if uv_bin is not None:
                lock_rc, lock_out = _run_subprocess([uv_bin, "lock", "--check", "--offline"])
                if lock_rc != 0:
                    lock_ok = False
        audit_ok = not audit_diags and tach_ok and lock_ok
        audit_details: Any = [d.to_dict() for d in audit_diags]
        if not tach_ok or not lock_ok:
            audit_details = {"audit": audit_details}
            if not tach_ok:
                audit_details["tach"] = tach_out
            if not lock_ok:
                audit_details["uv_lock"] = lock_out
        return StageReport(
            "audit",
            audit_ok,
            (
                f"0 audit findings{' + tach check passed' if tach_ran and tach_ok else ''}"
                f"{' + uv lock --check passed' if lock_ran and lock_ok else ''}."
            )
            if audit_ok
            else (
                "tach check reported boundary violation(s)."
                if not tach_ok
                else (
                    "uv.lock is out of sync with pyproject.toml (run 'uv lock')."
                    if not lock_ok
                    else f"{len(audit_diags)} audit finding(s)."
                )
            ),
            None
            if audit_ok
            else (
                "skills/kcutedsl-arch/SKILL.md"
                if not tach_ok
                else "skills/kcutedsl-verify/SKILL.md"
            ),
            audit_details,
        )

    runners = (_stage_style, _stage_lint, _stage_symbolic, _stage_pytest, _stage_audit)
    if stop_on_fail:
        for fn in runners:
            st = fn()
            stages.append(st)
            if not st.ok:
                return finalize_report(targets, summary, stages)
    else:
        with ThreadPoolExecutor(max_workers=len(runners)) as pool:
            futs = [pool.submit(fn) for fn in runners]
            stages.extend(f.result() for f in futs)
    return finalize_report(targets, summary, stages)


def _normalize_targets(raw: list[str]) -> list[str]:
    out: list[str] = []
    for item in raw:
        out.extend(
            item.removeprefix("target=").split(",") if item.startswith("target=") else [item]
        )
    return [p for p in out if p] or [d for d in ("src", "examples", "tests") if Path(d).exists()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kcutedsl check", description="Unified DbC verification gate.")
    p.add_argument("targets", nargs="*", help="Paths to check (default: src examples tests).")
    p.add_argument("--lint-paths", nargs="+", default=None)
    p.add_argument("--symbolic", nargs="*", default=None)
    p.add_argument("--pytest-targets", nargs="*", default=None)
    p.add_argument("--stop-on-fail", action="store_true")
    p.add_argument("--fix", action="store_true", help="Auto-format & ruff --fix before checking.")
    p.add_argument(
        "--changed",
        action="store_true",
        help="Incremental mode: check git-changed files + pytest --testmon.",
    )
    p.add_argument("--strict-ci", action="store_true")
    p.add_argument("--format", choices=("text", "json"), default="text")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.lint_paths:
        lint_t = list(a.lint_paths)
        all_t = list(lint_t)
        if Path("tests").exists() and "tests" not in all_t:
            all_t.append("tests")
    else:
        all_t = _normalize_targets(a.targets)
        lint_t = [p for p in all_t if p != "tests"] or all_t
    report = run_pipeline(
        all_t,
        lint_targets=lint_t,
        symbolic_targets=a.symbolic,
        pytest_targets=a.pytest_targets,
        stop_on_fail=a.stop_on_fail,
        strict_ci=a.strict_ci,
        auto_fix=a.fix,
        changed_only=a.changed,
    )
    if a.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())
        if report.overall_ok:
            print("==> kcutedsl-check: ALL GATES PASSED.")
    return 0 if report.overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
