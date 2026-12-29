"""Single unified CLI entrypoint (``kcutedsl <command>``) for the entire framework."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from kCuteDSL.aot.cli import build_parser as aot_parser, main as aot_main
from kCuteDSL.audit.auditor import audit_paths
from kCuteDSL.config import KCuteConfig, filter_diagnostics, load_baseline, write_baseline
from kCuteDSL.linter.analyzer import lint_paths
from kCuteDSL.linter.models import Diagnostic, Severity
from kCuteDSL.pipeline import (
    build_check_parser,
    build_parser as run_parser,
    check_main,
    main as run_main,
)
from kCuteDSL.rules import build_parser as explain_parser, main as explain_main
from kCuteDSL.scaffold import build_parser as new_op_parser, main as new_op_main
from kCuteDSL.verification.completeness import (
    build_parser as verify_fw_parser,
    main as verify_framework_main,
)


def _build_diag_parser(prog: str, desc: str, *, is_audit: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=desc)
    parser.add_argument("paths", nargs="*", default=None, help="Files or directories to check.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--baseline", type=Path, default=None, help="JSON baseline file.")
    parser.add_argument("--write-baseline", type=Path, default=None, help="Write JSON baseline.")
    if is_audit:
        parser.add_argument("--no-completeness", action="store_true")
        parser.add_argument("--strict-ci", action="store_true")
    return parser


def _run_diag_cli(
    args: argparse.Namespace,
    raw: list[Diagnostic],
    config: KCuteConfig,
    label: str,
) -> int:
    cwd = Path.cwd()
    if args.write_baseline is not None:
        kept = filter_diagnostics(raw, config, base_dir=cwd, baseline_fingerprints=set())
        write_baseline(kept, args.write_baseline, base_dir=cwd)
        print(f"{label}: wrote {len(kept)} baseline entries to {args.write_baseline}")
        return 0

    fps = load_baseline(args.baseline) if args.baseline is not None else None
    diags = filter_diagnostics(raw, config, base_dir=cwd, baseline_fingerprints=fps)
    if args.format == "json":
        print(json.dumps([d.to_dict() for d in diags], indent=2))
    else:
        for d in diags:
            print(d.format_text())
        if not diags:
            print(f"{label}: all checks passed.")
    return 1 if any(d.severity == Severity.ERROR for d in diags) else 0


def lint_parser() -> argparse.ArgumentParser:
    return _build_diag_parser("kcutedsl lint", "AST/trait/ownership linter (KC101-KC508).")


def lint_main(argv: list[str] | None = None) -> int:
    args = lint_parser().parse_args(argv)
    cfg = KCuteConfig.load(Path.cwd())
    paths = args.paths if args.paths else list(cfg.lint_paths)
    return _run_diag_cli(args, lint_paths(paths), cfg, "kcutedsl lint")


def audit_parser() -> argparse.ArgumentParser:
    return _build_diag_parser(
        "kcutedsl audit", "Anti-cheating & sealed-module auditor (KA101-KA404).", is_audit=True
    )


def audit_main(argv: list[str] | None = None) -> int:
    args = audit_parser().parse_args(argv)
    cfg = KCuteConfig.load(Path.cwd())
    paths = args.paths if args.paths else [*cfg.lint_paths, *cfg.test_paths]
    raw = audit_paths(paths, check_completeness=not args.no_completeness, strict_ci=args.strict_ci)
    return _run_diag_cli(args, raw, cfg, "kcutedsl audit")


_SUBCOMMANDS: dict[
    str,
    tuple[str, Callable[[list[str] | None], int], Callable[[], argparse.ArgumentParser]],
] = {
    "check": ("Run unified verification gate", check_main, build_check_parser),
    "run": ("Run staged Agent triage pipeline", run_main, run_parser),
    "lint": ("Run AST/trait/ownership linter (KC101-KC508)", lint_main, lint_parser),
    "audit": ("Run anti-cheating & sealed-module auditor (KA101-KA404)", audit_main, audit_parser),
    "aot": ("Compile AOT variants, emit CMake/.pyi stubs", aot_main, aot_parser),
    "new-op": ("Scaffold a canonical or @lightweight_kernel operator", new_op_main, new_op_parser),
    "explain": ("Look up canonical rule definitions & fix recipes", explain_main, explain_parser),
    "verify-framework": (
        "Run automated framework meta-completeness & Z3 gate",
        verify_framework_main,
        verify_fw_parser,
    ),
}


def get_subcommand_parsers() -> dict[str, argparse.ArgumentParser]:
    """Return ``{'kcutedsl <subcmd>': parser}`` for formal Skill CLI verification."""
    return {f"kcutedsl {name}": p_fn() for name, (_, _, p_fn) in _SUBCOMMANDS.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kcutedsl",
        description="Unified CLI for kCuteDSL framework, linter, AOT/CMake & verification.",
    )
    parser.add_argument("command", choices=tuple(_SUBCOMMANDS), help="Subcommand to execute.")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for the subcommand.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parsed = build_parser().parse_args(argv)
    _, handler, _ = _SUBCOMMANDS[parsed.command]
    return handler(parsed.args)


if __name__ == "__main__":
    raise SystemExit(main())
