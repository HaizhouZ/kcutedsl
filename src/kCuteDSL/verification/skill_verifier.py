"""Formal verification of Agent Skills (``SKILL.md``) via Z3 SMT & executable checks."""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import shlex
import textwrap
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from kCuteDSL.audit import audit_source
from kCuteDSL.linter.analyzer import lint_source

_FENCE_RE = re.compile(r"```(python|bash)\n(.*?)```", re.DOTALL)
_SKILL_PATH_RE = re.compile(r"skills/kcutedsl-[a-z0-9-]+/SKILL\.md")
_FAILABLE_STAGES = (
    "style_and_types",
    "ownership_lint",
    "symbolic",
    "property_and_runtime",
    "audit",
)
_CANONICAL_STAGE_ROUTES: dict[str, tuple[str, ...]] = {
    "style_and_types": ("skills/kcutedsl-authoring/SKILL.md",),
    "ownership_lint": (
        "skills/kcutedsl-authoring/SKILL.md",
        "skills/kcutedsl-aot-graph/SKILL.md",
    ),
    "symbolic": ("skills/kcutedsl-testing/SKILL.md",),
    "property_and_runtime": ("skills/kcutedsl-testing/SKILL.md",),
    "audit": ("skills/kcutedsl-arch/SKILL.md", "skills/kcutedsl-verify/SKILL.md"),
}


@dataclass(frozen=True)
class SkillContract:
    """Parsed formal contract from a ``SKILL.md`` YAML frontmatter."""

    name: str
    path: str
    applies_to: tuple[str, ...]
    handles_stages: tuple[str, ...]
    requires: tuple[str, ...]
    forbids: tuple[str, ...]


@dataclass(frozen=True)
class SkillVerificationFinding:
    """Single formal skill verification failure."""

    check: str
    skill: str
    message: str


def parse_skill_contract(skill_path: Path, repo_root: Path | None = None) -> SkillContract:
    """Parse ``name`` and ``contract`` block from a ``SKILL.md`` file."""
    text = skill_path.read_text(encoding="utf-8")
    rel = skill_path.relative_to(repo_root).as_posix() if repo_root else str(skill_path)
    parts = text.split("---\n", 2)
    if not text.startswith("---\n") or len(parts) < 3:
        raise ValueError(f"{rel}: missing or malformed YAML frontmatter")
    fm: dict[str, Any] = yaml.safe_load(parts[1]) or {}
    name, contract = str(fm.get("name", "")), fm.get("contract")
    if not name or not isinstance(contract, dict):
        raise ValueError(f"{rel}: missing frontmatter 'name' or 'contract'")

    def _tup(key: str) -> tuple[str, ...]:
        raw = contract.get(key, ())
        if not isinstance(raw, list):
            raise ValueError(f"{rel}: contract.{key} must be a list")
        return tuple(str(x) for x in raw)

    return SkillContract(
        name, rel, _tup("applies_to"), _tup("handles_stages"), _tup("requires"), _tup("forbids")
    )


def prove_skill_policy_consistency(
    contracts: Sequence[SkillContract],
) -> list[SkillVerificationFinding]:
    """Use Z3 SMT to prove the joint policy across all Skills is satisfiable (SAT)."""
    import z3  # type: ignore[import-untyped]

    findings: list[SkillVerificationFinding] = []
    solver = z3.Solver()
    syms: dict[tuple[str, str], Any] = {}
    req_by: dict[tuple[str, str], list[str]] = {}
    forb_by: dict[tuple[str, str], list[str]] = {}

    for c in contracts:
        if not c.applies_to:
            findings.append(
                SkillVerificationFinding("skill_policy_z3", c.name, "Empty contract.applies_to.")
            )
            continue
        if overlap := sorted(set(c.requires) & set(c.forbids)):
            findings.append(
                SkillVerificationFinding(
                    "skill_policy_z3",
                    c.name,
                    f"Skill self-contradicts on {overlap} (both required and forbidden).",
                )
            )
        for d in c.applies_to:
            for p in c.requires:
                sym = syms.setdefault((d, p), z3.Bool(f"{d}__{p}"))
                solver.add(sym)
                req_by.setdefault((d, p), []).append(c.name)
            for p in c.forbids:
                sym = syms.setdefault((d, p), z3.Bool(f"{d}__{p}"))
                solver.add(z3.Not(sym))
                forb_by.setdefault((d, p), []).append(c.name)

    if solver.check() != z3.sat:
        conflicts = sorted(set(req_by) & set(forb_by))
        for d, p in conflicts:
            owners = ",".join(sorted(set(req_by[(d, p)] + forb_by[(d, p)])))
            findings.append(
                SkillVerificationFinding(
                    "skill_policy_z3",
                    owners,
                    f"Z3 UNSAT policy contradiction on '{d}' for '{p}': "
                    f"required by {req_by[(d, p)]} vs forbidden by {forb_by[(d, p)]}.",
                )
            )
        if not conflicts:
            findings.append(
                SkillVerificationFinding("skill_policy_z3", "<all>", "Joint Skill policy is UNSAT.")
            )
    return findings


def prove_skill_routing_reachability(
    contracts: Sequence[SkillContract],
    routed_skills: set[str],
    failable_stages: Sequence[str] = _FAILABLE_STAGES,
    stage_routes: dict[str, tuple[str, ...]] | None = None,
) -> list[SkillVerificationFinding]:
    """Use Z3 SMT to prove every failing stage routes to a matching Skill and converges."""
    import z3  # type: ignore[import-untyped]

    findings: list[SkillVerificationFinding] = []
    by_path = {c.path: c for c in contracts}

    for sp in sorted(routed_skills):
        if sp not in by_path:
            findings.append(
                SkillVerificationFinding("skill_routing_z3", sp, f"Routes to unknown skill '{sp}'.")
            )
    for st, paths in (stage_routes or {}).items():
        for sp in paths:
            c = by_path.get(sp)
            if c is None:
                findings.append(
                    SkillVerificationFinding(
                        "skill_routing_z3", sp, f"Stage '{st}' routes to unknown skill '{sp}'."
                    )
                )
            elif st not in c.handles_stages:
                findings.append(
                    SkillVerificationFinding(
                        "skill_routing_z3",
                        c.name,
                        f"Stage '{st}' routes to '{sp}', but handles_stages omits '{st}'.",
                    )
                )
    for c in contracts:
        if not c.handles_stages:
            findings.append(
                SkillVerificationFinding(
                    "skill_routing_z3", c.name, "Empty handles_stages (unreachable orphan)."
                )
            )

    handlers: dict[str, list[str]] = {s: [] for s in failable_stages}
    for c in contracts:
        for st in c.handles_stages:
            if st in handlers:
                handlers[st].append(c.name)
    for st, hs in handlers.items():
        if not hs:
            findings.append(
                SkillVerificationFinding(
                    "skill_routing_z3", "<pipeline>", f"Dead-end pipeline stage '{st}'."
                )
            )
    if findings:
        return findings

    solver = z3.Solver()
    bits = [z3.Bool(f"fail_{st}") for st in failable_stages]
    solver.add(z3.Or(*bits))
    solver.add(
        z3.Not(
            z3.Or(
                *[
                    z3.And(bits[i], z3.BoolVal(bool(handlers[s])))
                    for i, s in enumerate(failable_stages)
                ]
            )
        )
    )
    if solver.check() != z3.unsat:
        findings.append(
            SkillVerificationFinding(
                "skill_routing_z3", "<pipeline>", "Z3 found non-converging failing state."
            )
        )
    return findings


def _load_cli_parsers(repo_root: Path) -> dict[str, argparse.ArgumentParser]:
    parsers: dict[str, argparse.ArgumentParser] = {}
    try:
        cli_mod = importlib.import_module("kCuteDSL.cli")
        if hasattr(cli_mod, "get_subcommand_parsers"):
            parsers.update(cli_mod.get_subcommand_parsers())
    except Exception:
        pass
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        for name, target in (
            tomllib.loads(pyproject.read_text(encoding="utf-8"))
            .get("project", {})
            .get("scripts", {})
            .items()
        ):
            try:
                mod = importlib.import_module(target.partition(":")[0])
                if hasattr(mod, "build_parser"):
                    parsers[name] = mod.build_parser()
            except Exception:
                continue
    return parsers


def verify_skill_executable_blocks(
    skill_paths: Sequence[Path],
    repo_root: Path,
) -> list[SkillVerificationFinding]:
    """Verify every Python snippet and CLI command inside ``SKILL.md`` files."""
    findings: list[SkillVerificationFinding] = []
    parsers = _load_cli_parsers(repo_root)

    for sp in skill_paths:
        try:
            rel = sp.relative_to(repo_root).as_posix()
        except ValueError:
            rel = str(sp)
        for idx, m in enumerate(_FENCE_RE.finditer(sp.read_text(encoding="utf-8")), start=1):
            lang, body = m.group(1), textwrap.dedent(m.group(2))
            if lang == "python":
                try:
                    ast.parse(body, filename=f"{rel}#block{idx}")
                except SyntaxError as exc:
                    findings.append(
                        SkillVerificationFinding(
                            "skill_exec_python", rel, f"Block #{idx} SyntaxError: {exc.msg}"
                        )
                    )
                    continue
                for d in lint_source(body, f"{rel}#block{idx}"):
                    if d.code in {"KC302", "KC303"}:
                        findings.append(
                            SkillVerificationFinding(
                                "skill_exec_python",
                                rel,
                                f"Block #{idx} violates {d.code}: {d.message}",
                            )
                        )
                for d in audit_source(body, f"{rel}#block{idx}"):
                    if d.code == "KA202":
                        findings.append(
                            SkillVerificationFinding(
                                "skill_exec_python",
                                rel,
                                f"Block #{idx} violates KA202: {d.message}",
                            )
                        )
            else:
                for raw in body.splitlines():
                    line = raw.split("#", 1)[0].strip()
                    if not line:
                        continue
                    try:
                        toks = shlex.split(line)
                    except ValueError:
                        continue
                    if toks[:2] == ["uv", "run"]:
                        toks = toks[2:]
                    if toks and toks[0] == "--no-sync":
                        toks = toks[1:]
                    if not toks:
                        continue
                    if toks[0] == "kcutedsl" and len(toks) >= 2:
                        key, rest = f"kcutedsl {toks[1]}", toks[2:]
                    elif toks[0].startswith("kcutedsl-"):
                        key, rest = toks[0], toks[1:]
                    else:
                        continue
                    parser = parsers.get(key)
                    if parser is None:
                        findings.append(
                            SkillVerificationFinding(
                                "skill_exec_cli", rel, f"Block #{idx} unknown CLI '{key}'."
                            )
                        )
                        continue
                    valid = {opt for act in parser._actions for opt in act.option_strings}
                    for tok in rest:
                        if tok.startswith("-") and (flag := tok.split("=", 1)[0]) not in valid:
                            findings.append(
                                SkillVerificationFinding(
                                    "skill_exec_cli",
                                    rel,
                                    f"Block #{idx} unknown flag '{flag}' for '{key}'.",
                                )
                            )
    return findings


def verify_all_skills(repo_root: Path) -> list[SkillVerificationFinding]:
    """Run all 3 formal Skill verifiers (Z3 policy, Z3 routing, executable blocks)."""
    skill_paths = sorted((repo_root / "skills").glob("kcutedsl-*/SKILL.md"))
    findings: list[SkillVerificationFinding] = []
    contracts: list[SkillContract] = []
    for sp in skill_paths:
        try:
            contracts.append(parse_skill_contract(sp, repo_root=repo_root))
        except ValueError as exc:
            findings.append(SkillVerificationFinding("skill_contract", str(sp), str(exc)))
    if contracts:
        findings.extend(prove_skill_policy_consistency(contracts))
        pf = repo_root / "src/kCuteDSL/pipeline.py"
        routed = (
            set(_SKILL_PATH_RE.findall(pf.read_text(encoding="utf-8"))) if pf.is_file() else set()
        )
        findings.extend(
            prove_skill_routing_reachability(
                contracts, routed, stage_routes=_CANONICAL_STAGE_ROUTES
            )
        )
    findings.extend(verify_skill_executable_blocks(skill_paths, repo_root))
    return findings
