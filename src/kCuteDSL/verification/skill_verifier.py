"""Verification of Agent Skills (``SKILL.md``): contracts, routing, CLI flags & Python blocks."""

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
    """Parsed contract from a ``SKILL.md`` YAML frontmatter."""

    name: str
    path: str
    applies_to: tuple[str, ...]
    handles_stages: tuple[str, ...]
    requires: tuple[str, ...]
    forbids: tuple[str, ...]


@dataclass(frozen=True)
class SkillVerificationFinding:
    """Single skill verification failure."""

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
    """Verify no domain has a property simultaneously required and forbidden across skills."""
    findings: list[SkillVerificationFinding] = []
    domains = sorted({d for c in contracts for d in c.applies_to})
    for dom in domains:
        active = [c for c in contracts if dom in c.applies_to]
        reqs = {p for c in active for p in c.requires}
        forbs = {p for c in active for p in c.forbids}
        for conflict in sorted(reqs & forbs):
            findings.append(
                SkillVerificationFinding(
                    "skill_policy",
                    dom,
                    f"UNSAT policy contradiction on domain '{dom}' for property '{conflict}'.",
                )
            )
    return findings


def prove_skill_routing_reachability(
    contracts: Sequence[SkillContract],
    *,
    routed_skills: set[str],
    failable_stages: Sequence[str] = _FAILABLE_STAGES,
    stage_routes: dict[str, tuple[str, ...]] | None = None,
) -> list[SkillVerificationFinding]:
    """Verify every failable stage routes to a known skill and no skill is an unreachable orphan."""
    findings: list[SkillVerificationFinding] = []
    known = {c.path for c in contracts}
    routes = stage_routes or _CANONICAL_STAGE_ROUTES
    for r in sorted(routed_skills - known):
        findings.append(
            SkillVerificationFinding("skill_routing", r, f"Pipeline routes to unknown skill '{r}'.")
        )
    for c in contracts:
        if not c.handles_stages or c.path not in routed_skills:
            findings.append(
                SkillVerificationFinding(
                    "skill_routing",
                    c.path,
                    f"Skill '{c.name}' is an unreachable orphan (not routed by pipeline).",
                )
            )
    for stage in failable_stages:
        covered = any(
            c.path in routed_skills
            and stage in c.handles_stages
            and c.path in routes.get(stage, ())
            for c in contracts
        )
        if not covered:
            findings.append(
                SkillVerificationFinding(
                    "skill_routing",
                    stage,
                    f"Dead-end pipeline stage '{stage}': no routed skill handles it.",
                )
            )
    return findings


def _load_cli_parsers(repo_root: Path) -> dict[str, argparse.ArgumentParser]:
    scripts = (
        tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        .get("project", {})
        .get("scripts", {})
    )
    parsers: dict[str, argparse.ArgumentParser] = {}
    for name, target in scripts.items():
        mod = importlib.import_module(target.partition(":")[0])
        bp: Any = getattr(mod, "build_parser", None)
        if callable(bp):
            p = bp()
            if isinstance(p, argparse.ArgumentParser):
                parsers[name] = p
        sub: Any = getattr(mod, "get_subcommand_parsers", None)
        if callable(sub):
            sub_map = sub()
            if isinstance(sub_map, dict):
                parsers.update(sub_map)
    return parsers


def verify_skill_executable_blocks(
    skill_paths: Sequence[Path], *, repo_root: Path
) -> list[SkillVerificationFinding]:
    """Validate Python code blocks and bash ``kcutedsl`` CLI flags inside ``SKILL.md`` files."""
    findings: list[SkillVerificationFinding] = []
    parsers = _load_cli_parsers(repo_root)
    for sp in skill_paths:
        rel = sp.relative_to(repo_root).as_posix() if sp.is_relative_to(repo_root) else str(sp)
        text = sp.read_text(encoding="utf-8")
        for idx, (lang, raw_code) in enumerate(_FENCE_RE.findall(text), start=1):
            code = textwrap.dedent(raw_code).strip()
            if lang == "python":
                try:
                    ast.parse(code, filename=f"{rel}#block{idx}")
                except SyntaxError as exc:
                    findings.append(
                        SkillVerificationFinding(
                            "skill_python", rel, f"Block #{idx} SyntaxError: {exc.msg}"
                        )
                    )
                    continue
                for d in [
                    *lint_source(code, f"{rel}#block{idx}"),
                    *audit_source(code, f"{rel}#block{idx}"),
                ]:
                    findings.append(
                        SkillVerificationFinding(
                            "skill_python", rel, f"Block #{idx} [{d.code}] {d.message}"
                        )
                    )
            elif lang == "bash":
                for line in code.splitlines():
                    cleaned = line.split("#", 1)[0].strip()
                    if not cleaned:
                        continue
                    try:
                        toks = shlex.split(cleaned)
                    except ValueError:
                        continue
                    while toks[:2] == ["uv", "run"] or (toks and toks[0] == "--no-sync"):
                        toks = toks[2:] if toks[:2] == ["uv", "run"] else toks[1:]
                    if not toks:
                        continue
                    cmd_key = (
                        f"{toks[0]} {toks[1]}"
                        if len(toks) >= 2 and f"{toks[0]} {toks[1]}" in parsers
                        else toks[0]
                    )
                    if cmd_key not in parsers:
                        continue
                    flags = [
                        t.split("=", 1)[0]
                        for t in toks[len(cmd_key.split()) :]
                        if t.startswith("-")
                    ]
                    known_opts = {
                        opt for act in parsers[cmd_key]._actions for opt in act.option_strings
                    }
                    for fl in flags:
                        if fl not in known_opts:
                            findings.append(
                                SkillVerificationFinding(
                                    "skill_cli", rel, f"Unknown CLI flag '{fl}' for '{cmd_key}'."
                                )
                            )
    return findings


def verify_all_skills(repo_root: Path) -> list[SkillVerificationFinding]:
    """Run contract, routing, CLI flag, and Python block checks on all repo ``SKILL.md`` files."""
    skill_paths = sorted((repo_root / "skills").glob("kcutedsl-*/SKILL.md"))
    contracts: list[SkillContract] = []
    findings: list[SkillVerificationFinding] = []
    for sp in skill_paths:
        try:
            contracts.append(parse_skill_contract(sp, repo_root))
        except ValueError as exc:
            findings.append(SkillVerificationFinding("skill_frontmatter", str(sp), str(exc)))
    if findings:
        return findings
    pipe_text = (repo_root / "src/kCuteDSL/pipeline.py").read_text(encoding="utf-8")
    routed = set(_SKILL_PATH_RE.findall(pipe_text))
    findings.extend(prove_skill_policy_consistency(contracts))
    findings.extend(prove_skill_routing_reachability(contracts, routed_skills=routed))
    findings.extend(verify_skill_executable_blocks(skill_paths, repo_root=repo_root))
    return findings
