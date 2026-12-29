"""Automated Framework Completeness & Drift-Prevention Verifier (``kcutedsl verify-framework``)."""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from kCuteDSL.linter.analyzer import BUILTIN_TYPE_TRAITS
from kCuteDSL.linter.ast_grep import run_ast_grep
from kCuteDSL.rules import RULE_CATALOG
from kCuteDSL.traits import get_traits
from kCuteDSL.verification.proofs import RUNTIME_TRAIT_CLASSES, prove_all_framework_theorems
from kCuteDSL.verification.skill_verifier import verify_all_skills

_RULE_CODE_RE = re.compile(r"^K[CA]\d{3}$")
_SKILL_PATH_RE = re.compile(r"skills/kcutedsl-[a-z0-9-]+/SKILL\.md")


@dataclass(frozen=True)
class CompletenessFinding:
    check: str
    message: str


@dataclass
class CompletenessReport:
    ok: bool
    emitted_kc_rules: list[str]
    emitted_ka_rules: list[str]
    skill_count: int
    cli_count: int
    z3_theorem_count: int
    findings: list[CompletenessFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_emitted_rule_codes(repo_root: Path) -> tuple[set[str], set[str]]:
    """Statically extract all ``KC*`` and ``KA*`` diagnostic codes emitted by linter & auditor."""
    kc_codes: set[str] = set()
    ka_codes: set[str] = set()
    for rel in (
        "src/kCuteDSL/linter/analyzer.py",
        "src/kCuteDSL/linter/models.py",
        "src/kCuteDSL/audit/auditor.py",
    ):
        path = repo_root / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            vals = (
                [node.args[0].value] if node.args and isinstance(node.args[0], ast.Constant) else []
            )
            vals.extend(
                kw.value.value
                for kw in node.keywords
                if kw.arg == "code" and isinstance(kw.value, ast.Constant)
            )
            for val in vals:
                if isinstance(val, str) and _RULE_CODE_RE.match(val) and val != "KC000":
                    (kc_codes if val.startswith("KC") else ka_codes).add(val)
    rules_yml = repo_root / "src/kCuteDSL/linter/rules/kcutedsl.yml"
    if rules_yml.is_file():
        for doc in yaml.safe_load_all(rules_yml.read_text(encoding="utf-8")):
            if isinstance(doc, dict) and isinstance(doc.get("id"), str):
                code = doc["id"].split("-", 1)[0]
                if _RULE_CODE_RE.match(code) and code != "KC000":
                    (kc_codes if code.startswith("KC") else ka_codes).add(code)
    return kc_codes, ka_codes


def verify_framework_completeness(repo_root: str | Path | None = None) -> CompletenessReport:
    """Run all automated completeness & anti-drift checks on the ``kCuteDSL`` repository."""
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
    findings: list[CompletenessFinding] = []

    def fail(check: str, msg: str) -> None:
        findings.append(CompletenessFinding(check, msg))

    # 1. Rule parity: 1:1 bijection between AST-emitted codes and RULE_CATALOG + test coverage
    kc_codes, ka_codes = extract_emitted_rule_codes(root)
    all_codes = sorted(kc_codes | ka_codes)
    agents_text = (root / "AGENTS.md").read_text(encoding="utf-8")
    template_text = (root / "templates/AGENTS.template.md").read_text(encoding="utf-8")
    skills_paths = sorted((root / "skills").glob("kcutedsl-*/SKILL.md"))
    tests_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((root / "tests").glob("test_*.py"))
    )

    for code in all_codes:
        if code not in RULE_CATALOG:
            fail("rule_parity", f"{code} missing from kCuteDSL.rules.RULE_CATALOG")
        elif not (root / RULE_CATALOG[code].skill).is_file():
            fail("rule_parity", f"RULE_CATALOG[{code}].skill '{RULE_CATALOG[code].skill}' missing")
        if code not in tests_text:
            fail("rule_parity", f"{code} has no test coverage in tests/")
    for code, spec in sorted(RULE_CATALOG.items()):
        if spec.enforcer in {"basedpyright", "__init_subclass__"}:
            if code not in tests_text:
                fail("rule_parity", f"{code} ({spec.enforcer}) has no test coverage in tests/")
        elif code not in set(all_codes):
            fail("rule_parity", f"Stale rule {code} ({spec.enforcer}) is never emitted")

    # 2. Skill frontmatter & routing parity
    for sf in skills_paths:
        rel = f"skills/{sf.parent.name}/SKILL.md"
        m = re.match(r"^---\n(.*?)\n---\n", sf.read_text(encoding="utf-8"), flags=re.DOTALL)
        meta = yaml.safe_load(m.group(1)) if m else None
        if not isinstance(meta, dict) or meta.get("name") != sf.parent.name:
            fail("skill_parity", f"Missing or invalid frontmatter in {rel}")
        if rel not in agents_text:
            fail("skill_parity", f"{rel} not routed in AGENTS.md")
        if rel not in template_text:
            fail("skill_parity", f"{rel} not routed in templates/AGENTS.template.md")
    for ref in sorted(
        set(_SKILL_PATH_RE.findall((root / "src/kCuteDSL/pipeline.py").read_text(encoding="utf-8")))
    ):
        if not (root / ref).is_file():
            fail("skill_parity", f"pipeline.py routes to missing skill '{ref}'")

    # 3. Runtime @traits vs static BUILTIN_TYPE_TRAITS 1:1 parity
    for cls in RUNTIME_TRAIT_CLASSES.values():
        rt = {t.__name__ for t in get_traits(cls)}
        st = set(BUILTIN_TYPE_TRAITS.get(cls.__name__, ()))
        if rt != st:
            fail("trait_parity", f"{cls.__name__} runtime {sorted(rt)} != static {sorted(st)}")

    # 4. CLI entrypoint parity
    scripts = (
        tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        .get("project", {})
        .get("scripts", {})
    )
    for cli_name, target in sorted(scripts.items()):
        mod_name, _, fn_name = target.partition(":")
        try:
            mod = importlib.import_module(mod_name)
            if not callable(getattr(mod, fn_name, None)):
                fail("cli_parity", f"CLI '{cli_name}' target '{target}' is not callable")
            if not callable(getattr(mod, "build_parser", None)):
                fail("cli_parity", f"CLI '{cli_name}' module '{mod_name}' lacks build_parser()")
        except Exception as exc:
            fail("cli_parity", f"CLI '{cli_name}' failed import: {exc}")

    # 5. Template hygiene
    if "**" in (root / "templates/ci.template.yml").read_text(encoding="utf-8"):
        fail("template_hygiene", "ci.template.yml contains unexpanded '**' glob")
    for marker in (
        "<Op>Storage",
        "build_index_model()",
        "<src/kernels/**/model.py>",
        "kcutedsl.arch.toml",
    ):
        if marker in template_text:
            fail(
                "template_hygiene", f"templates/AGENTS.template.md contains stale marker {marker!r}"
            )

    # 6. Tach module/interface boundaries + Rust ast-grep declarative rules
    if not (root / "tach.toml").is_file():
        fail("tach", "Missing root tach.toml boundary config")
    else:
        proc = subprocess.run(
            [sys.executable, "-m", "tach", "check", "--exact"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            fail("tach", f"tach check failed: {proc.stdout or proc.stderr}")
    if not (root / "sgconfig.yml").is_file():
        fail("ast_grep", "Missing root sgconfig.yml for Rust ast-grep rules")
    else:
        for d in run_ast_grep([root / "src", root / "examples"], config_path=root / "sgconfig.yml"):
            fail("ast_grep", f"{d.path}:{d.line} [{d.code}] {d.message}")

    # 7. Z3 formal verification theorems + 8. Formal Skill verification
    z3_results = prove_all_framework_theorems()
    for res in z3_results:
        if not res.proved:
            fail("z3_proofs", f"Z3 theorem '{res.theorem}' failed: {res.detail}")
    for sf in verify_all_skills(root):
        fail(sf.check, f"[{sf.skill}] {sf.message}")

    return CompletenessReport(
        not findings,
        sorted(kc_codes),
        sorted(ka_codes),
        len(skills_paths),
        len(scripts),
        len(z3_results),
        findings,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kcutedsl verify-framework", description="Meta-completeness verifier."
    )
    p.add_argument("--format", choices=("text", "json"), default="text")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = verify_framework_completeness()
    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"kcutedsl-verify-framework: ok={report.ok} kc_rules={len(report.emitted_kc_rules)} "
            f"ka_rules={len(report.emitted_ka_rules)} skills={report.skill_count} "
            f"clis={report.cli_count} z3_theorems={report.z3_theorem_count}"
        )
        for f in report.findings:
            print(f"  [FAIL:{f.check}] {f.message}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
