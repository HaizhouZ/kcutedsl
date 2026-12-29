"""Automated framework completeness & end-to-end downstream bootstrap verification."""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from kCuteDSL.audit import audit_paths
from kCuteDSL.linter import lint_paths
from kCuteDSL.pipeline import run_pipeline
from kCuteDSL.scaffold import scaffold_operator
from kCuteDSL.verification import verify_framework_completeness

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_automated_framework_completeness_gate_passes() -> None:
    """Machine-check rule parity, skill parity, trait parity, CLIs, hygiene, and 18 Z3 proofs."""
    report = verify_framework_completeness(REPO_ROOT)
    assert report.ok, f"Framework completeness violations: {report.findings}"
    assert len(report.emitted_kc_rules) >= 14
    assert len(report.emitted_ka_rules) >= 12
    assert report.skill_count == 5
    assert report.cli_count == 1
    assert report.z3_theorem_count == 18


def test_end_to_end_downstream_install_scaffold_and_gate(tmp_path: Path) -> None:
    """Install skills/templates/CI into a fresh repo, scaffold ops, and pass lint/audit/run."""
    installer = REPO_ROOT / "scripts" / "install-skills.sh"
    proc = subprocess.run(
        ["bash", str(installer), str(tmp_path), "--all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"install-skills.sh failed: {proc.stderr}\n{proc.stdout}"

    # Verify installed governance artifacts
    assert (tmp_path / "AGENTS.md").is_file()
    ci_file = tmp_path / ".github" / "workflows" / "kcutedsl-ci.yml"
    assert ci_file.is_file()
    ci_doc = yaml.safe_load(ci_file.read_text(encoding="utf-8"))
    assert "kcutedsl-gate" in ci_doc["jobs"]
    assert len(list((tmp_path / "skills").glob("kcutedsl-*/SKILL.md"))) == 5

    # Scaffold both a canonical 4-layer operator (+ model) and a compact @lightweight_kernel
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    created_full = scaffold_operator(
        "vec_scale",
        dest_dir=src_dir,
        tests_dir=tests_dir,
        with_model=True,
    )
    created_lite = scaffold_operator(
        "zero_fill",
        dest_dir=src_dir,
        tests_dir=tests_dir,
        lightweight=True,
    )
    assert len(created_full) == 7  # __init__, spec, workspace, components, model, kernel, test
    assert len(created_lite) == 2  # zero_fill.py, test_zero_fill.py

    # Run static lint, anti-cheating audit, and KVerus-style pipeline on the synthetic repo
    lint_diags = lint_paths([src_dir])
    assert lint_diags == [], f"Scaffolded ops failed kcutedsl-lint: {lint_diags}"

    audit_diags = audit_paths([src_dir, tests_dir])
    assert audit_diags == [], f"Scaffolded ops failed kcutedsl-audit: {audit_diags}"

    report = run_pipeline(
        [str(src_dir), str(tests_dir)],
        skip_typecheck=True,
        skip_pytest=True,
    )
    # Verify index, ownership_lint, symbolic (CrossHair on vec_scale/model.py), and audit pass
    by_stage = {st.stage: st for st in report.stages}
    assert by_stage["index"].ok
    assert by_stage["ownership_lint"].ok
    assert by_stage["symbolic"].ok, f"Scaffolded model failed CrossHair: {by_stage['symbolic']}"
    assert by_stage["audit"].ok
