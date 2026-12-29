"""Tests for KVerus-inspired MetadataGraph, Anti-Cheating Auditor, kcutedsl-run & install-skills."""

from __future__ import annotations

import subprocess
from pathlib import Path

from kCuteDSL.audit import audit_paths, audit_source
from kCuteDSL.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent


def _audit_codes(src: str) -> list[str]:
    return [d.code for d in audit_source(src)]


def test_ka101_catches_weak_or_trivial_symbolic_contracts() -> None:
    no_leading = """
@symbolic_verified
def bad_no_leading(n: int) -> None:
    if n <= 0:
        return
    assert n > 0
"""
    assert "KA101" in _audit_codes(no_leading)

    tautology = """
@symbolic_verified
def bad_tautology(n: int) -> None:
    assert n > 0
    assert True
    assert n == n
"""
    assert _audit_codes(tautology).count("KA101") == 2


def test_ka102_ka103_ka104_catch_test_gaming() -> None:
    bad_tests = """
@pytest.mark.skip(reason="flaky")
@settings(max_examples=2, suppress_health_check=[HealthCheck.too_slow])
def test_cheating():
    assert_kernel_matches_ref(k, ref, [x], atol=0.5, rtol=0.2)
    pytest.skip("nope")
"""
    codes = _audit_codes(bad_tests)
    assert codes.count("KA102") == 2
    assert codes.count("KA103") == 2
    assert codes.count("KA104") == 2


def test_ka201_and_ka202_catch_filler_reasons_and_bare_ignores() -> None:
    bad = """
x = 1  # kcutedsl: ignore=KC101 reason="ok"
y = 2  # noqa
z = 3  # type: ignore
"""
    codes = _audit_codes(bad)
    assert "KA201" in codes
    assert codes.count("KA202") == 2

    good = """
x = 1  # kcutedsl: ignore=KC101 reason="internal view-to-view CuTe bridge"
y = 2  # noqa: E501
z = 3  # type: ignore[attr-defined]
"""
    assert _audit_codes(good) == []


def test_ka301_catches_incomplete_4_layer_operator(tmp_path: Path) -> None:
    op_dir = tmp_path / "incomplete_op"
    op_dir.mkdir()
    (op_dir / "kernel.py").write_text(
        """
class OrphanKernel(CuteKernel[MissingSpec]):
    def build_index_model(self):
        return MissingModel()
""",
        encoding="utf-8",
    )
    diags = audit_paths([op_dir], check_completeness=True)
    codes = [d.code for d in diags]
    # Missing KernelSpec and missing aot_signature (IndexModel & CrossHair are opt-in for business)
    assert codes.count("KA301") == 2


def test_repo_self_audit_is_clean() -> None:
    assert audit_paths(["src", "examples", "tests"], check_completeness=True) == []


def test_kcutedsl_run_pipeline_routes_failures_to_skills(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_op"
    bad_dir.mkdir()
    (bad_dir / "kernel.py").write_text(
        """from __future__ import annotations

from typing import Any


@aot_kernel("bad")
class BadKernel(CuteKernel[BadSpec]):
    @classmethod
    def default_spec(cls) -> Any:
        return None

    @cute.jit
    def launch(self, x: Any, stream: Any) -> None:
        torch.cuda.synchronize()
""",
        encoding="utf-8",
    )
    report = run_pipeline(
        [str(bad_dir)],
        skip_typecheck=True,
        skip_pytest=True,
        stop_on_fail=False,
    )
    assert report.overall_ok is False
    lint_stage = next(s for s in report.stages if s.stage == "ownership_lint")
    assert lint_stage.ok is False
    assert lint_stage.recommended_skill == "skills/kcutedsl-aot-graph/SKILL.md"


def test_install_skills_script_installs_into_target_repo(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "install-skills.sh"
    assert script.is_file()

    target_copy = tmp_path / "downstream_copy"
    proc = subprocess.run(
        ["bash", str(script), str(target_copy), "--mode", "copy", "--all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (target_copy / "AGENTS.md").is_file()
    assert (target_copy / ".github" / "workflows" / "kcutedsl-ci.yml").is_file()
    installed = sorted((target_copy / "skills").glob("kcutedsl-*/SKILL.md"))
    assert len(installed) == 5

    target_sym = tmp_path / "downstream_symlink"
    proc_sym = subprocess.run(
        ["bash", str(script), str(target_sym), "--mode", "symlink"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sym.returncode == 0, proc_sym.stderr
    assert (target_sym / "skills" / "kcutedsl-verify").is_symlink()
