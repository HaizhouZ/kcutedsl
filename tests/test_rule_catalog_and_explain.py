"""Tests for single-source-of-truth RULE_CATALOG and ``kcutedsl explain`` CLI."""

from __future__ import annotations

import json
from pathlib import Path

from _pytest.capture import CaptureFixture

from kCuteDSL.cli import main as cli_main
from kCuteDSL.rules import RULE_CATALOG, get_rule
from kCuteDSL.verification.completeness import extract_emitted_rule_codes

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rule_catalog_matches_all_ast_emitted_rules_1_to_1() -> None:
    """Every emitted KC*/KA* rule is in RULE_CATALOG; offloaded rules declare their enforcer."""
    kc, ka = extract_emitted_rule_codes(REPO_ROOT)
    emitted = kc | ka
    declared_emitted = {
        code
        for code, spec in RULE_CATALOG.items()
        if spec.enforcer not in {"basedpyright", "__init_subclass__"}
    }
    assert declared_emitted == emitted
    for code, spec in RULE_CATALOG.items():
        assert spec.code == code
        assert spec.summary
        assert spec.fix
        assert spec.enforcer in {
            "ownership",
            "ast-grep",
            "basedpyright",
            "__init_subclass__",
            "auditor",
        }
        assert (REPO_ROOT / spec.skill).is_file()


def test_kcutedsl_explain_cli_text_json_and_unknown_code(capsys: CaptureFixture[str]) -> None:
    """Verify `kcutedsl explain` outputs text/JSON recipes and rejects unknown codes."""
    assert get_rule("kc203") is not None

    rc = cli_main(["explain", "KC203", "KA401", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert [entry["code"] for entry in payload] == ["KC203", "KA401"]

    rc_bad = cli_main(["explain", "KC999"])
    assert rc_bad == 1
    assert "KC999" in capsys.readouterr().out


def test_diagnostic_to_dict_inlines_rule_catalog_skill_and_fix() -> None:
    """Every Diagnostic.to_dict() automatically attaches skill & fallback fix from RULE_CATALOG."""
    from kCuteDSL.linter.models import Diagnostic

    d = Diagnostic(code="KC203", message="leaked handle", path="a.py", line=1, col=1)
    payload = d.to_dict()
    assert payload["skill"] == "skills/kcutedsl-authoring/SKILL.md"
    assert payload["hint"] == RULE_CATALOG["KC203"].fix


def test_kcutedsl_aot_emit_cmake_preserves_mtime(tmp_path: Path) -> None:
    """`kcutedsl aot --dry-run --emit-cmake` generates CMake targets and preserves mtime."""
    cmake_out = tmp_path / "kcutedsl_aot.cmake"
    rc = cli_main(["aot", "examples.vec_add.kernel", "--dry-run", "--emit-cmake", str(cmake_out)])
    assert rc == 0
    assert cmake_out.is_file()
    content = cmake_out.read_text(encoding="utf-8")
    assert "add_library(kcutedsl_aot_kernels INTERFACE)" in content
    assert "KCUTEDSL_AOT_OBJECTS" in content
    mtime1 = cmake_out.stat().st_mtime_ns
    rc2 = cli_main(["aot", "examples.vec_add.kernel", "--dry-run", "--emit-cmake", str(cmake_out)])
    assert rc2 == 0
    assert cmake_out.stat().st_mtime_ns == mtime1


def test_pipeline_first_error_and_register(tmp_path: Path) -> None:
    """Verify PipelineReport.first_error/next_command and new-op --register."""
    from kCuteDSL.pipeline import StageReport, finalize_report
    from kCuteDSL.scaffold import register_enforced_module

    failing = StageReport(
        "ownership_lint",
        False,
        "1 diagnostic(s) found.",
        "skills/kcutedsl-authoring/SKILL.md",
        [{"code": "KC203", "path": "a.py", "line": 7, "message": "leaked"}],
    )
    report = finalize_report(["examples/vec_add"], {"files": 1, "symbolic_contracts": 0}, [failing])
    assert report.first_error is not None
    assert report.first_error["code"] == "KC203"
    assert report.next_command == "uv run kcutedsl explain KC203"

    pp = tmp_path / "pyproject.toml"
    pp.write_text('[tool.kcutedsl]\nenforced_modules = [\n    "examples/vec_add",\n]\n', "utf-8")
    assert register_enforced_module(Path("examples/new_op"), pp) is True
    assert register_enforced_module(Path("examples/new_op"), pp) is False
    assert '"examples/new_op"' in pp.read_text("utf-8")
