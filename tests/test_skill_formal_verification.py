"""Formal verification tests for Agent Skills (Z3 policy, Z3 routing, executable blocks)."""

from __future__ import annotations

from pathlib import Path

from kCuteDSL.verification import (
    SkillContract,
    prove_skill_policy_consistency,
    prove_skill_routing_reachability,
    verify_all_skills,
    verify_skill_executable_blocks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_skills_pass_formal_z3_and_executable_verification() -> None:
    """All 5 repository SKILL.md files must pass Z3 policy, Z3 routing & executable checks."""
    findings = verify_all_skills(REPO_ROOT)
    assert findings == [], f"Skill formal verification failed: {findings}"


def test_z3_catches_cross_skill_policy_contradiction() -> None:
    """Z3 must detect UNSAT when Skill A requires what Skill B forbids on the same domain."""
    skill_a = SkillContract(
        name="skill-a",
        path="skills/skill-a/SKILL.md",
        applies_to=("device_kernel",),
        handles_stages=("ownership_lint",),
        requires=("runtime_dbc_decorators",),
        forbids=(),
    )
    skill_b = SkillContract(
        name="skill-b",
        path="skills/skill-b/SKILL.md",
        applies_to=("device_kernel",),
        handles_stages=("audit",),
        requires=(),
        forbids=("runtime_dbc_decorators",),
    )
    findings = prove_skill_policy_consistency([skill_a, skill_b])
    assert len(findings) >= 1
    assert any("UNSAT" in f.message and "runtime_dbc_decorators" in f.message for f in findings)


def test_z3_catches_dead_end_stage_and_orphan_skill() -> None:
    """Z3 routing verifier must reject uncovered pipeline stages and orphan skills."""
    orphan = SkillContract(
        name="orphan-skill",
        path="skills/orphan/SKILL.md",
        applies_to=("host_spec",),
        handles_stages=(),
        requires=("strict_types",),
        forbids=(),
    )
    findings = prove_skill_routing_reachability(
        [orphan],
        routed_skills={"skills/missing/SKILL.md"},
        failable_stages=("ownership_lint", "audit"),
    )
    msgs = "\n".join(f.message for f in findings)
    assert "unknown skill" in msgs
    assert "unreachable orphan" in msgs
    assert "Dead-end pipeline stage 'ownership_lint'" in msgs


def test_executable_skill_verifier_catches_bad_cli_flag_and_syntax_error(tmp_path: Path) -> None:
    """Executable skill verifier must reject broken Python blocks and hallucinated CLI flags."""
    bad_skill = tmp_path / "SKILL.md"
    bad_skill.write_text(
        "---\n"
        "name: bad-skill\n"
        "description: test\n"
        "---\n"
        "\n"
        "```python\n"
        "def broken(:\n"
        "    pass\n"
        "```\n"
        "\n"
        "```bash\n"
        "uv run kcutedsl check --nonexistent-magic-flag\n"
        "```\n",
        encoding="utf-8",
    )
    findings = verify_skill_executable_blocks([bad_skill], repo_root=REPO_ROOT)
    msgs = "\n".join(f.message for f in findings)
    assert "SyntaxError" in msgs
    assert "--nonexistent-magic-flag" in msgs
