"""Self-verification tests for repository CI workflows and pre-commit YAML validity.

All rule-code, skill, trait, CLI, template-hygiene, and Z3 completeness checks live in
``kCuteDSL.verification.completeness`` and ``tests/test_framework_completeness.py`` to
avoid duplicate hand-maintained registries.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ci_and_precommit_yaml_files_are_valid() -> None:
    yaml_files = [
        REPO_ROOT / ".pre-commit-config.yaml",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / ".github" / "workflows" / "gpu-ci.yml",
        REPO_ROOT / "templates" / "ci.template.yml",
    ]
    for path in yaml_files:
        assert path.is_file(), f"Missing required governance/CI file: {path}"
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"Expected YAML mapping in {path}"

    ci_doc = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "self-verify" in ci_doc["jobs"]
    assert "kcutedsl check" in ci_text or "kcutedsl-check" in ci_text
    assert "kcutedsl verify-framework" in ci_text
    assert "uv lock --check" in ci_text

    ci_tmpl_text = (REPO_ROOT / "templates" / "ci.template.yml").read_text(encoding="utf-8")
    assert "kcutedsl check" in ci_tmpl_text or "kcutedsl-check" in ci_tmpl_text
    assert "--strict-ci" in ci_tmpl_text
    assert "--strict-ci" in ci_text
    assert "**" not in ci_tmpl_text
