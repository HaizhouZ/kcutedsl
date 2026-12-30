"""Tests for Rust ``ast-grep`` declarative CuTe DSL rules (``sgconfig.yml`` + ``rules/``)."""

from __future__ import annotations

from pathlib import Path

from kCuteDSL.linter.ast_grep import run_ast_grep, run_ast_grep_source

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ast_grep_passes_cleanly_on_repo_src_and_examples() -> None:
    """Declarative Rust ast-grep rules must report 0 violations on src/ and examples/."""
    diags = run_ast_grep([REPO_ROOT / "src", REPO_ROOT / "examples"])
    assert diags == []


def test_ast_grep_catches_all_declarative_cutedsl_and_audit_rules() -> None:
    """Verify ast-grep catches KC103, KC302, KC303, KC401, KC504, KC506, KA104, KA202."""
    bad_src = """
from __future__ import annotations
from typing import Any, cast

@host_contract
@cute.kernel
def bad_kernel(x: cute.Tensor, v: GMemRead[Any]) -> None:
    for i in range(10):
        eval("1")

@cute.jit
def launch(stream: Any) -> None:
    cute.compile(bad_kernel)
    stream.synchronize()

def bad_test() -> None:
    _ = cast(int, "x")
    pytest.skip("bypass")
    try:
        import nonexistent_gpu_lib
    except ImportError:
        pass

class NonLaunchHotPath:
    def eval_and_linearize(self, x: Any) -> Any:
        return x.detach().cpu().numpy()
"""
    codes = {d.code for d in run_ast_grep_source(bad_src)}
    assert {
        "KC103",
        "KC302",
        "KC303",
        "KC401",
        "KC504",
        "KC506",
        "KA104",
        "KA105",
        "KA202",
        "KA405",
    } <= codes


def test_security_loopholes_closed(tmp_path: Path) -> None:
    """Regression tests: ast-grep fail-closed, KA404 warning/exclude, KC203 overwrite leak."""
    import pytest

    from kCuteDSL.audit.auditor import audit_sealed_modules
    from kCuteDSL.linter.analyzer import lint_source

    # 1. ast-grep fails closed on missing/broken config
    with pytest.raises(RuntimeError, match="not found"):
        run_ast_grep([tmp_path], config_path=tmp_path / "missing.yml")

    # 2. KA404 closed-world whitelist blocks warning, pyright.exclude/ignore & kcutedsl.exclude
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pyright]\ntypeCheckingMode = "strict"\nreportPrivateUsage = "warning"\n'
        'exclude = ["src/my_op"]\nignore = ["src/my_op"]\n[tool.kcutedsl]\nstrict_ci = true\n'
        'enforced_modules = ["src/my_op"]\nexclude = ["src/my_op/**"]\n',
        encoding="utf-8",
    )
    diags = audit_sealed_modules([], strict_ci=True, base_dir=tmp_path)
    ka404_msgs = [d.message for d in diags if d.code == "KA404"]
    assert any("reportPrivateUsage" in m for m in ka404_msgs)
    assert any("exclude" in m for m in ka404_msgs)
    assert any("ignore" in m for m in ka404_msgs)
    assert any("[tool.kcutedsl].exclude" in m for m in ka404_msgs)

    # 2b. KA402 closed-world import whitelist blocks arbitrary unapproved packages (e.g. warp/jax)
    sealed = tmp_path / "src" / "my_op"
    sealed.mkdir(parents=True)
    (sealed / "kernel.py").write_text("import warp\nimport subprocess\n", encoding="utf-8")
    imp_diags = audit_sealed_modules([sealed], strict_ci=True, base_dir=tmp_path)
    ka402_msgs = [d.message for d in imp_diags if d.code == "KA402"]
    assert any("warp" in m for m in ka402_msgs)
    assert any("subprocess" in m for m in ka402_msgs)

    # 3. KC203 catches overwriting an unconsumed LinearResource
    overwrite_src = """
def leak_overwrite(pipe: SmemPipeline) -> None:
    p = pipe.produce()
    p = pipe.produce()
    p.commit()
"""
    assert any(d.code == "KC203" and "overwritten" in d.message for d in lint_source(overwrite_src))
