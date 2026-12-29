"""Tests for sealed kCuteDSL module CI enforcement (KA401-KA404) & CODEOWNERS."""

from __future__ import annotations

import subprocess
from pathlib import Path

from kCuteDSL.audit import audit_sealed_modules
from kCuteDSL.config import KCuteConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ka401_and_ka402_block_rogue_files_classes_functions_and_gpu_backdoors(
    tmp_path: Path,
) -> None:
    """Sealed modules must reject rogue files, plain classes, free functions & raw GPU calls."""
    mod = tmp_path / "src" / "ops" / "fem"
    mod.mkdir(parents=True)
    (mod / "hack.py").write_text(
        "from __future__ import annotations\n"
        "import ctypes\n"
        "import triton\n"
        "\n"
        "class RogueHelper:\n"
        "    pass\n"
        "\n"
        "def sneak_launch(x: object) -> None:\n"
        "    cute.compile(x)\n",
        encoding="utf-8",
    )

    cfg = KCuteConfig(enforced_modules=("src/ops/fem",))
    diags = audit_sealed_modules([tmp_path / "src"], config=cfg, base_dir=tmp_path)
    codes = {d.code for d in diags}
    msgs = "\n".join(d.message for d in diags)

    assert "KA401" in codes
    assert "KA402" in codes
    assert "Non-canonical file 'hack.py'" in msgs
    assert "Rogue class 'RogueHelper'" in msgs
    assert "Free-standing function 'sneak_launch'" in msgs
    assert "triton" in msgs
    assert "ctypes" in msgs
    assert "cute.compile" in msgs


def test_ka403_blocks_escaped_gpu_kernel_outside_sealed_modules(tmp_path: Path) -> None:
    """Any @cute.kernel or CuteKernel outside enforced_modules must fail KA403."""
    sealed = tmp_path / "src" / "ops" / "fem"
    sealed.mkdir(parents=True)
    (sealed / "__init__.py").write_text("", encoding="utf-8")

    unsealed = tmp_path / "src" / "utils"
    unsealed.mkdir(parents=True)
    (unsealed / "sneaky.py").write_text(
        "from __future__ import annotations\n"
        "from kCuteDSL.core import CuteKernel\n"
        "\n"
        "class SneakyKernel(CuteKernel[object]):\n"
        "    pass\n"
        "\n"
        "@cute.kernel\n"
        "def rogue_kern() -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )

    cfg = KCuteConfig(enforced_modules=("src/ops/fem",))
    diags = audit_sealed_modules([tmp_path / "src"], config=cfg, base_dir=tmp_path)
    ka403 = [d for d in diags if d.code == "KA403"]
    assert len(ka403) == 2
    msgs = "\n".join(d.message for d in ka403)
    assert "SneakyKernel" in msgs
    assert "rogue_kern" in msgs


def test_ka404_blocks_weakened_strict_ci_config(tmp_path: Path) -> None:
    """strict_ci must reject non-strict pyright, ignore_rules, baseline, and tach cycles."""
    (tmp_path / "pyproject.toml").write_text(
        "[tool.pyright]\n"
        'typeCheckingMode = "standard"\n'
        "\n"
        "[tool.kcutedsl]\n"
        "strict_ci = true\n"
        'ignore_rules = ["KC504"]\n'
        'baseline = "legacy.json"\n',
        encoding="utf-8",
    )
    (tmp_path / "tach.toml").write_text(
        "forbid_circular_dependencies = false\nexact = false\n",
        encoding="utf-8",
    )

    diags = audit_sealed_modules([], strict_ci=True, base_dir=tmp_path)
    ka404 = [d for d in diags if d.code == "KA404"]
    msgs = "\n".join(d.message for d in ka404)
    assert len(ka404) == 6
    assert "ignore_rules" in msgs
    assert "baseline" in msgs
    assert "typeCheckingMode" in msgs
    assert "forbid_circular_dependencies" in msgs
    assert "exact = true" in msgs
    assert "enforced_modules" in msgs


def test_install_skills_all_installs_codeowners_template(tmp_path: Path) -> None:
    """install-skills.sh --all must install .github/CODEOWNERS to protect CI & configs."""
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "install-skills.sh"), str(tmp_path), "--all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    codeowners = tmp_path / ".github" / "CODEOWNERS"
    assert codeowners.is_file()
    text = codeowners.read_text(encoding="utf-8")
    assert "pyproject.toml" in text
    assert "tach.toml" in text
    assert ".github/workflows/" in text


def test_whitelist_p0_guards_block_pyright_relaxation_and_ka202_suppression(
    tmp_path: Path,
) -> None:
    """KA404 must reject non-whitelisted pyright relaxations; KA202 cannot be suppressed."""
    from kCuteDSL.audit import audit_source
    from kCuteDSL.pipeline import run_pipeline

    (tmp_path / "pyproject.toml").write_text(
        "[tool.pyright]\n"
        'typeCheckingMode = "strict"\n'
        'reportArgumentType = "none"\n'
        "\n"
        "[tool.kcutedsl]\n"
        "strict_ci = true\n",
        encoding="utf-8",
    )
    diags = audit_sealed_modules([], strict_ci=True, base_dir=tmp_path)
    assert any(d.code == "KA404" and "reportArgumentType" in d.message for d in diags)

    # KA202 is NOT in the whitelist of suppressible audit rules
    suppressed_hack = (
        "from typing import cast\n"
        "x = cast(int, 'bad')  # kcutedsl: ignore=KA202 reason=\"try to bypass cast audit\"\n"
    )
    assert any(d.code == "KA202" for d in audit_source(suppressed_hack, "<hack.py>"))

    # --strict-ci must reject --changed incremental mode
    report = run_pipeline(
        [str(tmp_path)],
        pytest_targets=[str(tmp_path)],
        strict_ci=True,
        changed_only=True,
    )
    assert not report.overall_ok
    audit_stage = next(s for s in report.stages if s.stage == "audit")
    assert not audit_stage.ok
    assert any(d["code"] == "KA404" for d in audit_stage.details)


def test_private_procedural_blocked_and_common_kernel_allowed(tmp_path: Path) -> None:
    """KA401 blocks private _* defs/classes; @common_kernel permits shared GPU kernels."""
    from kCuteDSL.linter import lint_source

    sealed = tmp_path / "src" / "ops" / "shared"
    sealed.mkdir(parents=True)
    (sealed / "common.py").write_text(
        "from __future__ import annotations\n"
        "from kCuteDSL.core import GMemRead, GMemWrite, common_kernel\n"
        "from kCuteDSL.dsl import cute\n"
        "from kCuteDSL.types import F32\n"
        "\n"
        "def _private_procedural(x: int) -> int:\n"
        "    return x + 1\n"
        "\n"
        "class _PrivateHelper:\n"
        "    pass\n"
        "\n"
        "@common_kernel\n"
        "def fake_common_plain(x: int) -> int:\n"
        "    return x\n"
        "\n"
        "@common_kernel\n"
        "@cute.kernel\n"
        "def shared_copy(src: GMemRead[F32], dst: GMemWrite[F32]) -> None:\n"
        "    dst.store(src.load(0), 0)\n",
        encoding="utf-8",
    )

    cfg = KCuteConfig(enforced_modules=("src/ops/shared",))
    diags = audit_sealed_modules([sealed], config=cfg, base_dir=tmp_path)
    ka401_msgs = [d.message for d in diags if d.code == "KA401"]
    assert any("_private_procedural" in m for m in ka401_msgs)
    assert any("_PrivateHelper" in m for m in ka401_msgs)
    assert any("fake_common_plain" in m for m in ka401_msgs)
    assert not any("shared_copy" in m for m in ka401_msgs)

    # KC501 allows @common_kernel + @cute.kernel, while still enforcing KC103 (no raw cute.Tensor)
    good_common = (
        "@common_kernel\n"
        "@cute.kernel\n"
        "def shared_copy(src: GMemRead[F32], dst: GMemWrite[F32]) -> None:\n"
        "    dst.store(src.load(0), 0)\n"
    )
    assert lint_source(good_common) == []

    bad_common_raw = (
        "@common_kernel\n@cute.kernel\ndef bad_copy(src: cute.Tensor) -> None:\n    _ = src\n"
    )
    assert "KC103" in [d.code for d in lint_source(bad_common_raw)]


def test_zero_fallback_and_untested_kernel_caught(tmp_path: Path) -> None:
    """KA402 catches try/except fallback in sealed module; KA301 catches untested kernel."""
    from kCuteDSL.audit import audit_paths

    sealed = tmp_path / "src" / "ops" / "demo"
    sealed.mkdir(parents=True)
    (sealed / "spec.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from kCuteDSL.core import KernelSpec\n"
        "@dataclass(frozen=True)\n"
        "class DemoSpec(KernelSpec):\n"
        "    n: int = 1\n",
        encoding="utf-8",
    )
    (sealed / "kernel.py").write_text(
        "from __future__ import annotations\n"
        "from kCuteDSL.core import CuteKernel\n"
        "try:\n"
        "    from kCuteDSL.dsl import cute\n"
        "except ImportError:\n"
        "    cute = None\n"
        "class UntestedDemoKernel(CuteKernel[DemoSpec]):\n"
        "    def aot_signature(self) -> object:\n"
        "        return None\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_other.py").write_text(
        "def test_noop() -> None:\n    assert 1 == 1\n", encoding="utf-8"
    )

    cfg = KCuteConfig(enforced_modules=("src/ops/demo",))
    sealed_diags = audit_sealed_modules([sealed], config=cfg, base_dir=tmp_path)
    assert any(d.code == "KA402" and "Try" in d.message for d in sealed_diags)

    # General grammar whitelist also blocks lazy imports, global, del, top-level exec, async
    (sealed / "common.py").write_text(
        "from __future__ import annotations\n"
        "print('top-level side effect')\n"
        "async def rogue_async() -> None:\n"
        "    global X\n",
        encoding="utf-8",
    )
    gen_diags = audit_sealed_modules([sealed], config=cfg, base_dir=tmp_path)
    gen_msgs = "\n".join(d.message for d in gen_diags if d.code == "KA402")
    assert "Expr" in gen_msgs
    assert "AsyncFunctionDef" in gen_msgs

    comp_diags = audit_paths([sealed, tests_dir], check_completeness=True, base_dir=tmp_path)
    assert any(
        d.code == "KA301" and "UntestedDemoKernel" in d.message and "tests/" in d.message
        for d in comp_diags
    )
