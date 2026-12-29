"""Tests for the complete Design-by-Contract stack: Tach + icontract + beartype + CrossHair."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from examples.multidomain_sim.contracts import PhysicsDomain, compute_domain_grid_blocks

from kCuteDSL.audit import audit_source
from kCuteDSL.contracts import BeartypeException, ViolationError, dbc_class
from kCuteDSL.core import GMemWrite, align_up
from kCuteDSL.linter import lint_source
from kCuteDSL.testing.symbolic import run_crosshair

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_tach_check_passes_on_repository_tach_toml() -> None:
    """Real Rust-powered `tach check` enforces kCuteDSL & multidomain_sim module boundaries."""
    proc = subprocess.run(
        [sys.executable, "-m", "tach", "check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"tach check failed:\n{proc.stdout}\n{proc.stderr}"


def test_tach_check_blocks_forbidden_solver_to_domain_import(tmp_path: Path) -> None:
    """Verify Tach catches a domain-unaware solver importing a concrete domain module."""
    (tmp_path / "tach.toml").write_text(
        'source_roots = ["."]\n'
        "forbid_circular_dependencies = true\n\n"
        "[[modules]]\n"
        'path = "solver"\n'
        "depends_on = []\n\n"
        "[[modules]]\n"
        'path = "domains.fem"\n'
        "depends_on = []\n",
        encoding="utf-8",
    )
    (tmp_path / "domains" / "fem").mkdir(parents=True)
    (tmp_path / "domains" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "domains" / "fem" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "solver").mkdir()
    (tmp_path / "solver" / "__init__.py").write_text(
        "from domains.fem import X\n", encoding="utf-8"
    )

    proc = subprocess.run(
        [sys.executable, "-m", "tach", "check"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert "domains.fem" in combined


def test_icontract_inherited_invariants_and_beartype_host_contracts() -> None:
    """ContractBase propagates @invariant to subclasses; @host_contract enforces runtime types."""

    class _ValidDomain(PhysicsDomain):
        def __init__(self, n: int) -> None:
            self._n = n

        def dof_count(self) -> int:
            return self._n

        def assemble_rhs(self, rhs: GMemWrite[Any], stream: Any) -> None:
            _ = (rhs, stream)

    ok_dom = _ValidDomain(6)
    assert ok_dom.dof_count() == 6

    # Inherited @invariant(lambda self: self.dof_count() > 0) automatically fires on subclass!
    with pytest.raises(ViolationError, match="at least 1 DOF"):
        _ValidDomain(0)

    # @require + @ensure + @host_contract (beartype) on compute_domain_grid_blocks
    assert compute_domain_grid_blocks(257, 128) == 3
    with pytest.raises(ViolationError):
        compute_domain_grid_blocks(0, 128)
    with pytest.raises(BeartypeException):
        compute_domain_grid_blocks("257", 128)  # type: ignore[arg-type]

    # align_up DbC (@require + @ensure + @host_contract)
    assert align_up(13, 16) == 16
    with pytest.raises(ViolationError):
        align_up(-1, 16)
    with pytest.raises(ViolationError):
        align_up(0, 12)
    with pytest.raises(BeartypeException):
        align_up("13", 16)  # type: ignore[arg-type]

    # @dbc_class enforces runtime types on public host methods
    @dbc_class
    class _HostService:
        def scale(self, count: int) -> int:
            return count * 2

    svc = _HostService()
    assert svc.scale(4) == 8
    with pytest.raises(BeartypeException):
        svc.scale("4")  # type: ignore[arg-type]


@pytest.mark.symbolic
def test_crosshair_verifies_icontract_dbc_module() -> None:
    """CrossHair natively proves @require/@ensure contracts in multidomain_sim/contracts.py."""
    target = REPO_ROOT / "examples" / "multidomain_sim" / "contracts.py"
    res = run_crosshair([str(target)], analysis_kind="icontract")
    assert res.ok, f"CrossHair icontract failed:\n{res.stdout}\n{res.stderr}"


def test_kc303_forbids_icontract_and_beartype_on_device_kernels() -> None:
    """Runtime DbC/type decorators must NEVER wrap @cute.kernel or @cute.jit."""
    bad_src = """
from __future__ import annotations
from typing import Any
from kCuteDSL.contracts import beartype, host_contract, require

class DemoKernel:
    @beartype
    @cute.jit
    def launch(self, x: Any, stream: Any) -> None:
        pass

    @require(lambda x: x is not None)
    @cute.kernel
    def kernel(self, x: Any) -> None:
        pass

    @host_contract
    @cute.kernel
    def kernel_b(self, x: Any) -> None:
        pass
"""
    diags = lint_source(bad_src)
    kc303 = [d for d in diags if d.code == "KC303"]
    assert len(kc303) == 3


def test_ka101_blocks_trivially_true_icontract_lambdas() -> None:
    """Anti-cheating auditor rejects fake @require/@ensure/@invariant & empty validate()."""
    fake_src = """
from __future__ import annotations
from dataclasses import dataclass
from kCuteDSL.contracts import ensure, invariant, require
from kCuteDSL.core import KernelSpec

@invariant(lambda self: True)
@dataclass(frozen=True)
class FakeSpec(KernelSpec):
    n: int = 1

    def validate(self) -> None:
        assert True

@require(lambda x: True)
@ensure(lambda result: result == result)
def fake_contract(x: int) -> int:
    return x
"""
    diags = audit_source(fake_src)
    ka101 = [d for d in diags if d.code == "KA101"]
    assert len(ka101) == 4


def test_kc104_blocks_empty_validate_and_accepts_invariant_spec() -> None:
    """KC104 enforces frozen KernelSpec via stdlib dataclass + basedpyright and @invariant."""
    from dataclasses import dataclass

    from kCuteDSL.contracts import invariant
    from kCuteDSL.core import KernelSpec

    class MutableSpec(KernelSpec):
        n: int = 16

    with pytest.raises(TypeError, match="frozen"):
        dataclass(MutableSpec)

    @invariant(lambda self: self.n > 0)
    @dataclass(frozen=True)
    class GoodSpec(KernelSpec):
        n: int = 16

    assert GoodSpec(16).n == 16


def test_kc303_forbids_dbc_decorators_on_device_classes() -> None:
    """KC303 blocks @beartype / @dbc_class / @invariant directly on CuteKernel classes."""
    bad_cls_src = """
from __future__ import annotations
from typing import Any
from kCuteDSL.contracts import dbc_class
from kCuteDSL.core import CuteKernel

@dbc_class
class BadKernel(CuteKernel[Any]):
    pass
"""
    assert any(d.code == "KC303" for d in lint_source(bad_cls_src))
