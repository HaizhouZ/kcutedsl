"""Precision regression tests proving zero false positives and zero false negatives."""

from __future__ import annotations

from pathlib import Path

from kCuteDSL.audit import audit_paths
from kCuteDSL.linter import lint_paths, lint_source


def _codes(src: str) -> list[str]:
    return [d.code for d in lint_source(src)]


def test_sequential_with_rebinding_same_linear_var_has_no_false_positive() -> None:
    good = """
def multi_stage(smem_ws: SmemWorkspace) -> None:
    with smem_ws.produce_stage() as prod:
        prod.store(1, 0)
    with smem_ws.produce_stage() as prod:
        prod.store(2, 0)
"""
    assert _codes(good) == []

    bad_after = """
def multi_stage(smem_ws: SmemWorkspace) -> None:
    with smem_ws.produce_stage() as prod:
        prod.store(1, 0)
    with smem_ws.produce_stage() as prod:
        prod.store(2, 0)
    prod.store(3, 0)
"""
    assert "KC203" in _codes(bad_after)


def test_if_else_branch_fork_and_join_precision() -> None:
    # Both branches consume -> no false positive in else, and no leak!
    good_both = """
def f(pipe: SmemPipeline, cond: bool) -> None:
    prod = pipe.produce()
    if cond:
        prod.store(1, 0)
        prod.commit()
    else:
        prod.store(2, 0)
        prod.commit()
"""
    assert _codes(good_both) == []

    # Consuming in both branches still blocks post-if use-after-consume!
    bad_post_if = """
def f(pipe: SmemPipeline, cond: bool) -> None:
    prod = pipe.produce()
    if cond:
        prod.commit()
    else:
        prod.commit()
    prod.store(3, 0)
"""
    assert "KC203" in _codes(bad_post_if)

    # Consuming only in `if` (missing `else`) MUST report KC203 leak!
    bad_partial_leak = """
def f(pipe: SmemPipeline, cond: bool) -> None:
    prod = pipe.produce()
    if cond:
        prod.commit()
"""
    assert "KC203" in _codes(bad_partial_leak)

    # Branch-local creation and consumption inside `if` only -> clean!
    good_local = """
def f(pipe: SmemPipeline, cond: bool) -> None:
    if cond:
        prod = pipe.produce()
        prod.commit()
"""
    assert _codes(good_local) == []


def test_cross_file_and_lhs_kc101_private_visibility(tmp_path: Path) -> None:
    (tmp_path / "caller.py").write_text(
        """from __future__ import annotations
from typing import Any

def sneak_read_write_delete(ws: Any) -> Any:
    x = ws._raw
    ws._tensor = x
    ws._ptr[0] = 1
    del ws._handle
    return x
""",
        encoding="utf-8",
    )
    diags = lint_paths([tmp_path])
    caller_kc101 = [d for d in diags if d.path.endswith("caller.py") and d.code == "KC101"]
    assert len(caller_kc101) == 4


def test_move_only_cross_statement_constructor_transfer_and_super_exemption() -> None:
    bad_double_owner = """
def wire(spec: object, dst: GMemWrite) -> None:
    op1 = OpA(spec, dst)
    op2 = OpB(spec, dst)
    _ = (op1, op2)
"""
    assert "KC201" in _codes(bad_double_owner)

    # Repeated method calls on self receiver AND super().__init__ must NOT false-positive!
    good_super = """
class DemoWorkspace(KernelWorkspace[DemoSpec]):
    def __init__(self, spec: DemoSpec, dst: GMemWrite) -> None:
        super().__init__(spec, dst)
        self._dst = dst
"""
    assert _codes(good_super) == []

    good_methods = """
def use_dst(dst: GMemWrite) -> None:
    dst.store(1.0, 0)
    dst.store(2.0, 1)
"""
    assert _codes(good_methods) == []


def test_ka302_catches_swapped_order_and_duplicate_param_wrap(tmp_path: Path) -> None:
    spec_code = """from __future__ import annotations
from dataclasses import dataclass
from kCuteDSL.core import KernelSpec

@dataclass(frozen=True)
class SwapSpec(KernelSpec):
    n: int = 16
    def validate(self) -> None:
        assert self.n > 0
"""
    # Case 1: Same counts (1 read, 1 write) but swapped order!
    dir_swap = tmp_path / "swapped"
    dir_swap.mkdir()
    (dir_swap / "spec.py").write_text(spec_code, encoding="utf-8")
    (dir_swap / "kernel.py").write_text(
        """from __future__ import annotations
from typing import Any
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite

@aot_kernel("swap")
class SwapKernel(CuteKernel[SwapSpec]):
    @classmethod
    def default_spec(cls) -> SwapSpec:
        return SwapSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="swap",
            tensors=(
                SymbolicTensorSpec("src", "float32", (16,), access="read"),
                SymbolicTensorSpec("dst", "float32", (16,), access="write"),
            ),
        )

    def launch_config(self) -> Any:
        return None

    def launch(self, mSrc: Any, mDst: Any, stream: Any) -> None:
        # Bug: wrapped mSrc as write and mDst as read (swapped!)
        g_src = GMemWrite(mSrc)
        g_dst = GMemRead(mDst)
        self.kernel(g_src, g_dst)

    def kernel(self, a: GMemWrite[Any], b: GMemRead[Any]) -> None:
        pass
""",
        encoding="utf-8",
    )
    assert "KA302" in [d.code for d in audit_paths([dir_swap], check_completeness=True)]

    # Case 2: Same counts (2 reads) but wrapped mA twice and skipped mB!
    dir_dup = tmp_path / "dup"
    dir_dup.mkdir()
    (dir_dup / "spec.py").write_text(spec_code, encoding="utf-8")
    (dir_dup / "kernel.py").write_text(
        """from __future__ import annotations
from typing import Any
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead

@aot_kernel("dup")
class DupKernel(CuteKernel[SwapSpec]):
    @classmethod
    def default_spec(cls) -> SwapSpec:
        return SwapSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="dup",
            tensors=(
                SymbolicTensorSpec("a", "float32", (16,), access="read"),
                SymbolicTensorSpec("b", "float32", (16,), access="read"),
            ),
        )

    def launch_config(self) -> Any:
        return None

    def launch(self, mA: Any, mB: Any, stream: Any) -> None:
        g_a1 = GMemRead(mA)
        g_a2 = GMemRead(mA)
        self.kernel(g_a1, g_a2)

    def kernel(self, a: GMemRead[Any], b: GMemRead[Any]) -> None:
        pass
""",
        encoding="utf-8",
    )
    assert "KA302" in [d.code for d in audit_paths([dir_dup], check_completeness=True)]
