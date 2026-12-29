"""Exhaustive tests for KC501-KC508 OOP style, Workspace ownership, KernelComponent & KA302."""

from __future__ import annotations

from pathlib import Path

import pytest
from examples.tiled_copy import (
    TiledCopyIndexModel,
    TiledCopyKernel,
    TiledCopyLoader,
    TiledCopySmemWorkspace,
    TiledCopySpec,
    TiledCopyStorer,
    TiledCopyWorkspace,
)
from hypothesis import given, settings

from kCuteDSL.audit import audit_paths
from kCuteDSL.core import GMemRead, GMemWrite, KernelComponent, KernelWorkspace, SmemWorkspace
from kCuteDSL.linter import lint_file, lint_source
from kCuteDSL.testing import aligned_and_tail_sizes, run_crosshair
from kCuteDSL.traits import (
    ConceptError,
    DynamicExpr,
    LinearResource,
    MoveOnly,
    NonAssignable,
    satisfies,
)


def _codes(src: str) -> list[str]:
    return [d.code for d in lint_source(src)]


def test_kc501_no_free_cute_functions_and_canonical_names() -> None:
    """KC501 (Rust ast-grep) blocks free-standing @cute.kernel / @cute.jit functions."""
    bad_free = """
@cute.kernel
def rogue_kernel(a: GMemRead) -> None:
    pass

@cute.jit
def rogue_jit(a: object) -> None:
    pass
"""
    assert _codes(bad_free).count("KC501") == 2


def test_kc502_layer_isolation_and_kernel_contract() -> None:
    """KC502 is enforced by KernelSpec.__init_subclass__ (no custom __init__)."""
    from kCuteDSL.core import KernelSpec

    with pytest.raises(ConceptError, match="__init__"):
        type("CustomInitSpec", (KernelSpec,), {"__init__": lambda self, x: None})


def test_kc503_single_inheritance_only() -> None:
    """KC503 is enforced by __init_subclass__ on CuteKernel/KernelSpec/Workspace/Component."""
    from kCuteDSL.core import KernelSpec

    class ExtraMixin:
        pass

    with pytest.raises(ConceptError, match="single inheritance"):
        type("DiamondSpec", (KernelSpec, ExtraMixin), {})


def test_kc504_typed_methods_and_private_init_attributes() -> None:
    """KC504 (Rust ast-grep) rejects weak View[Any] and stream: Any."""
    bad = """
def launch(src: GMemRead[Any], stream: Any) -> None:
    _ = (src, stream)
"""
    assert _codes(bad).count("KC504") == 2


def test_kc505_layer_file_purity_suffixes_and_no_procedural_helpers() -> None:
    """KC505 canonical class suffixes are enforced by __init_subclass__."""
    from kCuteDSL.core import CuteKernel, IndexModel, KernelSpec

    with pytest.raises(ConceptError, match="end with 'Spec'"):
        type("BadCfg", (KernelSpec,), {})

    with pytest.raises(ConceptError, match="end with 'Kernel'"):
        type("BadOp", (CuteKernel,), {})

    with pytest.raises(ConceptError, match="end with 'IndexModel'"):
        type("BadModel", (IndexModel,), {})


def test_kc506_launch_boundary_hygiene() -> None:
    """KC506 (Rust ast-grep) blocks direct cute.compile() inside launch()."""
    bad_launch = """
@aot_kernel("demo")
class DemoKernel(CuteKernel[DemoSpec]):
    @cute.jit
    def launch(self, raw_a: object, stream: object) -> None:
        _ = cute.compile(self.kernel, raw_a)
"""
    assert "KC506" in _codes(bad_launch)


def test_kc507_kernel_component_method_data_separation() -> None:
    """KC507 is enforced at runtime by KernelComponent.__init_subclass__ auto-freeze."""
    spec = TiledCopySpec()
    src = GMemRead("fake_src_tensor", alignment_bytes=128)
    loader = TiledCopyLoader(spec, src)
    with pytest.raises(ConceptError, match="NonAssignable"):
        loader._extra = 1  # type: ignore[attr-defined]


def test_kernel_component_runtime_immutability_and_mlir_extraction() -> None:
    spec = TiledCopySpec()
    src = GMemRead("fake_src_tensor", alignment_bytes=128)
    dst = GMemWrite("fake_dst_tensor", alignment_bytes=128)

    loader = TiledCopyLoader(spec, src)
    storer = TiledCopyStorer(spec, dst)

    assert satisfies(loader, NonAssignable, DynamicExpr)
    assert isinstance(loader, KernelComponent)
    assert loader.spec == spec
    assert loader.held_refs == (src,)
    assert loader.__extract_mlir_values__() == ["fake_src_tensor"]
    assert storer.__extract_mlir_values__() == ["fake_dst_tensor"]

    with pytest.raises(ConceptError, match="NonAssignable"):
        # Intentional runtime freeze check on NonAssignable component:
        loader._src = src  # type: ignore[misc]  # kcutedsl: ignore=KC101,KC202 reason="test NonAssignable"


def test_ka302_catches_aot_capability_view_mismatch(tmp_path: Path) -> None:
    op = tmp_path / "mismatch_op"
    op.mkdir()
    (op / "spec.py").write_text(
        """from __future__ import annotations
from dataclasses import dataclass
from kCuteDSL.core import KernelSpec

@dataclass(frozen=True)
class MismatchSpec(KernelSpec):
    tile: int = 32
    def validate(self) -> None:
        assert self.tile > 0
""",
        encoding="utf-8",
    )
    (op / "model.py").write_text(
        """from __future__ import annotations
from kCuteDSL.core import IndexModel
from kCuteDSL.testing.symbolic import symbolic_verified

class MismatchIndexModel(IndexModel):
    def num_tiles(self, s: tuple[int, ...]) -> tuple[int, ...]:
        return (1,)
    def in_bounds(self, c: tuple[int, ...], s: tuple[int, ...]) -> bool:
        return True

@symbolic_verified
def check_a(n: int) -> None:
    assert n > 0
    assert n >= 1

@symbolic_verified
def check_b(n: int) -> None:
    assert n > 0
    assert n + 1 > n
""",
        encoding="utf-8",
    )
    (op / "kernel.py").write_text(
        """from __future__ import annotations
from typing import Any
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite

@aot_kernel("mismatch")
class MismatchKernel(CuteKernel[MismatchSpec]):
    @classmethod
    def default_spec(cls) -> MismatchSpec:
        return MismatchSpec()

    def build_index_model(self) -> MismatchIndexModel:
        return MismatchIndexModel()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="mismatch",
            tensors=(
                SymbolicTensorSpec("a", "float32", (32,), access="read"),
                SymbolicTensorSpec("b", "float32", (32,), access="read"),
                SymbolicTensorSpec("c", "float32", (32,), access="write"),
            ),
        )

    def launch_config(self) -> Any:
        return None

    def launch(self, a: Any, b: Any, c: Any, stream: Any) -> None:
        # Bug: only wrapped 1 GMemRead instead of 2!
        g_a = GMemRead(a)
        g_c = GMemWrite(c)
        self.kernel(g_a, g_c)

    def kernel(self, a: GMemRead[Any], c: GMemWrite[Any]) -> None:
        pass
""",
        encoding="utf-8",
    )
    diags = audit_paths([op], check_completeness=True)
    assert "KA302" in [d.code for d in diags]


def test_kc508_workspace_ownership_and_private_public_visibility() -> None:
    """KC508 (Rust ast-grep) blocks compute loops in Workspace; KC101 blocks raw field access."""
    bad_ws = """
class BadWorkspace(KernelWorkspace):
    def run_loop(self) -> None:
        for i in range(4):
            _ = i
"""
    assert "KC508" in _codes(bad_ws)

    bad_private = """
def sneak(ws: object) -> object:
    return ws._raw
"""
    assert "KC101" in _codes(bad_private)


def test_workspace_runtime_ownership_and_scoped_smem_borrow() -> None:
    spec = TiledCopySpec()
    src = GMemRead("fake_src_tensor", alignment_bytes=128)
    dst = GMemWrite("fake_dst_tensor", alignment_bytes=128)
    ws = TiledCopyWorkspace(spec, src, dst)

    assert isinstance(ws, KernelWorkspace)
    assert satisfies(ws, MoveOnly, DynamicExpr)
    assert ws.src_read() is src
    assert ws.dst_write().__extract_mlir_values__() == ["fake_dst_tensor"]
    assert ws.__extract_mlir_values__() == ["fake_src_tensor", "fake_dst_tensor"]

    with TiledCopySmemWorkspace(spec, ("stage0", "stage1")) as smem_ws:
        assert isinstance(smem_ws, SmemWorkspace)
        assert satisfies(smem_ws, MoveOnly, LinearResource)
        with smem_ws.produce_stage() as prod:
            assert prod.stage_index == 0
        with smem_ws.consume_stage() as cons:
            assert cons.stage_index == 0


def test_tiled_copy_golden_example_passes_all_oop_lint_and_audit() -> None:
    for fname in ("spec.py", "model.py", "workspace.py", "components.py", "kernel.py"):
        assert lint_file(f"examples/tiled_copy/{fname}") == []
    assert audit_paths(["examples/tiled_copy"], check_completeness=True) == []
    kernel = TiledCopyKernel(TiledCopyKernel.default_spec())
    assert kernel.aot_signature().name == "tiled_copy"


@given(
    m=aligned_and_tail_sizes(tile_size=64, max_tiles=6),
    n=aligned_and_tail_sizes(tile_size=64, max_tiles=6),
)
@settings(max_examples=50)
def test_tiled_copy_index_model_2d_coverage_and_disjointness(m: int, n: int) -> None:
    spec = TiledCopySpec(tile_m=64, tile_n=64)
    model = TiledCopyIndexModel(spec)
    cfg = model.launch_config(m, n)
    tiles_m, tiles_n, _ = cfg.grid
    assert tiles_m * spec.tile_m >= m
    assert (tiles_m - 1) * spec.tile_m < m
    assert tiles_n * spec.tile_n >= n
    assert (tiles_n - 1) * spec.tile_n < n
    assert model.in_bounds((m - 1, n - 1), (m, n)) is True
    assert model.in_bounds((m, 0), (m, n)) is False


@pytest.mark.symbolic
def test_crosshair_proves_tiled_copy_completeness_contracts() -> None:
    res = run_crosshair(
        ["examples/tiled_copy/model.py"],
        analysis_kind="asserts",
        per_condition_timeout=2.0,
        per_path_timeout=1.0,
    )
    assert res.ok, (
        f"CrossHair failed on tiled_copy completeness proofs:\n{res.stdout}\n{res.stderr}"
    )
