"""Tests for EnJade-aligned upgrades: Component @cute.jit, WorkspaceLifetime, @variants & .pyi."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from kCuteDSL.aot import (
    AotSpec,
    SymbolicTensorSpec,
    SymDim,
    aot_kernel,
    generate_pyi_stubs,
    resolve_kernel_variants,
    variants,
    write_pyi_stubs,
)
from kCuteDSL.aot.cli import main as aot_cli_main
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    KernelSpec,
    KernelWorkspace,
    LaunchConfig,
    WorkspaceLifetime,
    binding_change,
    public_access,
    require_lifetime,
)
from kCuteDSL.linter import lint_source
from kCuteDSL.traits import ConceptError


def _codes(src: str) -> list[str]:
    return [d.code for d in lint_source(src)]


def test_component_cute_jit_subroutine_and_extern_bitcode_allowed() -> None:
    good = """
@cute.extern(name="vertex_grid_sync", overloaded=False, source="grid_sync.bc")
def grid_sync() -> None:
    ...

class ReductionOp(KernelComponent[PcgSpec]):
    def __init__(self, spec: PcgSpec, work: GMemRead) -> None:
        super().__init__(spec)
        self._work = work

    @cute.jit
    def sums(self, count: int) -> int:
        return count
"""
    assert _codes(good) == []

    # Free-standing @cute.jit outside CuteKernel / KernelComponent is STILL rejected!
    bad_free = """
@cute.jit
def rogue_helper(x: int) -> int:
    return x
"""
    assert "KC501" in _codes(bad_free)

    # Mutating self inside KernelComponent @cute.jit is rejected by KC102 (ast-grep)
    bad_mut = """
class BadOp(KernelComponent[PcgSpec]):
    @cute.jit
    def sums(self, count: int) -> int:
        self._x = count
        return count
"""
    assert "KC102" in _codes(bad_mut)


def test_workspace_lifetime_conditional_fields_and_transactional_binding_change() -> None:
    @dataclass(frozen=True)
    class SimSpec(KernelSpec):
        n: int = 8

        def validate(self) -> None:
            assert self.n > 0

    class WorldWorkspace(
        KernelWorkspace[SimSpec],
        lifetime=WorkspaceLifetime.WORLD,
        conditional="_optional_mask",
    ):
        _positions: GMemRead[Any]
        _optional_mask: GMemRead[Any]

        def __init__(self, spec: SimSpec, pos: GMemRead[Any]) -> None:
            super().__init__(spec, pos)
            self._positions = pos

        @public_access
        def positions_read(self) -> GMemRead[Any]:
            return self._positions

    spec = SimSpec(n=8)
    pos_v1 = GMemRead("buf_v1")
    pos_v2 = GMemRead("buf_v2")
    ws = WorldWorkspace(spec, pos_v1)

    require_lifetime(ws, WorkspaceLifetime.WORLD)
    with pytest.raises(ConceptError, match="lifetime"):
        require_lifetime(ws, WorkspaceLifetime.SOLVER)

    # Successful transaction commits new binding
    with binding_change(ws):
        ws.rebind("_positions", pos_v2)
    assert ws.positions_read() is pos_v2

    # Failing transaction rolls back to exact pre-transaction snapshot!
    def _failing_tx() -> None:
        with binding_change(ws):
            ws.rebind("_positions", pos_v1)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _failing_tx()
    assert ws.positions_read() is pos_v2

    # Validation failure (deleting required private field) ALSO rolls back!
    with pytest.raises(ConceptError, match="missing required private bindings"), binding_change(ws):
        ws.unbind("_positions")
    assert ws.positions_read() is pos_v2

    # Unknown conditional field rejected at class definition time
    with pytest.raises(ConceptError, match="unknown conditional"):

        class BrokenWorkspace(  # pyright: ignore[reportUnusedClass]
            KernelWorkspace[SimSpec], conditional="_nonexistent"
        ):
            _positions: GMemRead[Any]


def test_variants_optional_dynamic_stride_and_pyi_stub_generation(tmp_path: Path) -> None:
    @dataclass(frozen=True)
    class VarSpec(KernelSpec):
        use_mask: bool = False
        dtype: str = "float64"

        def validate(self) -> None:
            assert self.dtype in ("float32", "float64")

    @aot_kernel("var_demo")
    @variants(
        VarSpec(use_mask=False, dtype="float32"),
        VarSpec(use_mask=True, dtype="float64"),
        VarSpec(use_mask=False, dtype="float32"),  # intentional duplicate -> deduplicated!
    )
    class VarDemoKernel(CuteKernel[VarSpec]):
        @classmethod
        def default_spec(cls) -> VarSpec:
            return VarSpec()

        def aot_signature(self) -> AotSpec:
            n_dim = SymDim("N", divisibility=4)
            return AotSpec(
                name="var_demo",
                tensors=(
                    SymbolicTensorSpec(
                        "src",
                        self.spec.dtype,
                        (n_dim, n_dim),
                        access="read",
                        stride_mode="dynamic_row_major",
                    ),
                    SymbolicTensorSpec(
                        "mask",
                        "int32",
                        (n_dim,),
                        access="read",
                        optional=True,
                        enabled=self.spec.use_mask,
                    ),
                    SymbolicTensorSpec(
                        "state_ptr",
                        "pointer",
                        (),
                        access="readwrite",
                    ),
                ),
            )

        def launch_config(self) -> LaunchConfig:
            return LaunchConfig(grid=(1, 1, 1), block=(32, 1, 1))

        def launch(self, *args: Any, stream: Any, **kwargs: Any) -> None:
            _ = (args, stream, kwargs)

        def kernel(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

    resolved = resolve_kernel_variants(VarDemoKernel)
    # 3 declared with 1 duplicate -> exactly 2 unique variants!
    assert len(resolved) == 2
    symbols = [sym for sym, _ in resolved]
    assert all(sym.isidentifier() and sym.startswith("var_demo__v") for sym in symbols)

    stub_entries = [(sym, VarDemoKernel(sp).aot_signature()) for sym, sp in resolved]
    stub_src = generate_pyi_stubs(stub_entries)
    # Generated .pyi MUST be valid Python AST and include Optional + Pointer types
    ast.parse(stub_src)
    assert "mask: Any | None," in stub_src
    assert "state_ptr: int | Any," in stub_src
    assert "class AotPrograms(Protocol):" in stub_src

    stub_file = tmp_path / "_aot_programs.pyi"
    write_pyi_stubs(stub_file, stub_entries)
    mtime_1 = stub_file.stat().st_mtime_ns
    # Re-writing identical content preserves file timestamp for CMake/Ninja
    write_pyi_stubs(stub_file, stub_entries)
    assert stub_file.stat().st_mtime_ns == mtime_1

    # End-to-end CLI stub emission across real example kernels
    cli_stub = tmp_path / "cli_programs.pyi"
    rc = aot_cli_main(
        [
            "examples.vec_add.kernel",
            "examples.tiled_copy.kernel",
            "--dry-run",
            "--emit-stubs",
            str(cli_stub),
        ]
    )
    assert rc == 0
    assert cli_stub.is_file()
    cli_text = cli_stub.read_text(encoding="utf-8")
    ast.parse(cli_text)
    assert "vec_add: VecAddProgram" in cli_text
    assert "tiled_copy: TiledCopyProgram" in cli_text
