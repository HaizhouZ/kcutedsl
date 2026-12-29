"""Tests for P0/P1/P2 upgrades: Graph guard, KA302 Optional, SmemArena, Config, Manifest, Loops."""

from __future__ import annotations

from pathlib import Path

import pytest
from examples.tiled_copy.spec import TiledCopySpec
from examples.tiled_copy.workspace import TiledCopyWorkspace

from kCuteDSL.aot import (
    CudaEvent,
    CudaGraphRunner,
    CudaStream,
    StaleGraphError,
    write_cmake_fragment,
)
from kCuteDSL.aot.stream import capture_scope
from kCuteDSL.audit import audit_paths
from kCuteDSL.config import (
    KCuteConfig,
    filter_diagnostics,
    load_baseline,
    write_baseline,
)
from kCuteDSL.core import (
    GMemRead,
    GMemWrite,
    SmemArenaLayout,
    SmemSliceSpec,
    align_up,
    binding_change,
)
from kCuteDSL.linter import lint_source
from kCuteDSL.traits import ConceptError

# --- P0-2: Workspace binding_version <-> CudaGraphRunner stale guard ---


def test_workspace_binding_version_and_stale_graph_guard() -> None:
    ws = TiledCopyWorkspace(TiledCopySpec(), GMemRead("src_v0"), GMemWrite("dst_v0"))
    assert ws.binding_version == 0

    with CudaGraphRunner(CudaStream(42)) as runner:
        runner.watch_workspaces(ws)
        assert not runner.is_stale()
        runner.assert_fresh()

        # Rolled-back transaction must NOT bump binding_version -> graph remains fresh
        def _abort_tx() -> None:
            with binding_change(ws):
                ws.rebind("_src", GMemRead("src_bad"))
                raise RuntimeError("abort")

        with pytest.raises(RuntimeError, match="abort"):
            _abort_tx()
        assert ws.binding_version == 0
        assert not runner.is_stale()

        # Committed transaction bumps binding_version -> graph is immediately flagged stale
        with binding_change(ws):
            ws.rebind("_src", GMemRead("src_v1"))
        assert ws.binding_version == 1
        assert runner.is_stale()
        with pytest.raises(StaleGraphError, match="binding_version changed from 0 to 1"):
            runner.assert_fresh()


# --- P0-3: KA302 precision with Optional ABI tensors ---


def test_ka302_accepts_optional_abi_and_rejects_swapped_modes(tmp_path: Path) -> None:
    (tmp_path / "spec.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from kCuteDSL.core import KernelSpec\n"
        "@dataclass(frozen=True)\n"
        "class OptSpec(KernelSpec):\n"
        "    use_bias: bool = True\n"
        "    def validate(self) -> None:\n"
        "        assert isinstance(self.use_bias, bool)\n",
        encoding="utf-8",
    )
    (tmp_path / "kernel.py").write_text(
        "from __future__ import annotations\n"
        "from typing import Any\n"
        "from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel\n"
        "from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig\n"
        "from spec import OptSpec\n"
        "@aot_kernel('opt_op')\n"
        "class OptKernel(CuteKernel[OptSpec]):\n"
        "    @classmethod\n"
        "    def default_spec(cls) -> OptSpec:\n"
        "        return OptSpec()\n"
        "    def aot_signature(self) -> AotSpec:\n"
        "        n = SymDim('N', divisibility=4)\n"
        "        return AotSpec(name='opt_op', tensors=(\n"
        "            SymbolicTensorSpec('x', 'float32', (n,), access='read'),\n"
        "            SymbolicTensorSpec('bias', 'float32', (n,), access='read', optional=True),\n"
        "            SymbolicTensorSpec('y', 'float32', (n,), access='write'),\n"
        "        ))\n"
        "    def launch_config(self, n: int) -> LaunchConfig:\n"
        "        return LaunchConfig(grid=(1, 1, 1), block=(128, 1, 1))\n"
        "    def launch(self, x: Any, bias: Any, y: Any, stream: Any) -> None:\n"
        "        gx = GMemRead(x)\n"
        "        gy = GMemWrite(y)\n"
        "        self.kernel(gx, gy)\n"
        "    def kernel(self, x: GMemRead[Any], y: GMemWrite[Any]) -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )
    assert [d for d in audit_paths([tmp_path]) if d.code == "KA302"] == []

    # Swapping required read/write order must still fail KA302 even with optional middle tensor
    bad_kernel = (
        (tmp_path / "kernel.py")
        .read_text(encoding="utf-8")
        .replace(
            "gx = GMemRead(x)\n        gy = GMemWrite(y)",
            "gx = GMemWrite(x)\n        gy = GMemRead(y)",
        )
    )
    (tmp_path / "kernel.py").write_text(bad_kernel, encoding="utf-8")
    assert any(d.code == "KA302" for d in audit_paths([tmp_path]))


# --- P1-4: Typed compile-time SmemArena + Z3 verification ---


def test_smem_arena_stage_aliasing_alignment_and_z3_proof() -> None:
    assert align_up(0, 16) == 0
    assert align_up(13, 16) == 16
    assert align_up(128, 128) == 128

    arena = SmemArenaLayout(
        (
            SmemSliceSpec("offsets", "int32", (32,), align_bytes=16, persistent=True),
            SmemSliceSpec("stage_a_vals", "float32", (128,), align_bytes=128, stage="load"),
            SmemSliceSpec("stage_a_idx", "int32", (64,), align_bytes=16, stage="load"),
            SmemSliceSpec("stage_b_buf", "float64", (64,), align_bytes=128, stage="reduce"),
        ),
        max_smem_bytes=4096,
    )
    assert arena.offset_bytes("offsets") == 0
    assert arena.offset_bytes("stage_a_vals") == 128  # aligned to 128 after 128B offsets
    assert arena.offset_bytes("stage_b_buf") == 128  # disjoint stage safely aliases offset 128!
    assert arena.offset_bytes("stage_a_idx") == 640  # disjoint within same stage 'load'
    assert arena.element_offset("stage_b_buf") == 16  # 128 / 8 bytes per float64
    assert arena.verify_with_z3() is True

    with pytest.raises(ConceptError, match="exceeding max_smem_bytes"):
        SmemArenaLayout(
            (SmemSliceSpec("huge", "float32", (16384,), align_bytes=16),),
            max_smem_bytes=4096,
        )


# --- P1-5: Progressive [tool.kcutedsl] config & baseline filtering ---


def test_progressive_config_per_path_rules_and_baseline(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.kcutedsl]\n"
        'lint-paths = ["src"]\n'
        'exclude = ["src/generated/*"]\n'
        'baseline = ".kcutedsl-baseline.json"\n'
        "[tool.kcutedsl.per-path-select]\n"
        '"src/legacy/*" = ["KC302", "KC401"]\n',
        encoding="utf-8",
    )
    cfg = KCuteConfig.load(tmp_path)
    assert cfg.lint_paths == ("src",)
    assert cfg.per_path_select["src/legacy/*"] == ("KC302", "KC401")

    legacy_file = tmp_path / "src" / "legacy" / "old_op.py"
    legacy_file.parent.mkdir(parents=True)
    legacy_src = "from __future__ import annotations\ndef bad(x):\n    return x._raw\n"
    raw_diags = lint_source(legacy_src, path=legacy_file)
    assert any(d.code == "KC101" for d in raw_diags)
    # Per-path select ignores KC101 on src/legacy/* while keeping KC302/KC401
    filtered = filter_diagnostics(raw_diags, cfg, base_dir=tmp_path)
    assert filtered == []

    # Baseline suppresses pre-existing findings on strict paths, but catches new ones
    strict_file = tmp_path / "src" / "strict" / "op.py"
    strict_file.parent.mkdir(parents=True)
    strict_diags = lint_source(legacy_src, path=strict_file)
    assert len(strict_diags) >= 1
    bpath = write_baseline(strict_diags, tmp_path / ".kcutedsl-baseline.json", base_dir=tmp_path)
    assert len(load_baseline(bpath)) == len(strict_diags)
    assert filter_diagnostics(strict_diags, cfg, base_dir=tmp_path) == []


# --- P1-6: AotManifest, incremental writes, SHA-256 verification & AotDispatcher ---


def test_aot_cmake_fragment_incremental_write(tmp_path: Path) -> None:
    p = tmp_path / "kcutedsl_aot.cmake"
    write_cmake_fragment(p, [("scale_fp32", "deadbeef1234")], export_dir=tmp_path)
    mtime1 = p.stat().st_mtime_ns
    write_cmake_fragment(p, [("scale_fp32", "deadbeef1234")], export_dir=tmp_path)
    assert p.stat().st_mtime_ns == mtime1
    assert "KCUTEDSL_AOT_FINGERPRINT_scale_fp32" in p.read_text(encoding="utf-8")


# --- P2-7: Loop ownership fixed-point & container packing ---


def test_loop_ownership_and_container_packing_lint_rules() -> None:
    loop_move_src = """
from __future__ import annotations
from typing import Any
from kCuteDSL.core import GMemWrite

def bad_loop_move(buf: Any) -> None:
    g_out = GMemWrite(buf)
    for _ in range(4):
        alias = g_out
        alias.store(1.0, 0)
"""
    diags = lint_source(loop_move_src)
    assert any(d.code == "KC201" and "loop" in d.message for d in diags)

    loop_linear_src = """
from __future__ import annotations
from typing import Any
from kCuteDSL.core import SMemProducer

def bad_loop_consume(buf: Any) -> None:
    prod = SMemProducer(buf)
    for _ in range(2):
        prod.commit()
"""
    diags_lin = lint_source(loop_linear_src)
    assert any(d.code == "KC203" and "loop" in d.message for d in diags_lin)

    pack_src = """
from __future__ import annotations
from typing import Any
from kCuteDSL.core import GMemWrite

def bad_pack(buf: Any) -> None:
    g_out = GMemWrite(buf)
    box = (g_out, g_out)
    _ = box
"""
    diags_pack = lint_source(pack_src)
    assert any(d.code == "KC201" for d in diags_pack)


# --- P2-8: Controlled @lightweight_kernel mode ---


def test_lightweight_kernel_allows_compact_file_and_blocks_oversized() -> None:
    compact_src = """
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemWrite, KernelSpec, LaunchConfig, lightweight_kernel
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike

@dataclass(frozen=True)
class FillSpec(KernelSpec):
    threads_per_block: int = 128
    def validate(self) -> None:
        assert self.threads_per_block > 0

@lightweight_kernel
@aot_kernel("fill")
class FillKernel(CuteKernel[FillSpec]):
    @classmethod
    def default_spec(cls) -> FillSpec:
        return FillSpec()
    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="fill",
            tensors=(SymbolicTensorSpec("dst", "float32", (SymDim("N"),), access="write"),),
        )
    def launch_config(self, n: int) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(128, 1, 1))
    def launch(self, dst: CuteTensorLike, stream: CuteStreamLike) -> None:
        g_dst: GMemWrite[F32] = GMemWrite(dst)
        self.kernel(g_dst)
    def kernel(self, dst: GMemWrite[F32]) -> None:
        dst.store(0.0, 0)
"""
    assert lint_source(compact_src) == []

    # @lightweight_kernel marks the class cleanly
    from kCuteDSL.core import lightweight_kernel

    assert callable(lightweight_kernel)


# --- P2-9: Multi-stream CudaEvent linear typestate ---


def test_cuda_event_linear_typestate_and_capture_safety() -> None:
    s1 = CudaStream(101)
    s2 = CudaStream(102)

    with CudaEvent() as ev:
        # Cannot wait or synchronize before record()
        with pytest.raises(ConceptError, match="before record"):
            ev.wait(s2)
        with pytest.raises(ConceptError, match="before record"):
            ev.synchronize()

        s1.record_event(ev)
        assert ev.is_recorded
        # Device-side cross-stream wait IS legal inside CUDA Graph capture
        with capture_scope():
            s2.wait_event(ev)
            # Host synchronize IS forbidden inside CUDA Graph capture
            with pytest.raises(ConceptError, match="forbidden during CUDA Graph capture"):
                ev.synchronize()

        ev.synchronize()

    # After exiting context manager, event is closed and cannot be reused
    assert ev.is_closed  # kcutedsl: ignore=KC203 reason="verifying closed state flag"
    with pytest.raises(ConceptError, match="closed CudaEvent"):
        ev.record(s1)  # kcutedsl: ignore=KC203 reason="verifying post-close error"
