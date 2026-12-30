"""Real NVIDIA GPU + nvidia-cutlass-dsl end-to-end lowering, AOT, Graph & SmemArena tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from examples.tiled_copy.kernel import TiledCopyKernel
from examples.tiled_copy.workspace import TiledCopyWorkspace
from examples.vec_add.kernel import VecAddKernel
from examples.vec_add.spec import VecAddSpec

from kCuteDSL.aot import (
    AotCompiler,
    CudaEvent,
    CudaGraphRunner,
    CudaStream,
    StaleGraphError,
    write_cmake_fragment,
    write_pyi_stubs,
)
from kCuteDSL.core import (
    GMemRead,
    GMemWrite,
    KernelComponent,
    KernelWorkspace,
    SmemArenaLayout,
    SmemSliceSpec,
    binding_change,
    public_access,
)


def _has_live_cutedsl_gpu() -> bool:
    if importlib.util.find_spec("cutlass") is None or importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


HAS_LIVE_GPU = _has_live_cutedsl_gpu()


@pytest.mark.cuda
@pytest.mark.skipif(not HAS_LIVE_GPU, reason="Requires live NVIDIA GPU + cuda-python + torch")
def test_cuda_event_and_stream_driver_roundtrip() -> None:
    """Verify pure ``cuda.bindings.driver`` CudaStream/CudaEvent lifecycle on live GPU."""
    from kCuteDSL.aot.stream import capture_scope
    from kCuteDSL.traits import ConceptError

    s1 = CudaStream.create()
    s2 = CudaStream.create()
    with CudaEvent() as ev:
        s1.record_event(ev)
        assert ev.is_recorded
        with capture_scope():
            s2.wait_event(ev)
            with pytest.raises(ConceptError, match="forbidden during CUDA Graph capture"):
                ev.synchronize()
        ev.synchronize()
    assert ev.is_closed  # kcutedsl: ignore=KC203 reason="verifying closed state flag"


cutlass: Any
cute: Any
try:
    import cutlass as _cutlass
    import cutlass.cute as _cute

    cutlass = _cutlass
    cute = _cute
except ImportError:  # pragma: no cover
    cutlass = None
    cute = None

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not HAS_LIVE_GPU,
        reason="Requires live NVIDIA CUDA GPU, PyTorch CUDA, and nvidia-cutlass-dsl",
    ),
]


def test_real_gpu_vec_add_aot_cmake_stubs_and_graph(tmp_path: Path) -> None:
    import torch

    stream = CudaStream.create()
    compiler = AotCompiler()
    kernel = VecAddKernel(VecAddKernel.default_spec())
    artifact = compiler.compile(kernel)

    # CMake fragment + .pyi stubs end-to-end
    cmake_path = tmp_path / "kcutedsl_aot.cmake"
    write_cmake_fragment(cmake_path, [("vec_add_fp32", artifact.fingerprint)], export_dir=tmp_path)
    assert "vec_add_fp32" in cmake_path.read_text(encoding="utf-8")

    stub_path = tmp_path / "vec_add.pyi"
    write_pyi_stubs(stub_path, [("vec_add_fp32", artifact.aot_spec)])
    stub_text = stub_path.read_text(encoding="utf-8")
    assert "class VecAddFp32Program(Protocol):" in stub_text
    assert "vec_add_fp32: VecAddFp32Program" in stub_text

    a = torch.arange(1024, device="cuda", dtype=torch.float32)
    b = torch.ones(1024, device="cuda", dtype=torch.float32) * 3.0
    out_eager = torch.empty_like(a)
    artifact(a, b, out_eager, stream=stream)
    stream.synchronize()
    assert torch.equal(out_eager, a + b)

    out_graph = torch.zeros_like(a)
    with CudaGraphRunner(stream) as runner:
        runner.capture(
            lambda s: artifact(a, b, out_graph, stream=s),
            owner=kernel,
        )
        out_graph.zero_()
        runner.replay(sync=True)
    assert torch.equal(out_graph, out_eager)


def test_real_gpu_tiled_copy_smem_workspace_graph_and_stale_guard() -> None:
    import torch

    stream = CudaStream.create()
    kernel = TiledCopyKernel(TiledCopyKernel.default_spec())
    artifact = AotCompiler().compile(kernel)

    src = torch.arange(64 * 128, device="cuda", dtype=torch.float32).reshape(64, 128)
    dst = torch.full_like(src, -1.0)
    artifact(src, dst, stream=stream)
    stream.synchronize()
    assert torch.equal(dst, src)

    ws = TiledCopyWorkspace(kernel.spec, GMemRead(src), GMemWrite(dst))
    dst.zero_()
    with CudaGraphRunner(stream) as runner:
        runner.capture(lambda s: artifact(src, dst, stream=s), owner=kernel, workspaces=(ws,))
        dst.zero_()
        runner.replay(sync=True)
        assert torch.equal(dst, src)

        # Committing binding_change invalidates the captured graph cleanly
        with binding_change(ws):
            pass
        with pytest.raises(StaleGraphError):
            runner.replay(sync=True)

    # auto_recapture=True transparently refreshes the captured graph after binding_change
    dst.zero_()
    with CudaGraphRunner(stream, auto_recapture=True) as auto_runner:
        auto_runner.capture(lambda s: artifact(src, dst, stream=s), owner=kernel, workspaces=(ws,))
        with binding_change(ws):
            pass
        assert auto_runner.is_stale()
        dst.zero_()
        auto_runner.replay(sync=True)
        assert not auto_runner.is_stale()
        assert torch.equal(dst, src)


def test_real_gpu_workspace_kernel_boundary_and_multistream_event() -> None:
    import torch
    from cutlass.cute.runtime import from_dlpack

    class _LocalScaleComp(KernelComponent[VecAddSpec]):
        _src: GMemRead[Any]

        def __init__(self, spec: VecAddSpec, src: GMemRead[Any]) -> None:
            super().__init__(spec)
            self._src = src

        def load_scaled(self, idx: Any) -> Any:
            return self._src.load(idx) * cutlass.Float32(2.5)

    class _LocalScaleWs(KernelWorkspace[VecAddSpec]):
        def __init__(self, spec: VecAddSpec, src: GMemRead[Any], dst: GMemWrite[Any]) -> None:
            super().__init__(spec, src, dst)
            self._src = src
            self._dst = dst

        @public_access
        def src_read(self) -> GMemRead[Any]:
            return self._src

        @public_access
        def dst_write(self) -> GMemWrite[Any]:
            return self._dst

    @cute.kernel
    def _ws_kernel(ws: Any, n: Any) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = bidx * 128 + tidx
        comp = _LocalScaleComp(ws.spec, ws.src_read())
        if idx < n:
            ws.dst_write().store(comp.load_scaled(idx), idx)

    @cute.jit
    def _ws_launch(a: Any, b: Any, stream: Any) -> None:
        ws = _LocalScaleWs(VecAddSpec(), GMemRead(a), GMemWrite(b))
        n = a.shape[0]
        _ws_kernel(ws, n).launch(  # type: ignore[attr-defined]
            grid=((n + 127) // 128, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    s1 = CudaStream.create()
    s2 = CudaStream.create()
    a = torch.arange(512, device="cuda", dtype=torch.float32)
    b = torch.empty_like(a)
    c = torch.empty_like(a)

    # Stream 1 runs Workspace kernel -> records CudaEvent -> Stream 2 waits -> runs VecAdd
    _ws_launch(from_dlpack(a), from_dlpack(b), s1.to_cute_stream())
    with CudaEvent() as ev:
        s1.record_event(ev)
        s2.wait_event(ev)
        vk = VecAddKernel(VecAddKernel.default_spec())
        vk.launch(from_dlpack(b), from_dlpack(a), from_dlpack(c), stream=s2.to_cute_stream())
        s2.synchronize()

    assert torch.equal(b, a * 2.5)
    assert torch.equal(c, a * 3.5)


def test_real_gpu_smem_arena_z3_verified_lowering() -> None:
    import torch
    from cutlass.cute.runtime import from_dlpack

    arena = SmemArenaLayout(
        (
            SmemSliceSpec("stage_in", "float32", (128,), align_bytes=128, stage="copy"),
            SmemSliceSpec("stage_scale", "float32", (128,), align_bytes=128, stage="copy"),
        ),
        max_smem_bytes=4096,
    )
    assert arena.verify_with_z3() is True

    @cute.kernel
    def _arena_kernel(src: GMemRead[Any], dst: GMemWrite[Any]) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        s_in = arena.make_cute_tensor("stage_in")
        s_sc = arena.make_cute_tensor("stage_scale")
        s_in[tidx] = src.load(tidx)
        s_sc[tidx] = cutlass.Float32(4.0)
        cute.arch.sync_threads()
        dst.store(s_in[tidx] * s_sc[tidx], tidx)

    @cute.jit
    def _arena_launch(a: Any, b: Any, stream: Any) -> None:
        _arena_kernel(GMemRead(a), GMemWrite(b)).launch(  # type: ignore[attr-defined]
            grid=(1, 1, 1),
            block=(128, 1, 1),
            smem=arena.total_bytes,
            stream=stream,
        )

    stream = CudaStream.create()
    x = torch.arange(128, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    _arena_launch(from_dlpack(x), from_dlpack(y), stream.to_cute_stream())
    stream.synchronize()
    assert torch.equal(y, x * 4.0)
