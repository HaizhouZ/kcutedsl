"""Golden OOP CuTe DSL kernel: Workspace-owned data + separated KernelComponent methods."""

from __future__ import annotations

from examples.tiled_copy.components import TiledCopyLoader, TiledCopyStorer
from examples.tiled_copy.model import TiledCopyIndexModel
from examples.tiled_copy.spec import TiledCopySpec
from examples.tiled_copy.workspace import TiledCopySmemWorkspace, TiledCopyWorkspace
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike


@aot_kernel("tiled_copy")
class TiledCopyKernel(CuteKernel[TiledCopySpec]):
    """2D tiled copy orchestrating Workspace-owned data and KernelComponent methods."""

    @classmethod
    def default_spec(cls) -> TiledCopySpec:
        return TiledCopySpec()

    def build_index_model(self) -> TiledCopyIndexModel:
        return TiledCopyIndexModel(self.spec)

    def aot_signature(self) -> AotSpec:
        m_dim = SymDim("M", divisibility=16)
        n_dim = SymDim("N", divisibility=16)
        return AotSpec(
            name="tiled_copy",
            tensors=(
                SymbolicTensorSpec(
                    name="src",
                    dtype=self.spec.dtype,
                    shape=(m_dim, n_dim),
                    assumed_align=self.spec.align_bytes,
                    access="read",
                ),
                SymbolicTensorSpec(
                    name="dst",
                    dtype=self.spec.dtype,
                    shape=(m_dim, n_dim),
                    assumed_align=self.spec.align_bytes,
                    access="write",
                ),
            ),
            enable_tvm_ffi=True,
        )

    def launch_config(self, m: int, n: int) -> LaunchConfig:
        return self.build_index_model().launch_config(m, n)

    @cute.jit
    def launch(
        self,
        mSrc: CuteTensorLike,
        mDst: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        g_src: GMemRead[F32] = GMemRead(mSrc, alignment_bytes=self.spec.align_bytes)
        g_dst: GMemWrite[F32] = GMemWrite(mDst, alignment_bytes=self.spec.align_bytes)

        m_dim = mSrc.shape[0]
        n_dim = mSrc.shape[1]
        grid_m = (m_dim + self.spec.tile_m - 1) // self.spec.tile_m
        grid_n = (n_dim + self.spec.tile_n - 1) // self.spec.tile_n

        self.kernel(g_src, g_dst).launch(
            grid=(grid_m, grid_n, 1),
            block=(self.spec.threads_per_block, 1, 1),
            smem=self.spec.smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, src: GMemRead[F32], dst: GMemWrite[F32]) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        tile_coord = (bidx, bidy)

        ws = TiledCopyWorkspace(self.spec, src, dst)
        loader = TiledCopyLoader(self.spec, ws.src_read())
        storer = TiledCopyStorer(self.spec, ws.dst_write())

        smem = cutlass.utils.SmemAllocator()
        s_layout = cute.make_layout((self.spec.tile_m, self.spec.tile_n))
        s_stage0 = smem.allocate_tensor(
            cutlass.Float32,
            s_layout,
            self.spec.align_bytes,
        )
        with TiledCopySmemWorkspace(self.spec, (s_stage0,)) as smem_ws:
            with smem_ws.produce_stage() as prod:
                loader.load_tile(tile_coord, tidx, prod)
            cute.arch.sync_threads()

            with smem_ws.consume_stage() as cons:
                storer.store_tile(tile_coord, tidx, cons)
