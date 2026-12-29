"""Golden OOP CuTe DSL kernel with capability views, AOT, explicit stream & Graph safety."""

from __future__ import annotations

from examples.vec_add.model import VecAddIndexModel
from examples.vec_add.spec import VecAddSpec
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike, IndexLike


@aot_kernel("vec_add")
class VecAddKernel(CuteKernel[VecAddSpec]):
    """1D vectorized elementwise addition using read/write capability views."""

    @classmethod
    def default_spec(cls) -> VecAddSpec:
        return VecAddSpec()

    def build_index_model(self) -> VecAddIndexModel:
        return VecAddIndexModel(self.spec)

    def aot_signature(self) -> AotSpec:
        n_dim = SymDim("N", divisibility=self.spec.vec_width)
        return AotSpec(
            name="vec_add",
            tensors=(
                SymbolicTensorSpec(
                    name="a",
                    dtype=self.spec.dtype,
                    shape=(n_dim,),
                    assumed_align=self.spec.align_bytes,
                    access="read",
                ),
                SymbolicTensorSpec(
                    name="b",
                    dtype=self.spec.dtype,
                    shape=(n_dim,),
                    assumed_align=self.spec.align_bytes,
                    access="read",
                ),
                SymbolicTensorSpec(
                    name="c",
                    dtype=self.spec.dtype,
                    shape=(n_dim,),
                    assumed_align=self.spec.align_bytes,
                    access="write",
                ),
            ),
            enable_tvm_ffi=True,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        return self.build_index_model().launch_config(n)

    @cute.jit
    def launch(
        self,
        mA: CuteTensorLike,
        mB: CuteTensorLike,
        mC: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        g_a: GMemRead[F32] = GMemRead(mA, alignment_bytes=self.spec.align_bytes)
        g_b: GMemRead[F32] = GMemRead(mB, alignment_bytes=self.spec.align_bytes)
        g_c: GMemWrite[F32] = GMemWrite(mC, alignment_bytes=self.spec.align_bytes)

        n_elems = mA.shape[0]
        elems_per_block = self.spec.elems_per_block
        grid_x = (n_elems + elems_per_block - 1) // elems_per_block

        self.kernel(g_a, g_b, g_c, n_elems).launch(
            grid=(grid_x, 1, 1),
            block=(self.spec.threads_per_block, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src_a: GMemRead[F32],
        src_b: GMemRead[F32],
        dst_c: GMemWrite[F32],
        n_elems: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        base = (bidx * self.spec.threads_per_block + tidx) * self.spec.vec_width

        for lane in cutlass.range_constexpr(self.spec.vec_width):
            idx = base + lane
            if idx < n_elems:
                val = src_a.load(idx) + src_b.load(idx)
                dst_c.store(val, idx)
