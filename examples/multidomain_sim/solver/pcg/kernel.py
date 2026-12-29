"""Standalone physics-agnostic AOT-exportable PCG step kernel."""

from __future__ import annotations

from examples.multidomain_sim.solver.pcg.components import PcgStepOp
from examples.multidomain_sim.solver.pcg.model import PcgIndexModel
from examples.multidomain_sim.solver.pcg.spec import PcgSpec
from examples.multidomain_sim.solver.pcg.workspace import PcgSmemWorkspace, PcgWorkspace
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike


@aot_kernel("pcg_step")
class PcgKernel(CuteKernel[PcgSpec]):
    """Physics-agnostic in-place Jacobi-PCG update & reduction-staging kernel."""

    @classmethod
    def default_spec(cls) -> PcgSpec:
        return PcgSpec()

    def build_index_model(self) -> PcgIndexModel:
        return PcgIndexModel(self.spec)

    def aot_signature(self) -> AotSpec:
        d = SymDim("N_TOTAL_DOF", divisibility=1)
        return AotSpec(
            name="pcg_step",
            tensors=(
                SymbolicTensorSpec("p_vec", self.spec.dtype, (d,), self.spec.align_bytes, "read"),
                SymbolicTensorSpec("ap_vec", self.spec.dtype, (d,), self.spec.align_bytes, "read"),
                SymbolicTensorSpec(
                    "diag_inv", self.spec.dtype, (d,), self.spec.align_bytes, "read"
                ),
                SymbolicTensorSpec(
                    "x_rw", self.spec.dtype, (d,), self.spec.align_bytes, "readwrite"
                ),
                SymbolicTensorSpec(
                    "r_rw", self.spec.dtype, (d,), self.spec.align_bytes, "readwrite"
                ),
            ),
            enable_tvm_ffi=True,
        )

    def launch_config(self, total_dofs: int) -> LaunchConfig:
        return self.build_index_model().launch_config(total_dofs)

    @cute.jit
    def launch(
        self,
        mP: CuteTensorLike,
        mAp: CuteTensorLike,
        mDiagInv: CuteTensorLike,
        mX: CuteTensorLike,
        mR: CuteTensorLike,
        alpha: float,
        total_dofs: int,
        stream: CuteStreamLike,
    ) -> None:
        g_p: GMemRead[F32] = GMemRead(mP, alignment_bytes=self.spec.align_bytes)
        g_ap: GMemRead[F32] = GMemRead(mAp, alignment_bytes=self.spec.align_bytes)
        g_diag_inv: GMemRead[F32] = GMemRead(mDiagInv, alignment_bytes=self.spec.align_bytes)
        g_x: GMemReadWrite[F32] = GMemReadWrite(mX, alignment_bytes=self.spec.align_bytes)
        g_r: GMemReadWrite[F32] = GMemReadWrite(mR, alignment_bytes=self.spec.align_bytes)

        tpb = self.spec.threads_per_block
        grid_x = (total_dofs + tpb - 1) // tpb
        self.kernel(g_p, g_ap, g_diag_inv, g_x, g_r, alpha, total_dofs).launch(
            grid=(grid_x, 1, 1),
            block=(tpb, 1, 1),
            smem=self.spec.smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        p_vec: GMemRead[F32],
        ap_vec: GMemRead[F32],
        diag_inv: GMemRead[F32],
        x_rw: GMemReadWrite[F32],
        r_rw: GMemReadWrite[F32],
        alpha: float,
        total_dofs: int,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        dof = bidx * self.spec.threads_per_block + tidx

        ws = PcgWorkspace(self.spec, p_vec, ap_vec, diag_inv, x_rw, r_rw)
        op = PcgStepOp(
            self.spec,
            ws.p_read(),
            ws.ap_read(),
            ws.diag_inv_read(),
            ws.x_readwrite(),
            ws.r_readwrite(),
        )

        smem = cutlass.utils.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32,
            (self.spec.threads_per_block,),
            self.spec.align_bytes,
        )

        with PcgSmemWorkspace(self.spec, (s_red,)) as smem_ws:
            with smem_ws.produce_stage() as prod:
                if dof < total_dofs:
                    op.stage_rz_term(dof, tidx, alpha, prod)
            cute.arch.sync_threads()

            with smem_ws.consume_stage() as cons:
                if dof < total_dofs:
                    _ = op.consume_reduction(tidx, cons)
