"""Independent AOT-exportable MPM Grid MatVec kernel."""

from __future__ import annotations

from examples.multidomain_sim.domains.mpm.components import MpmGridMatVecOp
from examples.multidomain_sim.domains.mpm.model import MpmIndexModel
from examples.multidomain_sim.domains.mpm.spec import MpmSpec
from examples.multidomain_sim.domains.mpm.workspace import MpmWorkspace
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemAtomicWrite, GMemRead, LaunchConfig
from kCuteDSL.dsl import cute
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike


@aot_kernel("mpm_matvec")
class MpmKernel(CuteKernel[MpmSpec]):
    """Standalone 3-DOF MPM Eulerian grid Hessian-vector scatter kernel."""

    @classmethod
    def default_spec(cls) -> MpmSpec:
        return MpmSpec()

    def build_index_model(self) -> MpmIndexModel:
        return MpmIndexModel(self.spec)

    def aot_signature(self) -> AotSpec:
        d = SymDim("N_MPM_DOF", divisibility=3)
        return AotSpec(
            name="mpm_matvec",
            tensors=(
                SymbolicTensorSpec(
                    "grid_mass", self.spec.dtype, (d,), self.spec.align_bytes, "read"
                ),
                SymbolicTensorSpec("grid_k", self.spec.dtype, (d,), self.spec.align_bytes, "read"),
                SymbolicTensorSpec("p_in", self.spec.dtype, (d,), self.spec.align_bytes, "read"),
                SymbolicTensorSpec("ap_out", self.spec.dtype, (d,), self.spec.align_bytes, "write"),
            ),
            enable_tvm_ffi=True,
        )

    def launch_config(self) -> LaunchConfig:
        return self.build_index_model().launch_config()

    @cute.jit
    def launch(
        self,
        mMass: CuteTensorLike,
        mK: CuteTensorLike,
        mP: CuteTensorLike,
        mAp: CuteTensorLike,
        dt2: float,
        stream: CuteStreamLike,
    ) -> None:
        g_mass: GMemRead[F32] = GMemRead(mMass, alignment_bytes=self.spec.align_bytes)
        g_k: GMemRead[F32] = GMemRead(mK, alignment_bytes=self.spec.align_bytes)
        g_p: GMemRead[F32] = GMemRead(mP, alignment_bytes=self.spec.align_bytes)
        g_ap: GMemAtomicWrite[F32] = GMemAtomicWrite(mAp, alignment_bytes=self.spec.align_bytes)
        cfg = self.launch_config()
        self.kernel(g_mass, g_k, g_p, g_ap, dt2).launch(
            grid=cfg.grid,
            block=cfg.block,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        grid_mass: GMemRead[F32],
        grid_k: GMemRead[F32],
        p_in: GMemRead[F32],
        ap_atomic: GMemAtomicWrite[F32],
        dt2: float,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        dof = bidx * self.spec.threads_per_block + tidx
        ws = MpmWorkspace(self.spec, grid_mass, grid_k, p_in, ap_atomic)
        op = MpmGridMatVecOp(
            self.spec, ws.grid_mass_read(), ws.grid_k_read(), ws.p_read(), ws.ap_atomic_write()
        )
        if dof < self.spec.dof_count:
            op.scatter_grid_dof(dof, dt2)
