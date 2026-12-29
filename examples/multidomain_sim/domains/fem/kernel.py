"""Independent AOT-exportable FEM MatVec kernel."""

from __future__ import annotations

from examples.multidomain_sim.domains.fem.components import FemMatVecOp
from examples.multidomain_sim.domains.fem.model import FemIndexModel
from examples.multidomain_sim.domains.fem.spec import FemSpec
from examples.multidomain_sim.domains.fem.workspace import FemWorkspace
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemAtomicWrite, GMemRead, LaunchConfig
from kCuteDSL.dsl import cute
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike


@aot_kernel("fem_matvec")
class FemKernel(CuteKernel[FemSpec]):
    """Standalone 3-DOF FEM Hessian-vector scatter kernel."""

    @classmethod
    def default_spec(cls) -> FemSpec:
        return FemSpec()

    def build_index_model(self) -> FemIndexModel:
        return FemIndexModel(self.spec)

    def aot_signature(self) -> AotSpec:
        d = SymDim("N_FEM_DOF", divisibility=3)
        return AotSpec(
            name="fem_matvec",
            tensors=(
                SymbolicTensorSpec("mass", self.spec.dtype, (d,), self.spec.align_bytes, "read"),
                SymbolicTensorSpec(
                    "stiffness", self.spec.dtype, (d,), self.spec.align_bytes, "read"
                ),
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
        mStiff: CuteTensorLike,
        mP: CuteTensorLike,
        mAp: CuteTensorLike,
        dt2: float,
        stream: CuteStreamLike,
    ) -> None:
        g_mass: GMemRead[F32] = GMemRead(mMass, alignment_bytes=self.spec.align_bytes)
        g_stiff: GMemRead[F32] = GMemRead(mStiff, alignment_bytes=self.spec.align_bytes)
        g_p: GMemRead[F32] = GMemRead(mP, alignment_bytes=self.spec.align_bytes)
        g_ap: GMemAtomicWrite[F32] = GMemAtomicWrite(mAp, alignment_bytes=self.spec.align_bytes)
        cfg = self.launch_config()
        self.kernel(g_mass, g_stiff, g_p, g_ap, dt2).launch(
            grid=cfg.grid,
            block=cfg.block,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mass: GMemRead[F32],
        stiffness: GMemRead[F32],
        p_in: GMemRead[F32],
        ap_atomic: GMemAtomicWrite[F32],
        dt2: float,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        dof = bidx * self.spec.threads_per_block + tidx
        ws = FemWorkspace(self.spec, mass, stiffness, p_in, ap_atomic)
        op = FemMatVecOp(
            self.spec, ws.mass_read(), ws.stiffness_read(), ws.p_read(), ws.ap_atomic_write()
        )
        if dof < self.spec.dof_count:
            op.scatter_dof(dof, dt2)
