"""Independent AOT-exportable Rigid Body MatVec kernel."""

from __future__ import annotations

from examples.multidomain_sim.domains.rigid_body.components import RigidBodyMatVecOp
from examples.multidomain_sim.domains.rigid_body.model import RigidBodyIndexModel
from examples.multidomain_sim.domains.rigid_body.spec import RigidBodySpec
from examples.multidomain_sim.domains.rigid_body.workspace import RigidBodyWorkspace
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike


@aot_kernel("rb_matvec")
class RigidBodyKernel(CuteKernel[RigidBodySpec]):
    """Standalone maximal-coordinate 6-DOF rigid-body Hessian-vector kernel."""

    @classmethod
    def default_spec(cls) -> RigidBodySpec:
        return RigidBodySpec()

    def build_index_model(self) -> RigidBodyIndexModel:
        return RigidBodyIndexModel(self.spec)

    def aot_signature(self) -> AotSpec:
        d = SymDim("N_RB_DOF", divisibility=6)
        return AotSpec(
            name="rb_matvec",
            tensors=(
                SymbolicTensorSpec("mass", self.spec.dtype, (d,), self.spec.align_bytes, "read"),
                SymbolicTensorSpec("joint_k", self.spec.dtype, (d,), self.spec.align_bytes, "read"),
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
        mJointK: CuteTensorLike,
        mP: CuteTensorLike,
        mAp: CuteTensorLike,
        dt2: float,
        stream: CuteStreamLike,
    ) -> None:
        g_mass: GMemRead[F32] = GMemRead(mMass, alignment_bytes=self.spec.align_bytes)
        g_k: GMemRead[F32] = GMemRead(mJointK, alignment_bytes=self.spec.align_bytes)
        g_p: GMemRead[F32] = GMemRead(mP, alignment_bytes=self.spec.align_bytes)
        g_ap: GMemWrite[F32] = GMemWrite(mAp, alignment_bytes=self.spec.align_bytes)
        cfg = self.launch_config()
        self.kernel(g_mass, g_k, g_p, g_ap, dt2).launch(
            grid=cfg.grid,
            block=cfg.block,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mass: GMemRead[F32],
        joint_k: GMemRead[F32],
        p_in: GMemRead[F32],
        ap_out: GMemWrite[F32],
        dt2: float,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        dof = bidx * self.spec.threads_per_block + tidx
        ws = RigidBodyWorkspace(self.spec, mass, joint_k, p_in, ap_out)
        op = RigidBodyMatVecOp(
            self.spec,
            ws.mass_read(),
            ws.joint_k_read(),
            ws.p_read(),
            ws.ap_write(),
        )
        if dof < self.spec.dof_count:
            op.apply_dof(dof, dt2)
