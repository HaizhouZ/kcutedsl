"""Separated Rigid Body Hessian-vector method object (holds borrowed references)."""

from __future__ import annotations

from examples.multidomain_sim.domains.rigid_body.spec import RigidBodySpec
from kCuteDSL.core import GMemRead, GMemWrite, KernelComponent
from kCuteDSL.types import F32, IndexLike


class RigidBodyMatVecOp(KernelComponent[RigidBodySpec]):
    """Applies maximal-coordinate 6-DOF inertia + joint stiffness to a rigid-body DOF."""

    _mass: GMemRead[F32]
    _joint_k: GMemRead[F32]
    _p_in: GMemRead[F32]
    _ap_out: GMemWrite[F32]

    def __init__(
        self,
        spec: RigidBodySpec,
        mass: GMemRead[F32],
        joint_k: GMemRead[F32],
        p_in: GMemRead[F32],
        ap_out: GMemWrite[F32],
    ) -> None:
        super().__init__(spec)
        self._mass = mass
        self._joint_k = joint_k
        self._p_in = p_in
        self._ap_out = ap_out

    def apply_dof(self, dof_idx: IndexLike, dt2: float) -> None:
        val = (self._mass.load(dof_idx) + dt2 * self._joint_k.load(dof_idx)) * self._p_in.load(
            dof_idx
        )
        self._ap_out.store(val, dof_idx)
