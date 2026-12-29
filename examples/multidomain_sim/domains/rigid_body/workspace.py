"""Owned private/public workspace for the Rigid Body domain."""

from __future__ import annotations

from examples.multidomain_sim.domains.rigid_body.spec import RigidBodySpec
from kCuteDSL.core import GMemRead, GMemWrite, KernelWorkspace, public_access
from kCuteDSL.types import F32


class RigidBodyWorkspace(KernelWorkspace[RigidBodySpec]):
    """Exclusive MoveOnly owner of maximal-coordinate rigid-body buffers."""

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

    @public_access
    def mass_read(self) -> GMemRead[F32]:
        return self._mass

    @public_access
    def joint_k_read(self) -> GMemRead[F32]:
        return self._joint_k

    @public_access
    def p_read(self) -> GMemRead[F32]:
        return self._p_in

    @public_access
    def ap_write(self) -> GMemWrite[F32]:
        return self._ap_out
