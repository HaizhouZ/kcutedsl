"""Owned private/public workspace for the FEM domain (with atomic element scatter)."""

from __future__ import annotations

from examples.multidomain_sim.domains.fem.spec import FemSpec
from kCuteDSL.core import GMemAtomicWrite, GMemRead, KernelWorkspace, public_access
from kCuteDSL.types import F32


class FemWorkspace(KernelWorkspace[FemSpec]):
    """Exclusive MoveOnly owner of FEM nodal buffers; exposes atomic scatter view."""

    def __init__(
        self,
        spec: FemSpec,
        mass: GMemRead[F32],
        stiffness: GMemRead[F32],
        p_in: GMemRead[F32],
        ap_atomic: GMemAtomicWrite[F32],
    ) -> None:
        super().__init__(spec)
        self._mass = mass
        self._stiffness = stiffness
        self._p_in = p_in
        self._ap_atomic = ap_atomic

    @public_access
    def mass_read(self) -> GMemRead[F32]:
        return self._mass

    @public_access
    def stiffness_read(self) -> GMemRead[F32]:
        return self._stiffness

    @public_access
    def p_read(self) -> GMemRead[F32]:
        return self._p_in

    @public_access
    def ap_atomic_write(self) -> GMemAtomicWrite[F32]:
        """Borrow atomic-add capability view for concurrent FEM element-to-node assembly."""
        return self._ap_atomic
