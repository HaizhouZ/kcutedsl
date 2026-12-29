"""Owned private/public workspace for the MPM domain (with P2G atomic scatter)."""

from __future__ import annotations

from examples.multidomain_sim.domains.mpm.spec import MpmSpec
from kCuteDSL.core import GMemAtomicWrite, GMemRead, KernelWorkspace, public_access
from kCuteDSL.types import F32


class MpmWorkspace(KernelWorkspace[MpmSpec]):
    """Exclusive MoveOnly owner of MPM Eulerian grid buffers; exposes atomic P2G scatter view."""

    def __init__(
        self,
        spec: MpmSpec,
        grid_mass: GMemRead[F32],
        grid_k: GMemRead[F32],
        p_in: GMemRead[F32],
        ap_atomic: GMemAtomicWrite[F32],
    ) -> None:
        super().__init__(spec)
        self._grid_mass = grid_mass
        self._grid_k = grid_k
        self._p_in = p_in
        self._ap_atomic = ap_atomic

    @public_access
    def grid_mass_read(self) -> GMemRead[F32]:
        return self._grid_mass

    @public_access
    def grid_k_read(self) -> GMemRead[F32]:
        return self._grid_k

    @public_access
    def p_read(self) -> GMemRead[F32]:
        return self._p_in

    @public_access
    def ap_atomic_write(self) -> GMemAtomicWrite[F32]:
        """Borrow atomic-add capability view for MPM P2G / implicit grid assembly."""
        return self._ap_atomic
