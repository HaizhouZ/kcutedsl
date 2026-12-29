"""Separated MPM Eulerian grid MatVec method object (holds borrowed references)."""

from __future__ import annotations

from examples.multidomain_sim.domains.mpm.spec import MpmSpec
from kCuteDSL.core import GMemAtomicWrite, GMemRead, KernelComponent
from kCuteDSL.types import F32, IndexLike


class MpmGridMatVecOp(KernelComponent[MpmSpec]):
    """Assembles MPM Eulerian grid inertia + constitutive stiffness via atomic write view."""

    _grid_mass: GMemRead[F32]
    _grid_k: GMemRead[F32]
    _p_in: GMemRead[F32]
    _ap_atomic: GMemAtomicWrite[F32]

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

    def scatter_grid_dof(self, dof_idx: IndexLike, dt2: float) -> None:
        val = (self._grid_mass.load(dof_idx) + dt2 * self._grid_k.load(dof_idx)) * self._p_in.load(
            dof_idx
        )
        self._ap_atomic.atomic_add(val, dof_idx)
