"""Separated FEM elasticity MatVec method object (holds borrowed references)."""

from __future__ import annotations

from examples.multidomain_sim.domains.fem.spec import FemSpec
from kCuteDSL.core import GMemAtomicWrite, GMemRead, KernelComponent
from kCuteDSL.types import F32, IndexLike


class FemMatVecOp(KernelComponent[FemSpec]):
    """Assembles FEM nodal inertia + elasticity into an atomic write view."""

    _mass: GMemRead[F32]
    _stiffness: GMemRead[F32]
    _p_in: GMemRead[F32]
    _ap_atomic: GMemAtomicWrite[F32]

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

    def scatter_dof(self, dof_idx: IndexLike, dt2: float) -> None:
        val = (self._mass.load(dof_idx) + dt2 * self._stiffness.load(dof_idx)) * self._p_in.load(
            dof_idx
        )
        self._ap_atomic.atomic_add(val, dof_idx)
