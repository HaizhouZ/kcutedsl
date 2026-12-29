"""Separated PCG step method object holding borrowed GMEM capability references."""

from __future__ import annotations

from typing import Any

from examples.multidomain_sim.solver.pcg.spec import PcgSpec
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    KernelComponent,
    SMemConsumer,
    SMemProducer,
)
from kCuteDSL.types import F32, IndexLike


class PcgStepOp(KernelComponent[PcgSpec]):
    """In-place PCG state update (``x += alpha * p``, ``r -= alpha * Ap``) + SMEM staging."""

    _p_vec: GMemRead[F32]
    _ap_vec: GMemRead[F32]
    _diag_inv: GMemRead[F32]
    _x_rw: GMemReadWrite[F32]
    _r_rw: GMemReadWrite[F32]

    def __init__(
        self,
        spec: PcgSpec,
        p_vec: GMemRead[F32],
        ap_vec: GMemRead[F32],
        diag_inv: GMemRead[F32],
        x_rw: GMemReadWrite[F32],
        r_rw: GMemReadWrite[F32],
    ) -> None:
        super().__init__(spec)
        self._p_vec = p_vec
        self._ap_vec = ap_vec
        self._diag_inv = diag_inv
        self._x_rw = x_rw
        self._r_rw = r_rw

    def stage_rz_term(
        self, dof_idx: IndexLike, tidx: IndexLike, alpha: float, prod: SMemProducer[F32]
    ) -> None:
        """Update ``x`` and ``r`` in-place and stage ``r_new * (M^{-1} r_new)`` into SMEM."""
        p_val = self._p_vec.load(dof_idx)
        ap_val = self._ap_vec.load(dof_idx)
        x_new = self._x_rw.load(dof_idx) + alpha * p_val
        r_new = self._r_rw.load(dof_idx) - alpha * ap_val
        self._x_rw.store(x_new, dof_idx)
        self._r_rw.store(r_new, dof_idx)
        z_new = self._diag_inv.load(dof_idx) * r_new
        prod.store(r_new * z_new, tidx)

    def consume_reduction(self, tidx: IndexLike, cons: SMemConsumer[F32]) -> Any:
        """Read staged dot-product contribution through synchronized read-only SMEM view."""
        s_read = cons.as_read_view()
        return s_read.load(tidx)
