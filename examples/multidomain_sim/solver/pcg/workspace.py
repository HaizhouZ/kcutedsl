"""Owned private/public workspaces for the physics-agnostic PCG solver."""

from __future__ import annotations

from examples.multidomain_sim.solver.pcg.spec import PcgSpec
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    KernelWorkspace,
    SmemWorkspace,
    public_access,
)
from kCuteDSL.types import F32, CuteTensorLike


class PcgWorkspace(KernelWorkspace[PcgSpec]):
    """Exclusive MoveOnly owner of PCG vector state (read-only p/Ap/diag_inv, in-place x/r)."""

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

    @public_access
    def p_read(self) -> GMemRead[F32]:
        return self._p_vec

    @public_access
    def ap_read(self) -> GMemRead[F32]:
        return self._ap_vec

    @public_access
    def diag_inv_read(self) -> GMemRead[F32]:
        return self._diag_inv

    @public_access
    def x_readwrite(self) -> GMemReadWrite[F32]:
        return self._x_rw

    @public_access
    def r_readwrite(self) -> GMemReadWrite[F32]:
        return self._r_rw


class PcgSmemWorkspace(SmemWorkspace[PcgSpec, F32]):
    """Exclusive MoveOnly + LinearResource SMEM workspace for PCG dot-product reductions."""

    def __init__(self, spec: PcgSpec, stages: tuple[CuteTensorLike, ...]) -> None:
        super().__init__(spec, stages, alignment_bytes=spec.align_bytes)
