"""Separated method objects holding typed data references for TiledCopyKernel."""

from __future__ import annotations

from examples.tiled_copy.spec import TiledCopySpec
from kCuteDSL.core import (
    GMemRead,
    GMemWrite,
    KernelComponent,
    SMemConsumer,
    SMemProducer,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, IndexLike


class TiledCopyLoader(KernelComponent[TiledCopySpec]):
    """Method object holding an immutable spec ref + read-only GMEM data ref."""

    _src: GMemRead[F32]

    def __init__(self, spec: TiledCopySpec, src: GMemRead[F32]) -> None:
        super().__init__(spec)
        self._src = src

    @property
    def src(self) -> GMemRead[F32]:
        return self._src

    @cute.jit
    def load_tile(
        self,
        tile_coord: tuple[IndexLike, IndexLike],
        tidx: IndexLike,
        prod: SMemProducer[F32],
    ) -> None:
        """Cooperatively load a 2D GMEM tile into the exclusive SMEM producer handle."""
        g_tile = self._src.tile((self.spec.tile_m, self.spec.tile_n), tile_coord)
        total = self.spec.tile_m * self.spec.tile_n
        iters = total // self.spec.threads_per_block
        for step in cutlass.range_constexpr(iters):
            flat = tidx + step * self.spec.threads_per_block
            r = flat // self.spec.tile_n
            c = flat % self.spec.tile_n
            prod.store(g_tile.load((r, c)), (r, c))


class TiledCopyStorer(KernelComponent[TiledCopySpec]):
    """Method object holding an immutable spec ref + exclusive write-only GMEM data ref."""

    _dst: GMemWrite[F32]

    def __init__(self, spec: TiledCopySpec, dst: GMemWrite[F32]) -> None:
        super().__init__(spec)
        self._dst = dst

    @property
    def dst(self) -> GMemWrite[F32]:
        return self._dst

    @cute.jit
    def store_tile(
        self,
        tile_coord: tuple[IndexLike, IndexLike],
        tidx: IndexLike,
        cons: SMemConsumer[F32],
    ) -> None:
        """Cooperatively store a synchronized SMEM stage into GMEM via the write view."""
        g_tile = self._dst.tile((self.spec.tile_m, self.spec.tile_n), tile_coord)
        s_read = cons.as_read_view()
        total = self.spec.tile_m * self.spec.tile_n
        iters = total // self.spec.threads_per_block
        for step in cutlass.range_constexpr(iters):
            flat = tidx + step * self.spec.threads_per_block
            r = flat // self.spec.tile_n
            c = flat % self.spec.tile_n
            g_tile.store(s_read.load((r, c)), (r, c))
