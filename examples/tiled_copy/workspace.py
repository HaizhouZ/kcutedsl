"""Owned data workspace (private backing buffers + public capability views) for TiledCopy."""

from __future__ import annotations

from typing import Any

from examples.tiled_copy.spec import TiledCopySpec
from kCuteDSL.core import (
    GMemRead,
    GMemWrite,
    KernelWorkspace,
    SmemWorkspace,
    public_access,
)
from kCuteDSL.types import F32


class TiledCopyWorkspace(KernelWorkspace[TiledCopySpec]):
    """Exclusive MoveOnly owner of GMEM tensor bindings for TiledCopyKernel.

    All underlying views are strictly ``private`` (``self._*``); external method
    objects borrow access ONLY through ``@public_access`` capability methods.
    """

    def __init__(self, spec: TiledCopySpec, src: GMemRead[F32], dst: GMemWrite[F32]) -> None:
        super().__init__(spec)
        self._src = src
        self._dst = dst

    @public_access
    def src_read(self) -> GMemRead[F32]:
        """Borrow read-only GMEM capability view."""
        return self._src

    @public_access
    def dst_write(self) -> GMemWrite[F32]:
        """Borrow exclusive write-only GMEM capability view."""
        return self._dst


class TiledCopySmemWorkspace(SmemWorkspace[TiledCopySpec, F32]):
    """Exclusive MoveOnly + LinearResource owner of device SMEM stage buffers."""

    def __init__(self, spec: TiledCopySpec, stages: tuple[Any, ...]) -> None:
        super().__init__(spec, stages, alignment_bytes=spec.align_bytes)
