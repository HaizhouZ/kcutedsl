"""Compile-time DbC specification for TiledCopyKernel."""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.contracts import invariant
from kCuteDSL.core import KernelSpec


@invariant(lambda self: self.tile_m > 0 and self.tile_m % 16 == 0, "tile_m must be > 0, 16-aligned")
@invariant(lambda self: self.tile_n > 0 and self.tile_n % 16 == 0, "tile_n must be > 0, 16-aligned")
@invariant(
    lambda self: 32 <= self.threads_per_block <= 1024 and self.threads_per_block % 32 == 0,
    "threads_per_block must be warp-aligned in [32, 1024]",
)
@invariant(
    lambda self: self.tile_elems % self.threads_per_block == 0,
    "tile_elems must divide threads_per_block",
)
@invariant(lambda self: 1 <= self.num_stages <= 4, "num_stages must be in [1, 4]")
@invariant(
    lambda self: self.align_bytes in (16, 32, 64, 128),
    "align_bytes must be a power of two in [16, 128]",
)
@invariant(lambda self: self.elem_bytes in (2, 4), "elem_bytes must match fp16/bf16/fp32")
@invariant(
    lambda self: self.dtype in ("float16", "bfloat16", "float32"),
    "dtype must be float16, bfloat16, or float32",
)
@invariant(lambda self: self.smem_bytes <= 98304, "SMEM footprint exceeds 96 KiB safety budget")
@dataclass(frozen=True)
class TiledCopySpec(KernelSpec):
    """Immutable compile-time parameters for staged SMEM tiled copy (DbC-enforced)."""

    tile_m: int = 64
    tile_n: int = 64
    threads_per_block: int = 128
    num_stages: int = 2
    align_bytes: int = 128
    elem_bytes: int = 4
    dtype: str = "float32"

    @property
    def tile_elems(self) -> int:
        return self.tile_m * self.tile_n

    @property
    def smem_bytes(self) -> int:
        return self.num_stages * self.tile_elems * self.elem_bytes
