"""Compile-time DbC specification for VecAddKernel."""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.contracts import invariant
from kCuteDSL.core import KernelSpec


@invariant(
    lambda self: 0 < self.threads_per_block <= 1024 and self.threads_per_block % 32 == 0,
    "threads_per_block must be a positive warp-aligned multiple <= 1024",
)
@invariant(lambda self: self.vec_width in (1, 2, 4, 8), "vec_width must be in (1, 2, 4, 8)")
@invariant(
    lambda self: self.align_bytes in (4, 8, 16, 32, 64, 128),
    "align_bytes must be a valid power of two in [4, 128]",
)
@invariant(
    lambda self: self.dtype in ("float16", "bfloat16", "float32"),
    "dtype must be float16, bfloat16, or float32",
)
@dataclass(frozen=True)
class VecAddSpec(KernelSpec):
    """Immutable compile-time parameters for 1D vectorized addition (DbC-enforced)."""

    threads_per_block: int = 128
    vec_width: int = 4
    align_bytes: int = 16
    dtype: str = "float32"

    @property
    def elems_per_block(self) -> int:
        return self.threads_per_block * self.vec_width
