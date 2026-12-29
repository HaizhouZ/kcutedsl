"""Physics-agnostic Jacobi-PCG solver DbC specification (zero domain dependencies)."""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.contracts import invariant
from kCuteDSL.core import KernelSpec


@invariant(
    lambda self: 32 <= self.threads_per_block <= 1024 and self.threads_per_block % 32 == 0,
    "threads_per_block must be warp-aligned in [32, 1024]",
)
@invariant(lambda self: 1 <= self.max_iters <= 512, "max_iters must be in [1, 512]")
@invariant(
    lambda self: self.align_bytes in (16, 32, 64, 128),
    "align_bytes must be a power of two in [16, 128]",
)
@invariant(lambda self: self.dtype in ("float32", "float64"), "dtype must be float32 or float64")
@dataclass(frozen=True)
class PcgSpec(KernelSpec):
    """Compile-time parameters for the unified matrix-free Jacobi-PCG solver."""

    threads_per_block: int = 64
    max_iters: int = 64
    align_bytes: int = 16
    dtype: str = "float32"

    @property
    def smem_bytes(self) -> int:
        return 2 * self.threads_per_block * 4
