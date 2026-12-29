"""FEM 3-DOF elasticity domain DbC specification (fully isolated)."""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.contracts import invariant
from kCuteDSL.core import KernelSpec


@invariant(lambda self: self.num_nodes >= 1, "at least 1 FEM node required")
@invariant(
    lambda self: 32 <= self.threads_per_block <= 1024 and self.threads_per_block % 32 == 0,
    "threads_per_block must be warp-aligned in [32, 1024]",
)
@invariant(
    lambda self: self.align_bytes in (16, 32, 64, 128),
    "align_bytes must be a power of two in [16, 128]",
)
@invariant(lambda self: self.dtype in ("float32", "float64"), "dtype must be float32 or float64")
@dataclass(frozen=True)
class FemSpec(KernelSpec):
    """Compile-time specification for 3-DOF nodal FEM elasticity."""

    num_nodes: int = 8
    threads_per_block: int = 64
    align_bytes: int = 16
    dtype: str = "float32"

    @property
    def dof_count(self) -> int:
        return self.num_nodes * 3
