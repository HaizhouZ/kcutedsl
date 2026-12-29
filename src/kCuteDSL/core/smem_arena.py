"""Compile-time typed Shared Memory (SMEM) Arena eliminating manual byte-offset arithmetic.

Provides deterministic aligned packing across named lifetime stages:
- Slices sharing a stage (or marked ``persistent=True``) are strictly disjoint.
- Slices belonging to mutually exclusive stages safely alias the scratch tail
  after all persistent slices, minimizing peak dynamic SMEM usage.
- ``verify_layout_with_z3()`` formally proves alignment, intra-stage zero overlap,
  and hardware SMEM capacity bounds via Z3 SMT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from kCuteDSL.contracts import ensure, host_contract, require
from kCuteDSL.traits import ConceptError, NonAssignable, TriviallyCopyable, traits

_DTYPE_BYTES: dict[str, int] = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float16": 2,
    "fp16": 2,
    "bfloat16": 2,
    "bf16": 2,
    "int16": 2,
    "float32": 4,
    "fp32": 4,
    "int32": 4,
    "uint32": 4,
    "float64": 8,
    "fp64": 8,
    "int64": 8,
    "uint64": 8,
}


@host_contract
@require(lambda offset, align_bytes: offset >= 0 and align_bytes > 0)
@require(lambda align_bytes: (align_bytes & (align_bytes - 1)) == 0)
@ensure(lambda offset, align_bytes, result: result >= offset and result % align_bytes == 0)
@ensure(lambda offset, align_bytes, result: result - offset < align_bytes)
def align_up(offset: int, align_bytes: int) -> int:
    """Round ``offset`` up to the next multiple of power-of-two ``align_bytes``."""
    return (offset + align_bytes - 1) & ~(align_bytes - 1)


@traits(TriviallyCopyable, NonAssignable)
@dataclass(frozen=True)
class SmemSliceSpec:
    """Compile-time declaration of a single typed slice inside an SMEM arena."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    align_bytes: int = 16
    stage: str = "default"
    persistent: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"SmemSliceSpec.name must be a valid identifier, got {self.name!r}")
        if self.dtype not in _DTYPE_BYTES:
            raise ValueError(f"Unsupported SMEM dtype {self.dtype!r}")
        if not self.shape or any(dim <= 0 for dim in self.shape):
            raise ValueError(f"SmemSliceSpec.shape must have positive dims, got {self.shape}")
        if self.align_bytes <= 0 or (self.align_bytes & (self.align_bytes - 1)) != 0:
            raise ValueError(f"align_bytes must be a positive power of two, got {self.align_bytes}")
        if not self.stage:
            raise ValueError("SmemSliceSpec.stage must be non-empty")

    @property
    def elem_bytes(self) -> int:
        return _DTYPE_BYTES[self.dtype]

    @property
    def num_elements(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.num_elements * self.elem_bytes


@traits(TriviallyCopyable, NonAssignable)
@dataclass(frozen=True)
class SmemPlacement:
    """Resolved byte placement of a slice inside a ``SmemArenaLayout``."""

    spec: SmemSliceSpec
    offset_bytes: int
    end_bytes: int

    @property
    def element_offset(self) -> int:
        """Exact offset in units of ``spec.dtype`` elements (guaranteed integral)."""
        if self.offset_bytes % self.spec.elem_bytes != 0:
            raise ConceptError(
                f"SMEM slice '{self.spec.name}' offset {self.offset_bytes} is not divisible "
                f"by element size {self.spec.elem_bytes}."
            )
        return self.offset_bytes // self.spec.elem_bytes


@traits(NonAssignable)
class SmemArenaLayout:
    """Deterministic, stage-aware dynamic Shared Memory layout planner."""

    def __init__(
        self,
        slices: tuple[SmemSliceSpec, ...],
        *,
        max_smem_bytes: int = 49152,
    ) -> None:
        if max_smem_bytes <= 0:
            raise ValueError(f"max_smem_bytes must be positive, got {max_smem_bytes}")
        names = [s.name for s in slices]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate SMEM slice names: {names}")

        self._slices = slices
        self._max_smem_bytes = max_smem_bytes
        self._placements: dict[str, SmemPlacement] = {}
        self._stage_peaks: dict[str, int] = {}

        # Pack persistent slices first so they never alias any stage-local slice.
        persistent_cursor = 0
        for sl in slices:
            if sl.persistent:
                effective_align = max(sl.align_bytes, sl.elem_bytes)
                start = align_up(persistent_cursor, effective_align)
                end = start + sl.nbytes
                self._placements[sl.name] = SmemPlacement(sl, start, end)
                persistent_cursor = end

        # Pack each stage starting at persistent_cursor; disjoint stages safely alias.
        stage_cursors: dict[str, int] = {}
        for sl in slices:
            if sl.persistent:
                continue
            cursor = stage_cursors.get(sl.stage, persistent_cursor)
            effective_align = max(sl.align_bytes, sl.elem_bytes)
            start = align_up(cursor, effective_align)
            end = start + sl.nbytes
            self._placements[sl.name] = SmemPlacement(sl, start, end)
            stage_cursors[sl.stage] = end

        self._stage_peaks = dict(stage_cursors)
        peak = max([persistent_cursor, *stage_cursors.values()], default=0)
        self._total_bytes = align_up(peak, 16) if peak > 0 else 0
        if self._total_bytes > self._max_smem_bytes:
            raise ConceptError(
                f"SmemArenaLayout requires {self._total_bytes} bytes, exceeding "
                f"max_smem_bytes={self._max_smem_bytes}."
            )

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def max_smem_bytes(self) -> int:
        return self._max_smem_bytes

    @property
    def placements(self) -> dict[str, SmemPlacement]:
        return dict(self._placements)

    @property
    def stage_peaks(self) -> dict[str, int]:
        return dict(self._stage_peaks)

    def placement(self, name: str) -> SmemPlacement:
        if name not in self._placements:
            raise KeyError(f"Unknown SMEM slice '{name}'.")
        return self._placements[name]

    def offset_bytes(self, name: str) -> int:
        return self.placement(name).offset_bytes

    def element_offset(self, name: str) -> int:
        return self.placement(name).element_offset

    def make_cute_tensor(self, name: str) -> Any:
        """Materialize a zero-overhead CuTe tensor over ``cute.arch.get_dyn_smem``."""
        import cutlass
        import cutlass.cute as cute

        pl = self.placement(name)
        dtype_map = {
            "bool": cutlass.Boolean,
            "int8": cutlass.Int8,
            "uint8": cutlass.Uint8,
            "float16": cutlass.Float16,
            "fp16": cutlass.Float16,
            "bfloat16": cutlass.BFloat16,
            "bf16": cutlass.BFloat16,
            "int16": cutlass.Int16,
            "float32": cutlass.Float32,
            "fp32": cutlass.Float32,
            "int32": cutlass.Int32,
            "uint32": cutlass.Uint32,
            "float64": cutlass.Float64,
            "fp64": cutlass.Float64,
            "int64": cutlass.Int64,
            "uint64": cutlass.Uint64,
        }
        cutlass_dtype = dtype_map[pl.spec.dtype]
        base = cute.arch.get_dyn_smem(cutlass_dtype) + pl.element_offset
        return cute.make_tensor(base, cute.make_layout(pl.spec.shape))

    def verify_with_z3(self) -> bool:
        """Formally prove alignment, intra-stage non-overlap, and capacity via Z3."""
        import z3

        placements = list(self._placements.values())
        solver = z3.Solver()
        violations: list[Any] = []

        # Check every placement satisfies alignment and capacity bounds.
        for pl in placements:
            off = z3.IntVal(pl.offset_bytes)
            end = z3.IntVal(pl.end_bytes)
            eff_align = max(pl.spec.align_bytes, pl.spec.elem_bytes)
            violations.append(off < 0)
            violations.append(end > self._max_smem_bytes)
            violations.append((off % eff_align) != 0)
            violations.append(end != off + pl.spec.nbytes)

        # Check every pair that can be live simultaneously is strictly disjoint.
        for i, a in enumerate(placements):
            for b in placements[i + 1 :]:
                co_live = a.spec.persistent or b.spec.persistent or (a.spec.stage == b.spec.stage)
                if co_live:
                    overlap = z3.And(a.offset_bytes < b.end_bytes, b.offset_bytes < a.end_bytes)
                    violations.append(overlap)

        if not violations:
            return True
        solver.add(z3.Or(*violations))
        return solver.check() == z3.unsat
