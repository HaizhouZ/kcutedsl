"""Immutable kernel specifications, launch configs, and pure-Python index models."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, is_dataclass
from enum import StrEnum
from typing import Any

from kCuteDSL.contracts import ContractBase, invariant
from kCuteDSL.traits import ConceptError, NonAssignable, TriviallyCopyable, traits


class MemorySpace(StrEnum):
    """Hardware memory hierarchy tags used by capability views."""

    GMEM = "gmem"
    SMEM = "smem"
    RMEM = "rmem"
    TMEM = "tmem"


@invariant(
    lambda self: len(self.grid) == 3 and all(d > 0 for d in self.grid),
    "grid must be a 3-tuple of positive dimensions",
)
@invariant(
    lambda self: len(self.block) == 3 and all(d > 0 for d in self.block),
    "block must be a 3-tuple of positive dimensions",
)
@invariant(
    lambda self: 1 <= self.threads_per_block <= 1024,
    "threads per block must be in [1, 1024]",
)
@invariant(lambda self: self.smem_bytes >= 0, "smem_bytes must be non-negative")
@traits(TriviallyCopyable)
@dataclass(frozen=True)
class LaunchConfig(ContractBase):
    """Validated CUDA launch geometry and dynamic shared memory footprint."""

    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem_bytes: int = 0

    def validate(self) -> None:
        if len(self.grid) != 3:
            raise ValueError("grid must be a 3-tuple")
        if len(self.block) != 3:
            raise ValueError("block must be a 3-tuple")
        if not all(d > 0 for d in self.grid):
            raise ValueError("grid dimensions must be positive")
        if not all(d > 0 for d in self.block):
            raise ValueError("block dimensions must be positive")
        threads_per_block = self.block[0] * self.block[1] * self.block[2]
        if threads_per_block > 1024:
            raise ValueError("threads per block cannot exceed 1024")
        if self.smem_bytes < 0:
            raise ValueError("smem_bytes must be non-negative")
        assert 1 <= threads_per_block <= 1024
        assert self.smem_bytes >= 0

    @property
    def threads_per_block(self) -> int:
        return self.block[0] * self.block[1] * self.block[2]


@traits(TriviallyCopyable, NonAssignable)
@dataclass(frozen=True)
class KernelSpec(ContractBase):
    """Base class for compile-time CuTe DSL kernel specifications (DbC-enabled).

    Subclasses MUST be ``@dataclass(frozen=True)`` and declare compile-time
    invariants via ``@invariant(...)`` decorators and/or ``validate(self)``
    with pure-Python assertions (enforced by ``KC104`` and ``KA101``).
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cbases = [b for b in cls.__bases__ if b.__name__ not in {"ABC", "Generic", "Protocol"}]
        if len(cbases) > 1:
            raise ConceptError(f"KernelSpec '{cls.__name__}' must use single inheritance.")
        if not cls.__name__.endswith("Spec") and not cls.__name__.startswith("_"):
            raise ConceptError(f"KernelSpec subclass '{cls.__name__}' must end with 'Spec'.")
        if "__init__" in cls.__dict__:
            raise ConceptError(f"KernelSpec '{cls.__name__}' must not override __init__.")

    def __post_init__(self) -> None:
        params = getattr(type(self), "__dataclass_params__", None)
        if not is_dataclass(self) or params is None or not params.frozen:
            raise ConceptError(f"{type(self).__name__} must use @dataclass(frozen=True).")
        self.validate()

    def validate(self) -> None:
        """Optional imperative invariant hook (in addition to class ``@invariant`` contracts)."""

    def cache_key(self) -> str:
        """Deterministic SHA-256 hash of spec class name and canonical field values."""
        if not is_dataclass(self):
            raise ConceptError(f"{type(self).__name__} must be a frozen @dataclass.")
        params = getattr(type(self), "__dataclass_params__", None)
        if params is None or not params.frozen:
            raise ConceptError(f"{type(self).__name__} must use @dataclass(frozen=True).")
        payload = {
            "spec_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "fields": asdict(self),
        }
        canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


class IndexModel(ABC):
    """Pure-Python OOP base class for tiling, swizzle, and predication algebra.

    Keeping coordinate/offset math in an ``IndexModel`` subclass allows CrossHair
    (Z3 symbolic execution) and Hypothesis to verify every boundary and tail-tile
    condition directly without coupling to GPU launch boilerplate.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cbases = [b for b in cls.__bases__ if b.__name__ not in {"ABC", "Generic", "Protocol"}]
        if len(cbases) > 1:
            raise ConceptError(f"IndexModel '{cls.__name__}' must use single inheritance.")
        if not cls.__name__.endswith("IndexModel") and not cls.__name__.startswith("_"):
            raise ConceptError(f"IndexModel subclass '{cls.__name__}' must end with 'IndexModel'.")

    @abstractmethod
    def num_tiles(self, problem_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Return the tile grid dimensions for ``problem_shape``."""

    @abstractmethod
    def in_bounds(self, coord: tuple[int, ...], problem_shape: tuple[int, ...]) -> bool:
        """Return whether ``coord`` lies strictly inside ``problem_shape``."""


def check_launch_config_invariants(
    gx: int,
    gy: int,
    gz: int,
    bx: int,
    by: int,
    bz: int,
    smem_bytes: int,
) -> None:
    """CrossHair symbolic contract for ``LaunchConfig`` geometry invariants."""
    assert gx > 0
    assert gy > 0
    assert gz > 0
    assert bx > 0
    assert by > 0
    assert bz > 0
    assert bx * by * bz <= 1024
    assert smem_bytes >= 0

    cfg = LaunchConfig(grid=(gx, gy, gz), block=(bx, by, bz), smem_bytes=smem_bytes)
    cfg.validate()
    assert 1 <= cfg.threads_per_block <= 1024
    assert cfg.smem_bytes >= 0
