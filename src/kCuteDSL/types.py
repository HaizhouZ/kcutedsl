"""Strong static element markers, nominal NewTypes, DType enum, and GPU boundary Protocols.

Brings Rust/C++20-grade static type safety to Python CuTe DSL with zero device
runtime overhead:
- Element markers (``F16``, ``BF16``, ``F32``, ``F64``, ``I32``, ``I64``, ...):
  distinguish ``GMemRead[F32]`` from ``GMemRead[F64]`` statically in basedpyright.
- ``DType(StrEnum)``: eliminates raw typo-prone dtype strings.
- Nominal ``NewType`` indices (``ByteOffset``, ``ElemOffset``, ``StageIndex``,
  ``TileIndex``, ``DofIndex``): prevents mixing byte offsets with element offsets.
- Boundary Protocols (``CuteTensorLike``, ``CuteStreamLike``, ``IndexLike``):
  eliminates bare ``Any`` from ``CuteKernel.launch()`` and ``kernel()`` signatures.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any, NewType, Protocol, runtime_checkable


class DType(StrEnum):
    """Strongly typed element dtype tags compatible with CuTe DSL and AOT specs."""

    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    INT8 = "int8"
    INT16 = "int16"
    INT32 = "int32"
    INT64 = "int64"
    UINT8 = "uint8"
    UINT32 = "uint32"
    UINT64 = "uint64"
    BOOL = "bool"
    POINTER = "pointer"


class ElementType:
    """Base phantom marker for strongly typed GPU tensor element parameters."""


class F16(ElementType):
    """Phantom element marker for IEEE-754 float16 tensors."""


class BF16(ElementType):
    """Phantom element marker for bfloat16 tensors."""


class F32(ElementType):
    """Phantom element marker for IEEE-754 float32 tensors."""


class F64(ElementType):
    """Phantom element marker for IEEE-754 float64 tensors."""


class I8(ElementType):
    """Phantom element marker for signed 8-bit integer tensors."""


class I16(ElementType):
    """Phantom element marker for signed 16-bit integer tensors."""


class I32(ElementType):
    """Phantom element marker for signed 32-bit integer tensors."""


class I64(ElementType):
    """Phantom element marker for signed 64-bit integer tensors."""


class U8(ElementType):
    """Phantom element marker for unsigned 8-bit integer tensors."""


class U32(ElementType):
    """Phantom element marker for unsigned 32-bit integer tensors."""


class U64(ElementType):
    """Phantom element marker for unsigned 64-bit integer tensors."""


class Bool(ElementType):
    """Phantom element marker for boolean mask/predicate tensors."""


class Ptr(ElementType):
    """Phantom element marker for raw opaque device pointers."""


# Zero-overhead nominal NewTypes preventing semantic integer mix-ups
ByteOffset = NewType("ByteOffset", int)
ElemOffset = NewType("ElemOffset", int)
StageIndex = NewType("StageIndex", int)
TileIndex = NewType("TileIndex", int)
DofIndex = NewType("DofIndex", int)
AlignmentBytes = NewType("AlignmentBytes", int)


@runtime_checkable
class CuteTensorLike(Protocol):
    """Structural protocol for raw host/device tensors accepted at ``launch()`` boundaries."""

    @property
    def shape(self) -> Any: ...

    def __getitem__(self, idx: Any) -> Any: ...

    def __setitem__(self, idx: Any, value: Any) -> None: ...


if TYPE_CHECKING:

    @runtime_checkable
    class CuteStreamLike(Protocol):
        """Static protocol for explicit CUDA stream handles (``CudaStream``, ``CUstream``, int)."""

        def __int__(self) -> int: ...
else:

    @runtime_checkable
    class CuteStreamLike(Protocol):
        """Runtime-compatible protocol for CuTe DSL ``@cute.jit`` stream annotations.

        Accepts ``CudaStream``, ``cuda.bindings.driver.CUstream``, and CuTe DSL's
        ``cutlass.runtime._FakeStream`` during AOT compilation.
        """


@runtime_checkable
class IndexLike(Protocol):
    """Structural protocol for device/host integer index expressions."""

    def __add__(self, other: Any) -> Any: ...

    def __sub__(self, other: Any) -> Any: ...

    def __mul__(self, other: Any) -> Any: ...

    def __floordiv__(self, other: Any) -> Any: ...

    def __mod__(self, other: Any) -> Any: ...

    def __lt__(self, other: Any) -> Any: ...


__all__ = [
    "BF16",
    "F16",
    "F32",
    "F64",
    "I8",
    "I16",
    "I32",
    "I64",
    "U8",
    "U32",
    "U64",
    "AlignmentBytes",
    "Bool",
    "ByteOffset",
    "CuteStreamLike",
    "CuteTensorLike",
    "DType",
    "DofIndex",
    "ElemOffset",
    "ElementType",
    "IndexLike",
    "Ptr",
    "StageIndex",
    "TileIndex",
]
