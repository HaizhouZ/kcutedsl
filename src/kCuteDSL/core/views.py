"""Zero-overhead OOP capability views & linear SMEM pipeline handles for CuTe DSL.

Every view implements CuTe DSL's ``DynamicExpression`` protocol
(``__extract_mlir_values__`` / ``__new_from_mlir_values__``) so wrappers compile
away to raw MLIR SSA values with zero device runtime overhead while enforcing
memory-space and read/write permissions at the interface boundary.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any, Self, final

from kCuteDSL.core.spec import MemorySpace
from kCuteDSL.traits import (
    Alignable,
    AsyncCopyDest,
    AsyncCopySource,
    ConceptError,
    Copyable,
    DynamicExpr,
    LinearResource,
    MoveOnly,
    NonAssignable,
    Readable,
    ReadWritable,
    Sliceable,
    Tileable,
    Writable,
    traits,
)


def _import_cutlass() -> tuple[Any, Any]:
    try:
        import cutlass
        import cutlass.cute as cute
    except ImportError as exc:
        raise RuntimeError(
            "nvidia-cutlass-dsl is required for CuTe DSL tensor/MLIR operations. "
            "Install with: uv sync --extra cuda"
        ) from exc
    return cutlass, cute


def extract_mlir(value: Any) -> list[Any]:
    if hasattr(value, "__extract_mlir_values__"):
        return list(value.__extract_mlir_values__())
    import importlib.util

    if importlib.util.find_spec("cutlass") is not None:
        import cutlass

        extracted = list(cutlass.extract_mlir_values(value))
        if extracted:
            return extracted
        is_dyn_fn = getattr(cutlass, "is_dynamic_expression", None)
        if callable(is_dyn_fn) and is_dyn_fn(value):
            return extracted
    return [value]


def _reconstruct_mlir(template: Any, values: list[Any]) -> Any:
    if hasattr(template, "__new_from_mlir_values__"):
        return template.__new_from_mlir_values__(values)
    import importlib.util

    if importlib.util.find_spec("cutlass") is not None:
        import cutlass

        is_dyn_fn = getattr(cutlass, "is_dynamic_expression", None)
        if hasattr(cutlass, "new_from_mlir_values") and (
            type(template).__module__.startswith("cutlass")
            or (callable(is_dyn_fn) and is_dyn_fn(template))
        ):
            return cutlass.new_from_mlir_values(template, values)
    return values[0] if len(values) == 1 else template


def rebuild_dynamic_object[T](
    obj: T,
    items_attr: str,
    items: tuple[Any, ...],
    values: list[Any],
) -> T:
    """Shared CuTe MLIR reconstruction helper for ``KernelComponent`` and ``KernelWorkspace``."""
    offset = 0
    rebuilt_items: list[Any] = []
    item_map: dict[int, Any] = {}
    for item in items:
        count = len(extract_mlir(item))
        chunk = list(values[offset : offset + count])
        offset += count
        rebuilt = _reconstruct_mlir(item, chunk)
        rebuilt_items.append(rebuilt)
        item_map[id(item)] = rebuilt

    clone = object.__new__(type(obj))
    for attr_name, attr_val in vars(obj).items():
        if attr_name == items_attr:
            object.__setattr__(clone, items_attr, tuple(rebuilt_items))
        elif id(attr_val) in item_map:
            object.__setattr__(clone, attr_name, item_map[id(attr_val)])
        else:
            object.__setattr__(clone, attr_name, attr_val)
    return clone


class TensorViewBase[ElementT]:
    """Private base for zero-overhead CuTe tensor capability wrappers."""

    memory_space: MemorySpace = MemorySpace.GMEM

    def __init__(self, tensor: Any, *, alignment_bytes: int = 16) -> None:
        if alignment_bytes <= 0 or (alignment_bytes & (alignment_bytes - 1)) != 0:
            raise ValueError(
                f"alignment_bytes must be a positive power of two, got {alignment_bytes}"
            )
        self._tensor = tensor
        self._alignment_bytes = alignment_bytes

    @property
    def alignment_bytes(self) -> int:
        return self._alignment_bytes

    @final
    def __extract_mlir_values__(self) -> list[Any]:
        return extract_mlir(self._tensor)

    def __new_from_mlir_values__(self, values: list[Any]) -> Self:
        if not values:
            return type(self)(self._tensor, alignment_bytes=self._alignment_bytes)
        reconstructed = _reconstruct_mlir(self._tensor, values)
        return type(self)(reconstructed, alignment_bytes=self._alignment_bytes)


class _TileableView[ElementT](TensorViewBase[ElementT]):
    """Single-inheritance helper adding ``tile()`` and ``slice()`` to tensor views."""

    def tile(self, tiler: Any, coord: Any) -> Self:
        _, cute = _import_cutlass()
        return type(self)(
            cute.local_tile(self._tensor, tiler, coord),
            alignment_bytes=self._alignment_bytes,
        )

    def slice(self, coord: Any) -> Self:
        return type(self)(self._tensor[coord], alignment_bytes=self._alignment_bytes)


class _LinearStageView[ElementT](TensorViewBase[ElementT]):
    """Single-inheritance base for linear SMEM stage handles (Producer / Consumer)."""

    memory_space = MemorySpace.SMEM
    _consume_verb: str = "consume"

    def __init__(
        self,
        tensor: Any,
        *,
        stage_index: int = 0,
        alignment_bytes: int = 128,
        on_done: Any = None,
    ) -> None:
        super().__init__(tensor, alignment_bytes=alignment_bytes)
        self._stage_index = stage_index
        self._on_done = on_done
        self._consumed = False

    @property
    def stage_index(self) -> int:
        return self._stage_index

    def _ensure_alive(self) -> None:
        if self._consumed:
            raise ConceptError(
                f"Use-after-{self._consume_verb} on linear handle {type(self).__name__}."
            )

    def _finish(self) -> None:
        self._ensure_alive()
        self._consumed = True
        if self._on_done is not None:
            self._on_done(self._stage_index)

    def __new_from_mlir_values__(self, values: list[Any]) -> Self:
        reconstructed = _reconstruct_mlir(self._tensor, values) if values else self._tensor
        return type(self)(
            reconstructed,
            stage_index=self._stage_index,
            alignment_bytes=self._alignment_bytes,
            on_done=self._on_done,
        )

    def __enter__(self) -> Self:
        self._ensure_alive()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._consumed:
            self._finish()


@traits(
    Copyable,
    NonAssignable,
    Readable,
    Tileable,
    Sliceable,
    Alignable,
    AsyncCopySource,
    DynamicExpr,
)
class GMemRead[ElementT](_TileableView[ElementT]):
    """Read-only view over Global Memory (GMEM)."""

    memory_space = MemorySpace.GMEM

    def load(self, coord: Any = None) -> Any:
        return self._tensor.load() if coord is None else self._tensor[coord]

    def async_copy_to(self, dst: SMemProducer[ElementT], copy_atom: Any = None) -> None:
        """Issue an async copy from this GMEM read view into an exclusive SMEM producer."""
        dst.async_copy_from(self, copy_atom=copy_atom)


@traits(MoveOnly, Writable, Tileable, Sliceable, Alignable, DynamicExpr)
class GMemWrite[ElementT](_TileableView[ElementT]):
    """Exclusive write-only view over Global Memory (GMEM)."""

    memory_space = MemorySpace.GMEM

    def store(self, value: Any, coord: Any = None) -> None:
        if coord is None:
            self._tensor.store(value)
        else:
            self._tensor[coord] = value


@traits(MoveOnly, ReadWritable, Tileable, Sliceable, Alignable, DynamicExpr)
class GMemReadWrite[ElementT](_TileableView[ElementT]):
    """Exclusive in-place read/write view over Global Memory (e.g. PCG ``x``, ``r``)."""

    memory_space = MemorySpace.GMEM

    def load(self, coord: Any = None) -> Any:
        return self._tensor.load() if coord is None else self._tensor[coord]

    def store(self, value: Any, coord: Any = None) -> None:
        if coord is None:
            self._tensor.store(value)
        else:
            self._tensor[coord] = value


@traits(Copyable, Writable, Alignable, DynamicExpr)
class GMemAtomicWrite[ElementT](TensorViewBase[ElementT]):
    """Shareable atomic-accumulation view over Global Memory (MPM P2G / FEM scatter)."""

    memory_space = MemorySpace.GMEM

    def atomic_add(self, value: Any, coord: Any) -> None:
        self._tensor[coord] = self._tensor[coord] + value


@traits(Copyable, NonAssignable, Readable, Tileable, Sliceable, Alignable, DynamicExpr)
class SMemReadView[ElementT](_TileableView[ElementT]):
    """Read-only view over a synchronized Shared Memory (SMEM) stage."""

    memory_space = MemorySpace.SMEM

    def load(self, coord: Any = None) -> Any:
        return self._tensor.load() if coord is None else self._tensor[coord]


@traits(MoveOnly, Writable, AsyncCopyDest, LinearResource, DynamicExpr)
class SMemProducer[ElementT](_LinearStageView[ElementT]):
    """Linear write-only handle for an SMEM pipeline stage during async fill."""

    _consume_verb = "commit"

    def __init__(
        self,
        tensor: Any,
        *,
        stage_index: int = 0,
        alignment_bytes: int = 128,
        on_commit: Any = None,
        on_done: Any = None,
    ) -> None:
        super().__init__(
            tensor,
            stage_index=stage_index,
            alignment_bytes=alignment_bytes,
            on_done=on_commit if on_commit is not None else on_done,
        )

    def async_copy_from(self, src: GMemRead[ElementT], copy_atom: Any = None) -> None:
        self._ensure_alive()
        _, cute = _import_cutlass()
        src_t = src._tensor  # kcutedsl: ignore=KC101 reason="internal view copy bridge"
        if copy_atom is None:
            cute.copy(src_t, self._tensor)
        else:
            cute.copy(copy_atom, src_t, self._tensor)

    def store(self, value: Any, coord: Any = None) -> None:
        self._ensure_alive()
        if coord is None:
            self._tensor.store(value)
        else:
            self._tensor[coord] = value

    def commit(self) -> None:
        """Finalize producer writes and hand off ownership of this SMEM stage."""
        self._finish()


@traits(MoveOnly, NonAssignable, Readable, LinearResource, DynamicExpr)
class SMemConsumer[ElementT](_LinearStageView[ElementT]):
    """Linear read-only handle for a synchronized SMEM pipeline stage."""

    _consume_verb = "release"

    def __init__(
        self,
        tensor: Any,
        *,
        stage_index: int = 0,
        alignment_bytes: int = 128,
        on_release: Any = None,
        on_done: Any = None,
    ) -> None:
        super().__init__(
            tensor,
            stage_index=stage_index,
            alignment_bytes=alignment_bytes,
            on_done=on_release if on_release is not None else on_done,
        )

    def as_read_view(self) -> SMemReadView[ElementT]:
        self._ensure_alive()
        return SMemReadView(self._tensor, alignment_bytes=self._alignment_bytes)

    def release(self) -> None:
        """Release read ownership so the pipeline stage may be recycled."""
        self._finish()


@traits(MoveOnly, ReadWritable, DynamicExpr)
class RMemAccum[ElementT](TensorViewBase[ElementT]):
    """Thread-private Register Memory (RMEM) fragment supporting read-modify-write."""

    memory_space = MemorySpace.RMEM

    def zero_(self) -> None:
        self._tensor.fill(0)

    def load_from(self, src: GMemRead[ElementT] | SMemReadView[ElementT]) -> None:
        _, cute = _import_cutlass()
        src_t = src._tensor  # kcutedsl: ignore=KC101 reason="internal view copy bridge"
        cute.copy(src_t, self._tensor)

    def mma[A, B](self, mma_atom: Any, a_view: SMemReadView[A], b_view: SMemReadView[B]) -> None:
        _, cute = _import_cutlass()
        a_t = a_view._tensor  # kcutedsl: ignore=KC101 reason="internal view mma bridge"
        b_t = b_view._tensor  # kcutedsl: ignore=KC101 reason="internal view mma bridge"
        cute.gemm(mma_atom, self._tensor, a_t, b_t, self._tensor)

    def store_to(self, dst: GMemWrite[ElementT]) -> None:
        _, cute = _import_cutlass()
        dst_t = dst._tensor  # kcutedsl: ignore=KC101 reason="internal view copy bridge"
        cute.copy(self._tensor, dst_t)


@traits(MoveOnly, LinearResource)
class SmemPipeline[ElementT]:
    """Typestate ring-buffer controller for multi-stage SMEM producer/consumer handshakes.

    Guarantees at the protocol level that:
    - A stage cannot be produced while full or while an uncommitted producer is active.
    - A stage cannot be consumed before a producer commits it, or while another consumer is active.
    - Every stage index wraps cleanly modulo ``num_stages``.
    """

    def __init__(self, stages: tuple[Any, ...], *, alignment_bytes: int = 128) -> None:
        assert len(stages) >= 1, "SmemPipeline requires at least 1 stage"
        self._stages = stages
        self._num_stages = len(stages)
        self._alignment_bytes = alignment_bytes
        self._produce_idx = 0
        self._consume_idx = 0
        self._ready_count = 0
        self._active_producer = False
        self._active_consumer = False

    @property
    def num_stages(self) -> int:
        return self._num_stages

    @property
    def ready_count(self) -> int:
        return self._ready_count

    @property
    def has_active_producer(self) -> bool:
        return self._active_producer

    @property
    def has_active_consumer(self) -> bool:
        return self._active_consumer

    def can_produce(self) -> bool:
        return (not self._active_producer) and (self._ready_count < self._num_stages)

    def can_consume(self) -> bool:
        return (not self._active_consumer) and (self._ready_count > 0)

    def produce(self) -> SMemProducer[ElementT]:
        if not self.can_produce():
            raise ConceptError(
                "Cannot acquire SMemProducer: pipeline is full or a producer is already active."
            )
        idx = self._produce_idx
        self._active_producer = True
        return SMemProducer(
            self._stages[idx],
            stage_index=idx,
            alignment_bytes=self._alignment_bytes,
            on_commit=self._on_commit,
        )

    def consume(self) -> SMemConsumer[ElementT]:
        if not self.can_consume():
            raise ConceptError(
                "Cannot acquire SMemConsumer: no committed stage ready or consumer already active."
            )
        idx = self._consume_idx
        self._active_consumer = True
        return SMemConsumer(
            self._stages[idx],
            stage_index=idx,
            alignment_bytes=self._alignment_bytes,
            on_release=self._on_release,
        )

    def _on_commit(self, stage_index: int) -> None:
        assert self._active_producer
        assert stage_index == self._produce_idx
        self._active_producer = False
        self._produce_idx = (self._produce_idx + 1) % self._num_stages
        self._ready_count += 1
        assert 0 <= self._ready_count <= self._num_stages

    def _on_release(self, stage_index: int) -> None:
        assert self._active_consumer
        assert stage_index == self._consume_idx
        self._active_consumer = False
        self._consume_idx = (self._consume_idx + 1) % self._num_stages
        self._ready_count -= 1
        assert 0 <= self._ready_count <= self._num_stages

    def close(self) -> None:
        """Assert no dangling producer/consumer handles remain at pipeline teardown."""
        if self._active_producer or self._active_consumer:
            raise ConceptError("Cannot close SmemPipeline with active producer/consumer handles.")
