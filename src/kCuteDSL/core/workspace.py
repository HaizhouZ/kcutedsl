"""Workspace data-ownership, Lifetime scopes, and transactional binding management.

Separates owned data (``KernelWorkspace``, ``SmemWorkspace``) from behavior
(``KernelComponent``):
- All raw tensors, scratchpad allocations, and SMEM stage buffers are strictly
  ``private`` (``self._*``) inside a ``MoveOnly`` workspace owner.
- External method objects (``KernelComponent``, ``CuteKernel``) access data ONLY
  through ``@public_access`` methods returning narrow capability views
  (``GMemRead``, ``GMemWrite``, ``SMemProducer``, ``SMemConsumer``, ``SMemReadView``).
- Host binding updates execute inside ``binding_change(*owners)`` transactions
  with lifetime-scope validation (``WORLD`` / ``SOLVER`` / ``CAPTURE``) and
  automatic reverse-order rollback on failure (inspired by EnJade's StateRecord).
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from enum import StrEnum
from functools import wraps
from types import TracebackType
from typing import Any, ClassVar, Protocol, Self, final, runtime_checkable

from kCuteDSL.contracts import ensure, host_contract
from kCuteDSL.core.spec import KernelSpec
from kCuteDSL.core.views import (
    SMemConsumer,
    SmemPipeline,
    SMemProducer,
    TensorViewBase,
    extract_mlir,
    rebuild_dynamic_object,
)
from kCuteDSL.traits import (
    ConceptError,
    DynamicExpr,
    LinearResource,
    MoveOnly,
    traits,
)


class WorkspaceLifetime(StrEnum):
    """Host/device allocation lifetime scope for workspaces."""

    WORLD = "world"
    SOLVER = "solver"
    CAPTURE = "capture"


@runtime_checkable
class ManagedBinding(Protocol):
    """Transactional host binding owner supporting save / validate / rollback."""

    def save_bindings(self) -> dict[str, Any]: ...

    def restore_bindings(self, saved: dict[str, Any], /) -> None: ...

    def validate_bindings(self) -> None: ...


@contextmanager
def binding_change(*owners: Any) -> Generator[None]:
    """Atomically mutate host workspace bindings with reverse-order rollback on failure.

    Validates every owner after the ``with`` body without synchronizing the GPU.
    If the body or any ``validate_bindings()`` call raises, every owner's host
    references are restored to their pre-transaction snapshot in reverse order.
    """
    for owner in owners:
        if not isinstance(owner, ManagedBinding):
            raise ConceptError(f"{type(owner).__name__} does not implement ManagedBinding.")
    saved = [(owner, owner.save_bindings()) for owner in owners]
    try:
        yield
        for owner in owners:
            owner.validate_bindings()
        for owner in owners:
            bump = getattr(owner, "_bump_binding_version", None)
            if callable(bump):
                bump()
    except BaseException:
        for owner, snapshot in reversed(saved):
            owner.restore_bindings(snapshot)
        raise


@host_contract
def require_lifetime(workspace: Any, expected: WorkspaceLifetime) -> None:
    """Assert that ``workspace`` belongs to the required ``WorkspaceLifetime`` scope."""
    actual = getattr(workspace, "lifetime", None)
    if actual is not expected:
        raise ConceptError(
            f"{type(workspace).__name__} has lifetime {actual!r}, expected {expected!r}."
        )
    if isinstance(workspace, ManagedBinding):
        workspace.validate_bindings()


def public_access[F: Callable[..., Any]](fn: F) -> F:
    """Explicitly mark a Workspace capability accessor as part of the ``public`` interface."""
    if fn.__name__.startswith("_"):
        raise ConceptError(
            f"@public_access method '{fn.__name__}' must not have a private '_' prefix."
        )
    fn.__kcutedsl_visibility__ = "public"  # type: ignore[attr-defined]
    return fn


def private_member[F: Callable[..., Any]](fn: F) -> F:
    """Explicitly mark a helper method as ``private`` (must start with single ``_``)."""
    if not fn.__name__.startswith("_") or fn.__name__.startswith("__"):
        raise ConceptError(
            f"@private_member method '{fn.__name__}' must start with a single '_' prefix."
        )
    fn.__kcutedsl_visibility__ = "private"  # type: ignore[attr-defined]
    return fn


@traits(MoveOnly, DynamicExpr)
class KernelWorkspace[SpecT: KernelSpec]:
    """Exclusive ``MoveOnly`` owner of GMEM/scratchpad data for an operator.

    All underlying buffers MUST be stored in private ``self._*`` attributes and
    exposed solely via ``@public_access`` capability view accessors.

    Subclasses may declare ``lifetime=WorkspaceLifetime.WORLD|SOLVER|CAPTURE``
    and optional ``conditional="_opt_a _opt_b"`` private fields validated on
    ``validate_bindings()`` / ``binding_change(...)``.
    """

    lifetime: ClassVar[WorkspaceLifetime] = WorkspaceLifetime.SOLVER
    _declared_private_fields: ClassVar[frozenset[str]] = frozenset()
    _conditional_fields: ClassVar[frozenset[str]] = frozenset()

    _spec: SpecT
    _owned_views: tuple[Any, ...]

    def __init_subclass__(
        cls,
        *,
        lifetime: Any = None,
        conditional: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        cbases = [b for b in cls.__bases__ if b.__name__ not in {"ABC", "Generic", "Protocol"}]
        if len(cbases) > 1:
            raise ConceptError(f"KernelWorkspace '{cls.__name__}' must use single inheritance.")
        if not cls.__name__.endswith("Workspace") and not cls.__name__.startswith("_"):
            raise ConceptError(
                f"KernelWorkspace subclass '{cls.__name__}' must end with 'Workspace'."
            )
        if lifetime is not None:
            if not isinstance(lifetime, WorkspaceLifetime):
                raise ConceptError(f"{cls.__name__}: invalid lifetime {lifetime!r}")
            cls.lifetime = lifetime

        declared: set[str] = set()
        optional: set[str] = set(conditional.split())
        for base in cls.__mro__:
            if issubclass(base, KernelWorkspace) and base is not KernelWorkspace:
                declared.update(
                    k
                    for k in getattr(base, "__annotations__", {})
                    if k.startswith("_") and not k.startswith("__")
                )
                optional.update(getattr(base, "_conditional_fields", ()))
        if declared and (optional - declared):
            unknown = sorted(optional - declared)
            raise ConceptError(f"{cls.__name__}: unknown conditional private fields {unknown}")
        cls._declared_private_fields = frozenset(declared)
        cls._conditional_fields = frozenset(optional)

        orig_init: Callable[..., None] | None = cls.__dict__.get("__init__")
        if orig_init is not None and not getattr(orig_init, "__kcutedsl_auto_views__", False):

            @wraps(orig_init)
            def _wrapped_init(self: Any, *args: Any, **init_kwargs: Any) -> None:
                orig_init(self, *args, **init_kwargs)
                if not getattr(self, "_owned_views", ()):
                    auto_views = tuple(
                        v
                        for k, v in self.__dict__.items()
                        if k.startswith("_")
                        and k not in {"_spec", "_owned_views", "_binding_version"}
                        and isinstance(v, TensorViewBase)
                    )
                    self._owned_views = auto_views

            _wrapped_init.__kcutedsl_auto_views__ = True  # type: ignore[attr-defined]
            cls.__init__ = _wrapped_init  # type: ignore[method-assign]

    def __init__(self, spec: SpecT, *owned_views: Any) -> None:
        spec.validate()
        self._spec = spec
        self._owned_views = tuple(owned_views)
        self._binding_version = 0

    @property
    def spec(self) -> SpecT:
        return self._spec

    @property
    def binding_version(self) -> int:
        """Monotonic host binding revision bumped on each committed ``binding_change``."""
        return self._binding_version

    @final
    @ensure(lambda result: result >= 1, "committed binding version must be positive")
    def _bump_binding_version(self) -> int:
        self._binding_version += 1
        return self._binding_version

    def rebind(self, private_attr: str, value: Any) -> None:
        """Update a private ``self._*`` binding (intended for use inside ``binding_change``)."""
        if not private_attr.startswith("_") or private_attr.startswith("__"):
            raise ConceptError(f"rebind() requires a private '_*' attribute, got {private_attr!r}")
        setattr(self, private_attr, value)

    def unbind(self, private_attr: str) -> None:
        """Delete a private ``self._*`` binding (intended for use inside ``binding_change``)."""
        if not private_attr.startswith("_") or private_attr.startswith("__"):
            raise ConceptError(f"unbind() requires a private '_*' attribute, got {private_attr!r}")
        delattr(self, private_attr)

    @final
    def save_bindings(self) -> dict[str, Any]:
        """Snapshot current host references for ``binding_change(...)`` rollback."""
        return vars(self).copy()

    @final
    def restore_bindings(self, saved: dict[str, Any], /) -> None:
        """Restore host references in-place after a failed transaction."""
        vars(self).clear()
        vars(self).update(saved)

    def validate_bindings(self) -> None:
        """Validate spec and declared non-conditional private fields without GPU sync."""
        self._spec.validate()
        cls = type(self)
        if cls._declared_private_fields:
            required = cls._declared_private_fields - cls._conditional_fields
            missing = sorted(name for name in required if not hasattr(self, name))
            if missing:
                raise ConceptError(f"{cls.__name__} missing required private bindings: {missing}")

    def __extract_mlir_values__(self) -> list[Any]:
        values: list[Any] = []
        for view in self._owned_views:
            values.extend(extract_mlir(view))
        return values

    def __new_from_mlir_values__(self, values: list[Any]) -> Self:
        return rebuild_dynamic_object(self, "_owned_views", self._owned_views, values)


@traits(MoveOnly, LinearResource)
class SmemWorkspace[SpecT: KernelSpec, ElementT]:
    """Exclusive ``MoveOnly`` + ``LinearResource`` owner of device SMEM stage buffers.

    Holds private SMEM stage buffers and mediates all external access strictly
    through scoped ``SMemProducer`` (write-only) and ``SMemConsumer`` (read-only)
    capability handles.
    """

    lifetime: ClassVar[WorkspaceLifetime] = WorkspaceLifetime.CAPTURE

    _spec: SpecT
    _pipeline: SmemPipeline[ElementT]
    _closed: bool

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cbases = [b for b in cls.__bases__ if b.__name__ not in {"ABC", "Generic", "Protocol"}]
        if len(cbases) > 1:
            raise ConceptError(f"SmemWorkspace '{cls.__name__}' must use single inheritance.")
        if not cls.__name__.endswith("Workspace") and not cls.__name__.startswith("_"):
            raise ConceptError(
                f"SmemWorkspace subclass '{cls.__name__}' must end with 'Workspace'."
            )

    def __init__(
        self,
        spec: SpecT,
        stages: tuple[Any, ...],
        *,
        alignment_bytes: int = 128,
    ) -> None:
        spec.validate()
        self._spec = spec
        self._pipeline = SmemPipeline[ElementT](stages, alignment_bytes=alignment_bytes)
        self._closed = False

    @property
    def spec(self) -> SpecT:
        return self._spec

    @property
    def num_stages(self) -> int:
        return self._pipeline.num_stages

    @public_access
    def produce_stage(self) -> SMemProducer[ElementT]:
        """Borrow exclusive write-only ownership of the next SMEM stage."""
        if self._closed:
            raise ConceptError("Cannot borrow produce_stage() from a closed SmemWorkspace.")
        return self._pipeline.produce()

    @public_access
    def consume_stage(self) -> SMemConsumer[ElementT]:
        """Borrow read-only ownership of the next committed SMEM stage."""
        if self._closed:
            raise ConceptError("Cannot borrow consume_stage() from a closed SmemWorkspace.")
        return self._pipeline.consume()

    def close(self) -> None:
        """Finalize the SMEM workspace and assert zero dangling stage borrows."""
        if not self._closed:
            self._pipeline.close()
            self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise ConceptError("Cannot enter a closed SmemWorkspace.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
