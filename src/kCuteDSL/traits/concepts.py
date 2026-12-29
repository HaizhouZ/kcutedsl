"""C++20-inspired Concepts & Type Traits for kCuteDSL."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import is_dataclass
from functools import wraps
from typing import Any, Protocol, TypeVar, runtime_checkable

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])


class ConceptError(TypeError):
    """Raised when a class or value fails a kCuteDSL concept / trait contract."""


class Trait:
    trait_name: str = "Trait"
    implies: tuple[type[Trait], ...] = ()
    conflicts_with: tuple[type[Trait], ...] = ()

    @classmethod
    def validate_class(cls, target: type[Any]) -> None:
        pass


class Copyable(Trait):
    trait_name = "Copyable"


class NonCopyable(Trait):
    trait_name = "NonCopyable"
    conflicts_with = (Copyable,)


class Movable(Trait):
    trait_name = "Movable"


class MoveOnly(Trait):
    trait_name = "MoveOnly"
    implies = (Movable, NonCopyable)
    conflicts_with = (Copyable,)


class Assignable(Trait):
    trait_name = "Assignable"


class NonAssignable(Trait):
    trait_name = "NonAssignable"
    conflicts_with = (Assignable,)


class TriviallyCopyable(Trait):
    trait_name = "TriviallyCopyable"
    implies = (Copyable, NonAssignable)
    conflicts_with = (NonCopyable, Assignable)

    @classmethod
    def validate_class(cls, target: type[Any]) -> None:
        params = getattr(target, "__dataclass_params__", None)
        if is_dataclass(target) and params is not None and not params.frozen:
            raise ConceptError(
                f"{target.__name__} declares TriviallyCopyable; use @dataclass(frozen=True)."
            )


class LinearResource(Trait):
    trait_name = "LinearResource"
    implies = (MoveOnly,)


class Readable(Trait):
    trait_name = "Readable"


class Writable(Trait):
    trait_name = "Writable"


class ReadWritable(Trait):
    trait_name = "ReadWritable"
    implies = (Readable, Writable, Assignable)


class Tileable(Trait):
    trait_name = "Tileable"


class Sliceable(Trait):
    trait_name = "Sliceable"


class Alignable(Trait):
    trait_name = "Alignable"


class AsyncCopySource(Trait):
    trait_name = "AsyncCopySource"
    implies = (Readable,)


class AsyncCopyDest(Trait):
    trait_name = "AsyncCopyDest"
    implies = (Writable,)


class DynamicExpr(Trait):
    trait_name = "DynamicExpr"

    @classmethod
    def validate_class(cls, target: type[Any]) -> None:
        if not (
            callable(getattr(target, "__extract_mlir_values__", None))
            and callable(getattr(target, "__new_from_mlir_values__", None))
        ):
            raise ConceptError(
                f"{target.__name__} declares DynamicExpr and must implement "
                "__extract_mlir_values__ and __new_from_mlir_values__."
            )


class StreamAware(Trait):
    trait_name = "StreamAware"


class GraphCapturable(Trait):
    trait_name = "GraphCapturable"
    implies = (StreamAware,)


class AotExportable(Trait):
    trait_name = "AotExportable"

    @classmethod
    def validate_class(cls, target: type[Any]) -> None:
        if not callable(getattr(target, "aot_signature", None)):
            raise ConceptError(f"{target.__name__} declares AotExportable without aot_signature().")


@runtime_checkable
class DynamicExprProtocol(Protocol):
    def __extract_mlir_values__(self) -> list[Any]: ...
    def __new_from_mlir_values__(self, values: list[Any]) -> Any: ...


@runtime_checkable
class TileableProtocol(Protocol):
    def tile(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class AlignableProtocol(Protocol):
    @property
    def alignment_bytes(self) -> int: ...


def expand_traits(declared: tuple[Any, ...]) -> frozenset[type[Trait]]:
    expanded: set[type[Trait]] = set()
    stack = list(declared)
    while stack:
        tr = stack.pop()
        if not (isinstance(tr, type) and issubclass(tr, Trait)):
            raise ConceptError(f"Expected Trait subclass, got {tr!r}")
        if tr not in expanded:
            expanded.add(tr)
            stack.extend(tr.implies)
    return frozenset(expanded)


def check_conflicts(trait_set: frozenset[type[Trait]], owner_name: str) -> None:
    for tr in trait_set:
        for conflict in tr.conflicts_with:
            if conflict in trait_set:
                raise ConceptError(
                    f"Conflicting traits on {owner_name}: "
                    f"{tr.trait_name} conflicts with {conflict.trait_name}."
                )


def _deleted_copy(self: Any, *args: Any, **kwargs: Any) -> Any:
    raise ConceptError(f"{type(self).__name__} is NonCopyable (copy is deleted).")


def _deleted_setitem(self: Any, key: Any, value: Any) -> Any:
    raise ConceptError(f"{type(self).__name__} is NonAssignable (item assignment is deleted).")


def traits(*declared_traits: type[Trait]) -> Callable[[type[T]], type[T]]:
    """Attach and enforce C++20-style traits on a class."""

    def decorator(cls: type[T]) -> type[T]:
        inherited = {
            t for base in cls.__mro__[1:] for t in getattr(base, "__kcutedsl_traits__", ())
        }
        full = expand_traits(tuple(inherited) + declared_traits)
        check_conflicts(full, cls.__name__)
        for tr in full:
            tr.validate_class(cls)
        cls.__kcutedsl_traits__ = full  # type: ignore[attr-defined]
        if NonCopyable in full:
            cls.__copy__ = _deleted_copy  # type: ignore[attr-defined]
            cls.__deepcopy__ = _deleted_copy  # type: ignore[attr-defined]
        if NonAssignable in full and "__setitem__" not in cls.__dict__:
            cls.__setitem__ = _deleted_setitem  # type: ignore[attr-defined]
        return cls

    return decorator


def get_traits(obj_or_cls: Any) -> frozenset[type[Trait]]:
    cls = obj_or_cls if isinstance(obj_or_cls, type) else type(obj_or_cls)
    return frozenset(t for base in cls.__mro__ for t in getattr(base, "__kcutedsl_traits__", ()))


def has_trait(obj_or_cls: Any, trait: type[Trait]) -> bool:
    return trait in get_traits(obj_or_cls)


def satisfies(obj_or_cls: Any, *required_traits: type[Trait]) -> bool:
    present = get_traits(obj_or_cls)
    return all(tr in present for tr in required_traits)


def static_assert(condition: bool, message: str = "Static concept assertion failed") -> None:
    if not condition:
        raise ConceptError(message)


def requires(*required_traits: type[Trait]) -> Callable[[F], F]:
    """C++20-style ``requires`` constraint for methods or functions."""

    def decorator(fn: F) -> F:
        fn.__kcutedsl_requires__ = required_traits  # type: ignore[attr-defined]

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            target = args[0] if args else next(iter(kwargs.values()), None)
            if target is not None and not satisfies(target, *required_traits):
                missing = [t.trait_name for t in required_traits if not has_trait(target, t)]
                raise ConceptError(
                    f"{fn.__qualname__} requires traits {missing} on {type(target).__name__}."
                )
            return fn(*args, **kwargs)

        wrapper.__kcutedsl_requires__ = required_traits  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    return decorator


TRAIT_BY_NAME: dict[str, type[Trait]] = {
    t.trait_name: t
    for t in (
        Copyable,
        NonCopyable,
        Movable,
        MoveOnly,
        Assignable,
        NonAssignable,
        TriviallyCopyable,
        LinearResource,
        Readable,
        Writable,
        ReadWritable,
        Tileable,
        Sliceable,
        Alignable,
        AsyncCopySource,
        AsyncCopyDest,
        DynamicExpr,
        StreamAware,
        GraphCapturable,
        AotExportable,
    )
}
