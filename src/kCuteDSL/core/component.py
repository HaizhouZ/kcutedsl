"""Method-object base class separating behavior from passive data via typed references.

``KernelComponent[SpecT]`` enforces kCuteDSL's canonical data-vs-method separation:
- Passive data lives in ``KernelSpec``, ``@cute.struct`` Storage, and capability views
  (``GMemRead``, ``GMemWrite``, ``SMemProducer``, ``SMemConsumer``, ``RMemAccum``).
- Behavior lives in ``KernelComponent`` method objects that hold *read-only references*
  to data interfaces passed at construction, lowering to zero-overhead MLIR SSA values
  via the CuTe DSL ``DynamicExpression`` protocol.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any, Self

from kCuteDSL.core.spec import KernelSpec
from kCuteDSL.core.views import TensorViewBase, extract_mlir, rebuild_dynamic_object
from kCuteDSL.traits import ConceptError, DynamicExpr, NonAssignable, traits


@traits(NonAssignable, DynamicExpr)
class KernelComponent[SpecT: KernelSpec]:
    """Base class for stateless/reference-holding CuTe DSL method objects.

    Subclasses hold only:
    - ``self._spec``: immutable compile-time ``KernelSpec`` reference.
    - Private ``self._<name>`` attributes bound directly in ``__init__`` (normal
      attribute assignment works during ``__init__``; post-construction mutation
      raises ``ConceptError`` automatically via ``__init_subclass__``).

    MLIR lowering flattens held data references with zero device runtime overhead.
    """

    _spec: SpecT
    _refs: tuple[Any, ...]
    _frozen: bool

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cbases = [b for b in cls.__bases__ if b.__name__ not in {"ABC", "Generic", "Protocol"}]
        if len(cbases) > 1:
            raise ConceptError(f"KernelComponent '{cls.__name__}' must use single inheritance.")
        orig_init: Callable[..., None] | None = cls.__dict__.get("__init__")
        if orig_init is None or getattr(orig_init, "__kcutedsl_auto_freeze__", False):
            return

        @wraps(orig_init)
        def _wrapped_init(self: Any, *args: Any, **init_kwargs: Any) -> None:
            object.__setattr__(self, "_frozen", False)
            try:
                orig_init(self, *args, **init_kwargs)
                if not getattr(self, "_refs", ()):
                    auto_refs = tuple(
                        v
                        for k, v in self.__dict__.items()
                        if k.startswith("_")
                        and k not in {"_spec", "_refs", "_frozen"}
                        and isinstance(v, TensorViewBase)
                    )
                    object.__setattr__(self, "_refs", auto_refs)
            finally:
                object.__setattr__(self, "_frozen", True)

        _wrapped_init.__kcutedsl_auto_freeze__ = True  # type: ignore[attr-defined]
        cls.__init__ = _wrapped_init  # type: ignore[method-assign]

    def __init__(self, spec: SpecT, *refs: Any) -> None:
        spec.validate()
        object.__setattr__(self, "_spec", spec)
        object.__setattr__(self, "_refs", tuple(refs))
        if type(self) is KernelComponent:
            object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise ConceptError(
                f"{type(self).__name__} is NonAssignable: cannot mutate attribute '{name}' "
                "after construction."
            )
        object.__setattr__(self, name, value)

    @property
    def spec(self) -> SpecT:
        return self._spec

    @property
    def held_refs(self) -> tuple[Any, ...]:
        return self._refs

    def __extract_mlir_values__(self) -> list[Any]:
        values: list[Any] = []
        for ref in self._refs:
            values.extend(extract_mlir(ref))
        return values

    def __new_from_mlir_values__(self, values: list[Any]) -> Self:
        return rebuild_dynamic_object(self, "_refs", self._refs, values)
