"""OOP base class for CuTe DSL kernels with immutable spec & AOT/Graph hooks."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from kCuteDSL.core.spec import IndexModel, KernelSpec, LaunchConfig
from kCuteDSL.traits import AotExportable, GraphCapturable, StreamAware, traits

if TYPE_CHECKING:
    from kCuteDSL.aot.compiler import AotArtifact, AotCompiler, AotSpec
    from kCuteDSL.types import CuteStreamLike


def lightweight_kernel[K: type[CuteKernel[Any]]](cls: K) -> K:
    """Opt-in marker allowing a compact (<=120-line) utility ``Spec`` + ``Kernel`` in one file.

    All capability, trait, stream, Graph, and AOT rules remain strictly enforced; only
    the ``KC505`` multi-file split between ``spec.py`` and ``kernel.py`` is relaxed.
    """
    cls.__kcutedsl_lightweight__ = True  # type: ignore[attr-defined]
    return cls


def common_kernel[F](fn: F) -> F:
    """Explicitly declare a shared top-level ``@cute.kernel`` / ``@cute.jit`` primitive.

    Permits a free-standing CuTe DSL kernel/JIT helper (typically in ``common.py``) without
    wrapping it in a ``CuteKernel`` class, while still enforcing all capability-view, typing,
    and CuTe DSL safety rules (``KC103``, ``KC302``, ``KC303``, ``KC504``, ``KA402``).
    """
    fn.__kcutedsl_common_kernel__ = True  # type: ignore[attr-defined]
    return fn


_FILLER_EXEMPT_REASONS = frozenset(
    {"ok", "todo", "fixme", "temp", "tmp", "hack", "bypass", "ignore", "later", "wip", "test"}
)


class _HostCommExemption:
    """Scoped exemption for ``KC401`` usable as either a decorator or a ``with`` block."""

    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        from kCuteDSL.traits import ConceptError

        cleaned = reason.strip()
        if len(cleaned) < 8 or cleaned.lower().strip(".! ") in _FILLER_EXEMPT_REASONS:
            raise ConceptError(
                f"allow_host_comm requires a concrete reason (>= 8 chars, non-filler), "
                f"got {reason!r}."
            )
        self.reason = cleaned

    def __call__[F](self, fn: F) -> F:
        fn.__kcutedsl_allow_host_comm__ = self.reason  # type: ignore[attr-defined]
        return fn

    def __enter__(self) -> _HostCommExemption:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def allow_host_comm(*, reason: str) -> _HostCommExemption:
    """Last-resort exemption for ``KC401`` (no host-device communication/sync).

    Avoid whenever possible — keep checks on-device and never use inside CUDA Graph capture.
    Prefer the narrowest ``with`` scope over decorating an entire method::

        with allow_host_comm(reason="read scalar residual norm outside CUDA Graph capture"):
            err = float(norm_buf.item())
    """
    return _HostCommExemption(reason)


@traits(StreamAware, GraphCapturable, AotExportable)
class CuteKernel[SpecT: KernelSpec](ABC):
    """OOP base class for all kCuteDSL kernels.

    Enforces:
    1. Immutable compile-time configuration via ``self.spec``.
    2. Separation of pure-Python coordinate/tiling algebra via ``build_index_model()``.
    3. Explicit symbolic AOT signature via ``aot_signature()``.
    4. Explicit stream-aware & CUDA-Graph-capturable launch contract.
    """

    _spec: SpecT

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        from kCuteDSL.traits import ConceptError

        concrete_bases = [
            b for b in cls.__bases__ if b.__name__ not in {"ABC", "Generic", "Protocol"}
        ]
        if len(concrete_bases) > 1:
            raise ConceptError(f"CuteKernel '{cls.__name__}' must use single inheritance.")
        if not cls.__name__.endswith("Kernel") and not cls.__name__.startswith("_"):
            raise ConceptError(f"CuteKernel subclass '{cls.__name__}' must end with 'Kernel'.")
        if "launch" in cls.__dict__:
            launch_fn = getattr(cls.__dict__["launch"], "__wrapped__", cls.__dict__["launch"])
            try:
                params = inspect.signature(launch_fn).parameters
            except (TypeError, ValueError):
                params = None
            if params is not None and "stream" not in params:
                raise ConceptError(
                    f"CuteKernel '{cls.__name__}.launch' must declare an explicit 'stream' arg."
                )

    def __init__(self, spec: SpecT) -> None:
        spec.validate()
        object.__setattr__(self, "_spec", spec)

    @property
    def spec(self) -> SpecT:
        return self._spec

    def build_index_model(self) -> IndexModel | None:
        """Optional pure-Python business index/partition model for CrossHair/Hypothesis."""
        return None

    @abstractmethod
    def aot_signature(self) -> AotSpec:
        """Declare symbolic tensor shapes, dtypes, alignments, and options for AOT."""

    @abstractmethod
    def launch_config(self, *args: Any, **kwargs: Any) -> LaunchConfig:
        """Compute validated CUDA launch geometry for concrete runtime shapes."""

    @abstractmethod
    def launch(self, *args: Any, stream: CuteStreamLike, **kwargs: Any) -> None:
        """Host/JIT launch entrypoint (decorated with ``@cute.jit`` in concrete kernels)."""

    @abstractmethod
    def kernel(self, *args: Any, **kwargs: Any) -> Any:
        """Device kernel entrypoint (decorated with ``@cute.kernel`` in concrete kernels)."""

    def compile_aot(self, compiler: AotCompiler | None = None, **kwargs: Any) -> AotArtifact:
        """Compile this kernel ahead-of-time using its declared ``aot_signature()``."""
        from kCuteDSL.aot.compiler import AotCompiler

        active_compiler = compiler or AotCompiler()
        return active_compiler.compile(self, **kwargs)
