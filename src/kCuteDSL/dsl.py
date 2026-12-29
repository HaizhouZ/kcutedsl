"""Typed facade for NVIDIA CUTLASS CuTe DSL (``cute`` and ``cutlass``).

Eliminates per-file ``try: import cutlass.cute`` fallback boilerplate and
``# type: ignore[attr-defined]`` annotations on ``self.kernel(...).launch(...)``:
- At runtime on CUDA hosts, ``cute`` and ``cutlass`` are the exact real
  ``cutlass.cute`` and ``cutlass`` module objects (zero wrapper overhead).
- On CPU-only hosts without ``nvidia-cutlass-dsl``, falls back cleanly to a
  lightweight no-op decorator placeholder so static/symbolic checks still import.
- Under ``basedpyright --strict``, ``@cute.kernel`` types methods as returning
  a ``_KernelLaunchable`` protocol exposing ``.launch(grid=..., block=..., stream=...)``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from kCuteDSL.types import CuteStreamLike

    class _KernelLaunchable(Protocol):
        def launch(
            self,
            *,
            grid: Any = ...,
            block: Any = ...,
            smem: Any = ...,
            stream: CuteStreamLike = ...,
            **kwargs: Any,
        ) -> None: ...

    class _CuteFacade(Protocol):
        def jit[**P, R](self, fn: Callable[P, R]) -> Callable[P, R]: ...

        def kernel[**P](self, fn: Callable[P, Any]) -> Callable[P, _KernelLaunchable]: ...

        def __getattr__(self, name: str) -> Any: ...

    cutlass: Any
    cute: _CuteFacade
else:
    try:
        import cutlass as _cutlass
        import cutlass.cute as _cute

        cutlass = _cutlass
        cute = _cute
    except ImportError:  # pragma: no cover
        cutlass = None

        class _CutePlaceholder:
            @staticmethod
            def jit(fn: Any) -> Any:
                return fn

            @staticmethod
            def kernel(fn: Any) -> Any:
                return fn

            def __getattr__(self, name: str) -> Any:
                raise RuntimeError(
                    f"cute.{name} requires nvidia-cutlass-dsl (install with: uv sync --extra cuda)."
                )

        cute = _CutePlaceholder()

__all__ = ["cute", "cutlass"]
