"""CUDA Graph capture and replay runner with trait, stream, and stale-workspace guardrails."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Any

from kCuteDSL.aot.stream import CudaStream, capture_scope
from kCuteDSL.contracts import ensure, host_contract
from kCuteDSL.traits import (
    ConceptError,
    GraphCapturable,
    LinearResource,
    MoveOnly,
    StreamAware,
    satisfies,
    traits,
)


class StaleGraphError(ConceptError):
    """Raised when replaying a CUDA Graph whose watched Workspace bindings changed."""


@traits(MoveOnly, LinearResource, StreamAware)
class CudaGraphRunner:
    """Safe, reusable CUDA Graph capture & replay controller for kCuteDSL kernels.

    Guarantees:
    - Target kernel/callable (when a ``CuteKernel``) satisfies ``GraphCapturable``.
    - Capture always executes on a dedicated non-default ``CudaStream``.
    - Warmup iterations run automatically prior to graph recording.
    - Host synchronization inside the capture block raises ``ConceptError``.
    - Watched ``KernelWorkspace`` instances are version-pinned at capture time;
      if any workspace commits a ``binding_change(...)`` before ``replay()``,
      replay either raises ``StaleGraphError`` or automatically recaptures.
    """

    def __init__(
        self,
        stream: CudaStream | None = None,
        *,
        warmup_iters: int = 3,
        auto_recapture: bool = False,
    ) -> None:
        if warmup_iters < 1:
            raise ValueError(f"warmup_iters must be >= 1, got {warmup_iters}")
        self._stream = stream
        self._warmup_iters = warmup_iters
        self._auto_recapture = auto_recapture
        self._graph: Any = None
        self._captured = False
        self._closed = False
        self._watched_workspaces: list[tuple[Any, int]] = []
        self._capture_fn: Callable[[CudaStream], None] | None = None
        self._capture_owner: Any | None = None

    @property
    def is_captured(self) -> bool:
        return self._captured and not self._closed

    @property
    def stream(self) -> CudaStream | None:
        return self._stream

    def watch_workspaces(self, *workspaces: Any) -> None:
        """Pin current ``binding_version`` of each workspace for stale-graph detection."""
        watched: list[tuple[Any, int]] = []
        for ws in workspaces:
            version = getattr(ws, "binding_version", None)
            if not isinstance(version, int):
                raise ConceptError(
                    f"Watched workspace {type(ws).__name__} must expose integer binding_version."
                )
            watched.append((ws, version))
        self._watched_workspaces = watched

    def is_stale(self) -> bool:
        """Return True if any watched workspace changed ``binding_version`` since capture."""
        return any(
            getattr(ws, "binding_version", -1) != captured_ver
            for ws, captured_ver in self._watched_workspaces
        )

    def assert_fresh(self) -> None:
        """Raise ``StaleGraphError`` if any watched workspace was rebound after capture."""
        for ws, captured_ver in self._watched_workspaces:
            current_ver = getattr(ws, "binding_version", -1)
            if current_ver != captured_ver:
                raise StaleGraphError(
                    f"Captured CUDA Graph is stale: {type(ws).__name__}.binding_version "
                    f"changed from {captured_ver} to {current_ver}. Re-capture or enable "
                    "auto_recapture=True."
                )

    def capture(
        self,
        launch_fn: Callable[[CudaStream], None],
        *,
        owner: Any | None = None,
        workspaces: Sequence[Any] = (),
        auto_recapture: bool | None = None,
    ) -> CudaGraphRunner:
        """Warm up and capture ``launch_fn(stream)`` into a CUDA Graph."""
        if self._closed:
            raise ConceptError("Cannot capture on a closed CudaGraphRunner.")
        if owner is not None and not satisfies(owner, GraphCapturable):
            raise ConceptError(
                f"{type(owner).__name__} does not satisfy the GraphCapturable trait."
            )
        if auto_recapture is not None:
            self._auto_recapture = auto_recapture

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch with CUDA is required for CudaGraphRunner.") from exc

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for CudaGraphRunner.capture().")

        if self._stream is None:
            self._stream = CudaStream.create()
        self._stream.require_non_default()

        torch_stream = self._stream.torch_stream
        if torch_stream is None:
            torch_stream = torch.cuda.ExternalStream(self._stream.handle)

        # Warm up kernel & AOT/JIT dispatch state before graph capture.
        with torch.cuda.stream(torch_stream):
            for _ in range(self._warmup_iters):
                launch_fn(self._stream)
        torch_stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch_stream), capture_scope():
            launch_fn(self._stream)

        self._graph = graph
        self._captured = True
        self._capture_fn = launch_fn
        self._capture_owner = owner
        self.watch_workspaces(*workspaces)
        return self

    @host_contract
    def replay(self, *, sync: bool = False) -> None:
        """Replay the captured CUDA Graph onto its capture stream."""
        if self._closed:
            raise ConceptError("Cannot replay a closed CudaGraphRunner.")
        if not self._captured or self._graph is None:
            raise ConceptError("CudaGraphRunner.replay() called before capture().")
        if self.is_stale():
            if self._auto_recapture and self._capture_fn is not None:
                watched = tuple(ws for ws, _ in self._watched_workspaces)
                self.capture(
                    self._capture_fn,
                    owner=self._capture_owner,
                    workspaces=watched,
                )
            else:
                self.assert_fresh()
        self._graph.replay()
        if sync and self._stream is not None:
            self._stream.synchronize()

    @ensure(lambda self: not self.is_captured, "closed runner must not remain captured")
    def close(self) -> None:
        """Release underlying CUDA Graph resources."""
        if not self._closed:
            self._graph = None
            self._captured = False
            self._closed = True
            self._watched_workspaces = []
            self._capture_fn = None
            self._capture_owner = None

    def __enter__(self) -> CudaGraphRunner:
        if self._closed:
            raise ConceptError("Cannot enter a closed CudaGraphRunner.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
