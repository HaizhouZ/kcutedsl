"""Explicit CUDA Stream and linear CUDA Event abstractions for CuTe DSL and CUDA Graphs."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from types import TracebackType
from typing import Any

from kCuteDSL.contracts import ensure, host_contract
from kCuteDSL.traits import (
    ConceptError,
    Copyable,
    LinearResource,
    MoveOnly,
    NonAssignable,
    StreamAware,
    traits,
)

_CAPTURE_STATE = threading.local()


def is_graph_capturing() -> bool:
    """Return True if the current thread is inside a kCuteDSL CUDA Graph capture block."""
    return bool(getattr(_CAPTURE_STATE, "capturing", False))


@contextmanager
def capture_scope() -> Generator[None]:
    prev = is_graph_capturing()
    _CAPTURE_STATE.capturing = True
    try:
        yield
    finally:
        _CAPTURE_STATE.capturing = prev


@traits(MoveOnly, LinearResource, StreamAware)
class CudaEvent:
    """Linear, stream-aware GPU synchronization event for multi-stream dependencies.

    Typestate lifecycle: ``INIT -> RECORDED -> WAITED/SYNCED -> CLOSED``.
    - ``record(stream)`` and ``wait(stream)`` are CUDA-Graph-safe device-side dependencies.
    - ``synchronize()`` is forbidden during CUDA Graph capture (raises ``ConceptError``).
    - Waiting before recording, or reusing after ``close()``, raises ``ConceptError``.
    """

    def __init__(self, *, enable_timing: bool = False, _torch_event: Any = None) -> None:
        self._enable_timing = enable_timing
        self._torch_event = _torch_event
        self._recorded_stream: CudaStream | None = None
        self._waited_streams: list[CudaStream] = []
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise ConceptError("Cannot use a closed CudaEvent.")

    @staticmethod
    def _load_driver() -> Any:
        try:
            import cuda.bindings.driver as cuda_driver
        except ImportError as exc:
            raise RuntimeError(
                "cuda-python (cuda.bindings.driver) is required for CudaEvent."
            ) from exc
        return cuda_driver

    @staticmethod
    def _check_cu(cuda_driver: Any, err: Any, op: str) -> None:
        if err != cuda_driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Driver error in {op}: {err}")

    def _get_or_create_cu_event(self) -> Any:
        if self._torch_event is not None:
            return self._torch_event
        cuda_driver = self._load_driver()
        flags = 0 if self._enable_timing else cuda_driver.CUevent_flags.CU_EVENT_DISABLE_TIMING
        err, ev = cuda_driver.cuEventCreate(flags)
        self._check_cu(cuda_driver, err, "cuEventCreate")
        self._torch_event = ev
        return ev

    @property
    def is_recorded(self) -> bool:
        return self._recorded_stream is not None and not self._closed

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def recorded_stream(self) -> CudaStream | None:
        return self._recorded_stream

    @host_contract
    @ensure(lambda self: self.is_recorded, "event must be recorded after record()")
    def record(self, stream: CudaStream) -> CudaEvent:
        """Record this event on ``stream`` (device-side, Graph-capture safe)."""
        self._ensure_open()
        cuda_driver = self._load_driver()
        ev = self._get_or_create_cu_event()
        cu_stream = cuda_driver.CUstream(stream.handle)
        (err,) = cuda_driver.cuEventRecord(ev, cu_stream)
        self._check_cu(cuda_driver, err, "cuEventRecord")
        self._recorded_stream = stream
        return self

    @host_contract
    def wait(self, stream: CudaStream) -> None:
        """Make ``stream`` wait on this recorded event without stalling the host."""
        self._ensure_open()
        if self._recorded_stream is None:
            raise ConceptError("CudaEvent.wait() called before record(stream).")
        cuda_driver = self._load_driver()
        cu_stream = cuda_driver.CUstream(stream.handle)
        (err,) = cuda_driver.cuStreamWaitEvent(cu_stream, self._torch_event, 0)
        self._check_cu(cuda_driver, err, "cuStreamWaitEvent")
        self._waited_streams.append(stream)

    def synchronize(self) -> None:
        """Block the host until this recorded event completes. Forbidden during Graph capture."""
        self._ensure_open()
        if is_graph_capturing():
            raise ConceptError(
                "Host synchronization (CudaEvent.synchronize) is forbidden during "
                "CUDA Graph capture."
            )
        if self._recorded_stream is None:
            raise ConceptError("CudaEvent.synchronize() called before record(stream).")
        cuda_driver = self._load_driver()
        (err,) = cuda_driver.cuEventSynchronize(self._torch_event)
        self._check_cu(cuda_driver, err, "cuEventSynchronize")

    def close(self) -> None:
        """Release this linear event handle."""
        if not self._closed:
            if self._torch_event is not None:
                cuda_driver = self._load_driver()
                (err,) = cuda_driver.cuEventDestroy(self._torch_event)
                self._torch_event = None
                self._check_cu(cuda_driver, err, "cuEventDestroy")
            self._recorded_stream = None
            self._waited_streams.clear()
            self._closed = True

    def __enter__(self) -> CudaEvent:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@traits(Copyable, NonAssignable, StreamAware)
class CudaStream:
    """Unified, explicit CUDA stream wrapper bridging PyTorch, cuda-python, and CuTe DSL.

    Avoids implicit legacy default stream (``0``) hazards during multi-stream
    execution and CUDA Graph capture.
    """

    def __init__(self, handle: int, *, torch_stream: Any = None) -> None:
        if handle < 0:
            raise ValueError(f"Invalid negative CUDA stream handle: {handle}")
        self._handle = int(handle)
        self._torch_stream = torch_stream

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def is_default(self) -> bool:
        return self._handle == 0

    @property
    def torch_stream(self) -> Any:
        return self._torch_stream

    @classmethod
    def from_raw(cls, stream_or_handle: Any) -> CudaStream:
        """Coerce a ``CudaStream``, ``torch.cuda.Stream``, ``CUstream``, or ``int``."""
        if isinstance(stream_or_handle, cls):
            return stream_or_handle
        if isinstance(stream_or_handle, int):
            return cls(stream_or_handle)
        cuda_stream_attr = getattr(stream_or_handle, "cuda_stream", None)
        if isinstance(cuda_stream_attr, int):
            return cls(cuda_stream_attr, torch_stream=stream_or_handle)
        try:
            return cls(int(stream_or_handle))
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Unsupported CUDA stream object: {stream_or_handle!r}") from exc

    @classmethod
    def current(cls, device: Any = None) -> CudaStream:
        """Wrap the active PyTorch CUDA stream on ``device``."""
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for CudaStream.current().") from exc
        st = torch.cuda.current_stream(device=device)
        return cls(int(st.cuda_stream), torch_stream=st)

    @classmethod
    def create(cls, device: Any = None, *, priority: int = 0) -> CudaStream:
        """Allocate a dedicated non-default CUDA stream via ``cuda.bindings.driver``."""
        dev_idx = 0 if device is None else int(device)
        try:
            import cuda.bindings.driver as cuda_driver
        except ImportError as exc:
            raise RuntimeError(
                "cuda-python (cuda.bindings.driver) is required for CudaStream.create()."
            ) from exc
        err, cur_ctx = cuda_driver.cuCtxGetCurrent()
        if err != cuda_driver.CUresult.CUDA_SUCCESS or cur_ctx is None or int(cur_ctx) == 0:
            (err,) = cuda_driver.cuInit(0)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"CUDA Driver error in cuInit: {err}")
            err, cu_dev = cuda_driver.cuDeviceGet(dev_idx)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"CUDA Driver error in cuDeviceGet: {err}")
            err, ctx = cuda_driver.cuDevicePrimaryCtxRetain(cu_dev)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"CUDA Driver error in cuDevicePrimaryCtxRetain: {err}")
            (err,) = cuda_driver.cuCtxSetCurrent(ctx)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"CUDA Driver error in cuCtxSetCurrent: {err}")
        if priority != 0:
            err, st = cuda_driver.cuStreamCreateWithPriority(0, priority)
        else:
            err, st = cuda_driver.cuStreamCreate(0)
        if err != cuda_driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Driver error in cuStreamCreate: {err}")
        return cls(int(st))

    def require_non_default(self) -> None:
        """Reject legacy default stream ``0`` where non-default streams are required."""
        if self.is_default:
            raise ConceptError(
                "CUDA Graph capture requires an explicit non-default CudaStream "
                "(create one with CudaStream.create())."
            )

    @host_contract
    @ensure(lambda result: result.is_recorded)
    def record_event(self, event: CudaEvent | None = None) -> CudaEvent:
        """Record ``event`` (or a newly created ``CudaEvent``) onto this stream."""
        ev = event if event is not None else CudaEvent()
        return ev.record(self)

    @host_contract
    def wait_event(self, event: CudaEvent) -> None:
        """Enqueue a device-side wait on ``event`` (safe during CUDA Graph capture)."""
        event.wait(self)

    def to_cute_stream(self) -> Any:
        """Convert to a ``CUstream`` handle accepted by CuTe DSL ``@cute.jit``."""
        try:
            import cuda.bindings.driver as cuda_driver
        except ImportError as exc:
            raise RuntimeError(
                "cuda-python (cuda.bindings.driver) is required for CudaStream.to_cute_stream()."
            ) from exc
        return cuda_driver.CUstream(self._handle)

    def synchronize(self) -> None:
        """Synchronize this stream. Forbidden during CUDA Graph capture."""
        if is_graph_capturing():
            raise ConceptError(
                "Host synchronization (CudaStream.synchronize) is forbidden during "
                "CUDA Graph capture."
            )
        try:
            import cuda.bindings.driver as cuda_driver
        except ImportError as exc:
            raise RuntimeError(
                "cuda-python (cuda.bindings.driver) is required for CudaStream.synchronize()."
            ) from exc
        (err,) = cuda_driver.cuStreamSynchronize(cuda_driver.CUstream(self._handle))
        if err != cuda_driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Driver error in cuStreamSynchronize: {err}")

    def __int__(self) -> int:
        return self._handle

    def __repr__(self) -> str:
        return f"CudaStream(handle=0x{self._handle:x})"
