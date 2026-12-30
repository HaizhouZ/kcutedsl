"""Unified GPU differential & CUDA Graph equivalence verification helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from kCuteDSL.aot.graph import CudaGraphRunner
from kCuteDSL.aot.stream import CudaStream
from kCuteDSL.core import allow_host_comm


def assert_kernel_matches_ref(
    kernel_callable: Callable[..., Any],
    ref_callable: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    outputs: Sequence[Any] | None = None,
    stream: CudaStream | None = None,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> None:
    """Execute ``kernel_callable`` on an explicit ``CudaStream`` and verify vs reference."""
    import torch

    active_stream = stream or CudaStream.create()
    if outputs is not None:
        kernel_callable(*inputs, *outputs, stream=active_stream)
        actual_list = list(outputs)
    else:
        res = kernel_callable(*inputs, stream=active_stream)
        actual_list = list(res) if isinstance(res, tuple) else [res]

    with allow_host_comm(reason="host differential check waits for kernel output before assert"):
        active_stream.synchronize()

    expected = ref_callable(*inputs)
    expected_list = list(expected) if isinstance(expected, tuple) else [expected]
    assert len(actual_list) == len(expected_list), (
        f"Output count mismatch: kernel={len(actual_list)} vs ref={len(expected_list)}"
    )
    for idx, (act, exp) in enumerate(zip(actual_list, expected_list, strict=True)):
        torch.testing.assert_close(
            act,
            exp,
            rtol=rtol,
            atol=atol,
            msg=f"Differential check failed for output #{idx}",
        )


def assert_graph_capture_matches_eager(
    launch_fn: Callable[[CudaStream], None],
    output_buffer: Any,
    *,
    owner: Any | None = None,
    warmup_iters: int = 3,
    rtol: float = 0.0,
    atol: float = 0.0,
) -> None:
    """Prove that CUDA Graph capture + replay matches eager execution on a non-default stream.

    ``output_buffer`` may be a single device tensor or a sequence of output tensors.
    """
    import torch

    buffers = list(output_buffer) if isinstance(output_buffer, (list, tuple)) else [output_buffer]

    eager_stream = CudaStream.create()
    for buf in buffers:
        buf.zero_()
    launch_fn(eager_stream)
    with allow_host_comm(reason="host differential test snapshots eager output before capture"):
        eager_stream.synchronize()
    eager_snapshots = [buf.clone() for buf in buffers]

    for buf in buffers:
        buf.zero_()
    with CudaGraphRunner(warmup_iters=warmup_iters) as runner:
        runner.capture(launch_fn, owner=owner)
        for buf in buffers:
            buf.zero_()
        runner.replay(sync=True)

    for idx, (buf, snap) in enumerate(zip(buffers, eager_snapshots, strict=True)):
        torch.testing.assert_close(
            buf,
            snap,
            rtol=rtol,
            atol=atol,
            msg=f"CUDA Graph replay output #{idx} diverged from eager stream execution.",
        )
