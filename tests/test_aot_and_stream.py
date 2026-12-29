"""Tests for AOT specifications, fingerprinting, CudaStream, and CudaGraphRunner guardrails."""

from __future__ import annotations

import pytest
from examples.vec_add import VecAddKernel, VecAddSpec

from kCuteDSL.aot import (
    AOT_REGISTRY,
    AotCompiler,
    AotSpec,
    CudaGraphRunner,
    CudaStream,
    SymbolicTensorSpec,
    SymDim,
    is_graph_capturing,
)
from kCuteDSL.aot.stream import capture_scope
from kCuteDSL.traits import ConceptError


def test_cuda_stream_explicit_non_default_and_capture_sync_guard() -> None:
    default_st = CudaStream(0)
    assert default_st.is_default is True
    with pytest.raises(ConceptError, match="non-default"):
        default_st.require_non_default()

    custom_st = CudaStream(0x1234)
    assert custom_st.is_default is False
    custom_st.require_non_default()

    assert is_graph_capturing() is False
    with capture_scope():
        assert is_graph_capturing() is True
        with pytest.raises(ConceptError, match="forbidden during CUDA Graph capture"):
            custom_st.synchronize()
    assert is_graph_capturing() is False


def test_aot_spec_validation_and_deterministic_fingerprint() -> None:
    kernel_a = VecAddKernel(VecAddSpec(threads_per_block=128, vec_width=4))
    kernel_b = VecAddKernel(VecAddSpec(threads_per_block=128, vec_width=4))
    kernel_c = VecAddKernel(VecAddSpec(threads_per_block=256, vec_width=4))

    sig_a = kernel_a.aot_signature()
    sig_b = kernel_b.aot_signature()
    sig_c = kernel_c.aot_signature()

    assert sig_a.compile_options_str() == "--enable-tvm-ffi"
    assert sig_a.fingerprint(kernel_a) == sig_b.fingerprint(kernel_b)
    assert sig_a.fingerprint(kernel_a) != sig_c.fingerprint(kernel_c)
    assert "vec_add" in AOT_REGISTRY


def test_aot_spec_rejects_duplicate_names_and_bad_align() -> None:
    with pytest.raises(AssertionError, match="power of two"):
        SymbolicTensorSpec("a", "float32", (SymDim("N"),), assumed_align=12)

    with pytest.raises(AssertionError, match="Duplicate tensor names"):
        AotSpec(
            name="dup",
            tensors=(
                SymbolicTensorSpec("a", "float32", (16,)),
                SymbolicTensorSpec("a", "float32", (16,)),
            ),
        )


def test_graph_runner_enforces_graph_capturable_trait() -> None:
    class NonCapturable:
        pass

    with CudaGraphRunner() as runner:
        with pytest.raises(ConceptError, match="GraphCapturable"):
            runner.capture(lambda _st: None, owner=NonCapturable())

        with pytest.raises(ConceptError, match="before capture"):
            runner.replay()

    with pytest.raises(ConceptError, match="closed"):
        runner.replay()  # kcutedsl: ignore=KC203 reason="intentional post-close runtime check"


def test_aot_compiler_rejects_non_exportable_kernel() -> None:
    class NotAKernel:
        pass

    compiler = AotCompiler()
    with pytest.raises(ConceptError, match="AotExportable"):
        compiler.compile(NotAKernel())  # type: ignore[arg-type]
