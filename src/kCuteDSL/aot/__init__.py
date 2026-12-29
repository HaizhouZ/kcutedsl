from __future__ import annotations

from kCuteDSL.aot.cli import build_parser as aot_build_parser, main as aot_main
from kCuteDSL.aot.compiler import (
    AOT_REGISTRY,
    AotArtifact,
    AotCompiler,
    AotSpec,
    SymbolicTensorSpec,
    SymDim,
    aot_kernel,
    resolve_kernel_variants,
    variants,
)
from kCuteDSL.aot.graph import CudaGraphRunner, StaleGraphError
from kCuteDSL.aot.stream import CudaEvent, CudaStream, is_graph_capturing
from kCuteDSL.aot.stubs import (
    generate_cmake_fragment,
    generate_pyi_stubs,
    write_cmake_fragment,
    write_pyi_stubs,
)

__all__ = [
    "AOT_REGISTRY",
    "AotArtifact",
    "AotCompiler",
    "AotSpec",
    "CudaEvent",
    "CudaGraphRunner",
    "CudaStream",
    "StaleGraphError",
    "SymDim",
    "SymbolicTensorSpec",
    "aot_build_parser",
    "aot_kernel",
    "aot_main",
    "generate_cmake_fragment",
    "generate_pyi_stubs",
    "is_graph_capturing",
    "resolve_kernel_variants",
    "variants",
    "write_cmake_fragment",
    "write_pyi_stubs",
]
