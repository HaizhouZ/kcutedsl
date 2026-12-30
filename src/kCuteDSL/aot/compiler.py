"""Automated Ahead-Of-Time (AOT) compilation, caching, C export, and dispatch for CuTe DSL."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from kCuteDSL.aot.graph import CudaGraphRunner
from kCuteDSL.aot.stream import CudaStream
from kCuteDSL.contracts import ContractBase, ensure, invariant
from kCuteDSL.traits import (
    AotExportable,
    ConceptError,
    StreamAware,
    TriviallyCopyable,
    satisfies,
    traits,
)

if TYPE_CHECKING:
    from kCuteDSL.core.kernel import CuteKernel

AccessMode = Literal["read", "write", "readwrite"]

_DTYPE_MAP: dict[str, str] = {
    "float16": "Float16",
    "fp16": "Float16",
    "bfloat16": "BFloat16",
    "bf16": "BFloat16",
    "float32": "Float32",
    "fp32": "Float32",
    "float64": "Float64",
    "fp64": "Float64",
    "int8": "Int8",
    "int16": "Int16",
    "int32": "Int32",
    "int64": "Int64",
    "uint8": "Uint8",
    "uint32": "Uint32",
    "uint64": "Uint64",
    "bool": "Boolean",
    "pointer": "Pointer",
}

StrideMode = Literal["compact", "dynamic_row_major"]


@invariant(lambda self: bool(self.name), "SymDim.name must be non-empty")
@invariant(lambda self: self.divisibility >= 1, "SymDim.divisibility must be >= 1")
@invariant(lambda self: self.min_value >= 1, "SymDim.min_value must be >= 1")
@traits(TriviallyCopyable)
@dataclass(frozen=True)
class SymDim(ContractBase):
    """Symbolic dynamic dimension lowered to ``cute.SymInt(divisibility=...)``."""

    name: str
    divisibility: int = 1
    min_value: int = 1

    def __post_init__(self) -> None:
        assert self.name, "SymDim.name must be non-empty"
        assert self.divisibility >= 1, "SymDim.divisibility must be >= 1"
        assert self.min_value >= 1, "SymDim.min_value must be >= 1"


@traits(TriviallyCopyable)
@dataclass(frozen=True)
class SymbolicTensorSpec:
    """AOT tensor signature entry describing dtype, static/symbolic shape, alignment, and access."""

    name: str
    dtype: str
    shape: tuple[int | SymDim, ...]
    assumed_align: int = 16
    access: AccessMode = "read"
    order: tuple[int, ...] | None = None
    optional: bool = False
    enabled: bool = True
    stride_mode: StrideMode = "compact"

    def __post_init__(self) -> None:
        assert self.name, "SymbolicTensorSpec.name must be non-empty"
        assert self.dtype in _DTYPE_MAP, f"Unsupported dtype {self.dtype!r}"
        if self.dtype != "pointer":
            assert len(self.shape) >= 1, "Tensor shape must be at least 1D"
            for dim in self.shape:
                if isinstance(dim, int):
                    assert dim > 0, f"Static dimension must be positive, got {dim}"
        assert self.assumed_align > 0, (
            f"assumed_align must be a positive power of two, got {self.assumed_align}"
        )
        assert (self.assumed_align & (self.assumed_align - 1)) == 0, (
            f"assumed_align must be a positive power of two, got {self.assumed_align}"
        )
        if not self.optional:
            assert self.enabled, "Non-optional tensor cannot have enabled=False"
        if self.order is not None:
            assert sorted(self.order) == list(range(len(self.shape))), (
                f"order must be a permutation of 0..{len(self.shape) - 1}"
            )


@invariant(lambda self: bool(self.name), "AotSpec.name must be non-empty")
@traits(TriviallyCopyable)
@dataclass(frozen=True)
class AotSpec(ContractBase):
    """Complete Ahead-Of-Time compilation contract for a ``CuteKernel``."""

    name: str
    tensors: tuple[SymbolicTensorSpec, ...]
    enable_tvm_ffi: bool = True
    export_c: bool = False
    extra_options: tuple[str, ...] = ()
    target_arch: str | None = None

    def __post_init__(self) -> None:
        assert self.name, "AotSpec.name must be non-empty"
        names = [t.name for t in self.tensors]
        assert len(names) == len(set(names)), f"Duplicate tensor names in AotSpec: {names}"

    def compile_options_str(self) -> str:
        opts: list[str] = []
        if self.enable_tvm_ffi:
            opts.append("--enable-tvm-ffi")
        opts.extend(self.extra_options)
        return " ".join(opts)

    @ensure(lambda result: len(result) == 24, "fingerprint must be 24 hex chars")
    def fingerprint(self, kernel: CuteKernel[Any]) -> str:
        """Content-addressed SHA-256 fingerprint for AOT artifact caching."""
        try:
            src = inspect.getsource(type(kernel))
        except OSError:
            src = f"{type(kernel).__module__}.{type(kernel).__qualname__}"
        payload = {
            "kernel_class": f"{type(kernel).__module__}.{type(kernel).__qualname__}",
            "spec_key": kernel.spec.cache_key(),
            "aot_spec": asdict(self),
            "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
        }
        canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:24]


class AotArtifact:
    """Compiled CuTe DSL AOT artifact with stream-aware & CUDA-Graph-safe dispatch."""

    def __init__(
        self,
        *,
        name: str,
        fingerprint: str,
        aot_spec: AotSpec,
        compiled_fn: Any,
        compiled_with_tvm_ffi: bool | None = None,
        c_header_path: Path | None = None,
        object_path: Path | None = None,
        shared_lib_path: Path | None = None,
    ) -> None:
        self.name = name
        self.fingerprint = fingerprint
        self.aot_spec = aot_spec
        self._compiled_fn = compiled_fn
        self._compiled_with_tvm_ffi = (
            aot_spec.enable_tvm_ffi if compiled_with_tvm_ffi is None else compiled_with_tvm_ffi
        )
        self.c_header_path = c_header_path
        self.object_path = object_path
        self.shared_lib_path = shared_lib_path

    def __call__(self, *tensors: Any, stream: CudaStream | Any | None = None) -> Any:
        """Dispatch the compiled kernel onto an explicit CUDA stream."""
        if len(tensors) != len(self.aot_spec.tensors):
            raise TypeError(
                f"AOT kernel '{self.name}' expects {len(self.aot_spec.tensors)} tensors, "
                f"got {len(tensors)}."
            )

        resolved_stream = CudaStream.current() if stream is None else CudaStream.from_raw(stream)
        cute_stream = resolved_stream.to_cute_stream()

        if self._compiled_with_tvm_ffi:
            return self._compiled_fn(*tensors, cute_stream)

        from cutlass.cute.runtime import from_dlpack

        converted: list[Any] = []
        for tensor, spec in zip(tensors, self.aot_spec.tensors, strict=True):
            if tensor is None:
                if not spec.optional:
                    raise TypeError(
                        f"AOT kernel '{self.name}' tensor '{spec.name}' is not optional."
                    )
                converted.append(None)
                continue
            if hasattr(tensor, "__dlpack__"):
                cute_t = from_dlpack(tensor, assumed_align=spec.assumed_align)
                has_sym = any(isinstance(dim, SymDim) for dim in spec.shape)
                if has_sym and hasattr(cute_t, "mark_layout_dynamic"):
                    leading_dim = spec.order[0] if spec.order is not None else len(spec.shape) - 1
                    cute_t = cute_t.mark_layout_dynamic(leading_dim=leading_dim)
                converted.append(cute_t)
            else:
                converted.append(tensor)
        return self._compiled_fn(*converted, cute_stream)

    def capture_graph(
        self,
        *tensors: Any,
        stream: CudaStream | Any | None = None,
        warmup_iters: int = 3,
        workspaces: Sequence[Any] = (),
        auto_recapture: bool = False,
    ) -> CudaGraphRunner:
        """Capture this AOT kernel invocation into a driver-backed ``CudaGraphRunner``."""
        resolved_stream = CudaStream.create() if stream is None else CudaStream.from_raw(stream)
        return CudaGraphRunner(
            stream=resolved_stream,
            warmup_iters=warmup_iters,
            auto_recapture=auto_recapture,
        ).capture(
            lambda st: self(*tensors, stream=st),
            workspaces=workspaces,
        )

    def export_c(
        self,
        output_dir: str | Path,
        *,
        function_prefix: str | None = None,
        build_shared: bool = False,
    ) -> tuple[Path, Path, Path | None]:
        """Export C header (``.h``), object file (``.o``), and optional shared library (``.so``)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        prefix = function_prefix or self.name
        file_stem = f"{self.name}_{self.fingerprint[:8]}"

        self._compiled_fn.export_to_c(
            file_path=str(out),
            file_name=file_stem,
            function_prefix=prefix,
        )
        header_path = out / f"{file_stem}.h"
        object_path = out / f"{file_stem}.o"
        shared_path: Path | None = None

        if build_shared:
            shared_path = out / f"lib{file_stem}.so"
            subprocess.run(
                ["cc", "-shared", "-fPIC", str(object_path), "-o", str(shared_path)],
                check=True,
            )

        self.c_header_path = header_path
        self.object_path = object_path
        self.shared_lib_path = shared_path
        return header_path, object_path, shared_path


class AotCompiler:
    """Automated AOT compilation & cache manager for ``CuteKernel`` subclasses."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self._cache: dict[str, AotArtifact] = {}
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def clear_cache(self) -> None:
        self._cache.clear()

    def build_fake_args(
        self,
        aot_spec: AotSpec,
        *,
        use_tvm_ffi: bool | None = None,
    ) -> tuple[list[Any], Any]:
        """Construct CuTe symbolic fake tensors and a fake CUstream for ``cute.compile``."""
        try:
            import cutlass
            import cutlass.cute as cute
        except ImportError as exc:
            raise RuntimeError(
                "nvidia-cutlass-dsl is required to compile AOT kernels. "
                "Install with: uv sync --extra cuda"
            ) from exc

        sym_cache: dict[str, Any] = {}
        fake_tensors: list[Any] = []
        for tensor_spec in aot_spec.tensors:
            if tensor_spec.optional and not tensor_spec.enabled:
                fake_tensors.append(None)
                continue
            if tensor_spec.dtype == "pointer":
                fake_tensors.append(cute.runtime.make_ptr(cutlass.Float32, 0))
                continue

            cutlass_dtype = getattr(cutlass, _DTYPE_MAP[tensor_spec.dtype])
            if tensor_spec.stride_mode == "dynamic_row_major":
                rank = len(tensor_spec.shape)
                dyn_shape = tuple(
                    cute.sym_int32() if isinstance(d, SymDim) else d for d in tensor_spec.shape
                )
                dyn_strides = (*[cute.sym_int64() for _ in range(rank - 1)], 1)
                fake_tensors.append(
                    cute.runtime.make_fake_tensor(cutlass_dtype, dyn_shape, dyn_strides)
                )
                continue

            shape_elems: list[Any] = []
            for dim in tensor_spec.shape:
                if isinstance(dim, SymDim):
                    if dim.name not in sym_cache:
                        if hasattr(cute, "sym_int32"):
                            sym_cache[dim.name] = cute.sym_int32(divisibility=dim.divisibility)
                        else:
                            sym_cache[dim.name] = cute.SymInt(divisibility=dim.divisibility)
                    shape_elems.append(sym_cache[dim.name])
                else:
                    shape_elems.append(dim)

            kwargs: dict[str, Any] = {"assumed_align": tensor_spec.assumed_align}
            if tensor_spec.order is not None:
                kwargs["stride_order"] = tensor_spec.order
            elif len(shape_elems) > 1:
                kwargs["stride_order"] = tuple(reversed(range(len(shape_elems))))

            fake_t = cute.runtime.make_fake_compact_tensor(
                cutlass_dtype,
                tuple(shape_elems),
                **kwargs,
            )
            fake_tensors.append(fake_t)

        effective_tvm = aot_spec.enable_tvm_ffi if use_tvm_ffi is None else use_tvm_ffi
        if hasattr(cute.runtime, "make_fake_stream"):
            fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=effective_tvm)
        else:
            fake_stream = CudaStream(0).to_cute_stream()
        return fake_tensors, fake_stream

    def compile(
        self,
        kernel: CuteKernel[Any],
        *,
        export_dir: str | Path | None = None,
        build_shared: bool = False,
        force_recompile: bool = False,
        require_tvm_ffi: bool = False,
    ) -> AotArtifact:
        """Compile ``kernel`` AOT with symbolic shapes and cache the resulting artifact."""
        if not satisfies(kernel, AotExportable, StreamAware):
            raise ConceptError(
                f"{type(kernel).__name__} must satisfy AotExportable and StreamAware."
            )

        aot_spec = kernel.aot_signature()
        fp = aot_spec.fingerprint(kernel)
        if not force_recompile and fp in self._cache:
            return self._cache[fp]

        try:
            import cutlass.cute as cute
        except ImportError as exc:
            raise RuntimeError(
                "nvidia-cutlass-dsl is required for AotCompiler.compile(). "
                "Install with: uv sync --extra cuda"
            ) from exc

        has_tvm_ffi = importlib.util.find_spec("tvm_ffi") is not None
        use_tvm_ffi = aot_spec.enable_tvm_ffi and (has_tvm_ffi or require_tvm_ffi)
        fake_tensors, fake_stream = self.build_fake_args(aot_spec, use_tvm_ffi=use_tvm_ffi)
        opts: list[str] = []
        if use_tvm_ffi:
            opts.append("--enable-tvm-ffi")
        opts.extend(aot_spec.extra_options)
        compile_kwargs: dict[str, Any] = {}
        if opts:
            compile_kwargs["options"] = " ".join(opts)

        compiled_fn = cute.compile(kernel.launch, *fake_tensors, fake_stream, **compile_kwargs)
        artifact = AotArtifact(
            name=aot_spec.name,
            fingerprint=fp,
            aot_spec=aot_spec,
            compiled_fn=compiled_fn,
            compiled_with_tvm_ffi=use_tvm_ffi,
        )

        target_export = export_dir or (self._cache_dir if aot_spec.export_c else None)
        if target_export is not None:
            artifact.export_c(target_export, build_shared=build_shared)

        self._cache[fp] = artifact
        return artifact

    def compile_variants(
        self,
        kernel_cls: type[CuteKernel[Any]],
        *,
        export_dir: str | Path | None = None,
        build_shared: bool = False,
        stubs_path: str | Path | None = None,
    ) -> dict[str, AotArtifact]:
        """Compile all explicit ``@variants`` specs (or ``default_spec()``) of ``kernel_cls``."""
        from kCuteDSL.aot.stubs import write_pyi_stubs

        variant_entries = resolve_kernel_variants(kernel_cls)
        compiled: dict[str, AotArtifact] = {}
        stub_entries: list[tuple[str, AotSpec]] = []
        for symbol, spec in variant_entries:
            kernel = kernel_cls(spec)
            artifact = self.compile(
                kernel,
                export_dir=export_dir,
                build_shared=build_shared,
            )
            compiled[symbol] = artifact
            stub_entries.append((symbol, artifact.aot_spec))

        if stubs_path is not None:
            write_pyi_stubs(stubs_path, stub_entries)
        return compiled


AOT_REGISTRY: dict[str, type[CuteKernel[Any]]] = {}


def variant_symbol(base_name: str, suffix: str = "") -> str:
    """Build a deterministic C/Python identifier for a compiled AOT variant."""
    clean_base = base_name.replace("-", "_")
    if not suffix:
        return clean_base
    clean_suffix = suffix.replace("-", "_").lower()
    if not clean_suffix.replace("_", "").isalnum():
        raise ValueError(f"Invalid AOT variant suffix: {suffix!r}")
    return f"{clean_base}__{clean_suffix}"


def variants(*specs: Any, policy: str = "aot") -> Any:
    """Declare explicit non-Cartesian AOT specialization specs on a ``CuteKernel`` subclass.

    Deduplicates specs by their canonical ``cache_key()`` and rejects invalid specs
    at class-definition time.
    """

    def decorator(cls: type[CuteKernel[Any]]) -> type[CuteKernel[Any]]:
        if not specs:
            raise ConceptError(f"@variants on {cls.__name__} requires at least one KernelSpec.")
        unique: dict[str, Any] = {}
        for spec in specs:
            spec.validate()
            unique.setdefault(spec.cache_key(), spec)
        cls.__kcutedsl_variants__ = tuple(unique.values())  # type: ignore[attr-defined]
        cls.__kcutedsl_variant_policy__ = policy  # type: ignore[attr-defined]
        return cls

    return decorator


def resolve_kernel_variants(
    kernel_cls: type[CuteKernel[Any]],
    *,
    base_symbol: str | None = None,
) -> list[tuple[str, Any]]:
    """Return deterministic ``[(symbol, spec), ...]`` entries for ``kernel_cls``."""
    declared: Any = getattr(kernel_cls, "__kcutedsl_variants__", None)
    if declared:
        specs: list[Any] = list(declared)
    else:
        default_spec_fn: Any = getattr(kernel_cls, "default_spec", None)
        if not callable(default_spec_fn):
            return []
        specs = [default_spec_fn()]

    entries: list[tuple[str, Any]] = []
    seen_symbols: set[str] = set()
    for idx, spec in enumerate(specs):
        kernel = kernel_cls(spec)
        aot_name = base_symbol or kernel.aot_signature().name
        sym = variant_symbol(aot_name, f"v{idx}_{spec.cache_key()[:6]}" if len(specs) > 1 else "")
        if sym in seen_symbols:
            raise ConceptError(f"Duplicate AOT variant symbol '{sym}' on {kernel_cls.__name__}.")
        seen_symbols.add(sym)
        entries.append((sym, spec))
    return entries


def aot_kernel(name: str | None = None) -> Any:
    """Register a ``CuteKernel`` subclass for discovery by ``kcutedsl-aot``."""

    def decorator(cls: type[CuteKernel[Any]]) -> type[CuteKernel[Any]]:
        if not satisfies(cls, AotExportable, StreamAware):
            raise ConceptError(
                f"@aot_kernel class {cls.__name__} must satisfy AotExportable and StreamAware."
            )
        reg_name = name or cls.__name__
        AOT_REGISTRY[reg_name] = cls
        return cls

    return decorator
