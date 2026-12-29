"""Tests verifying Rust/C++20-like strong static typing in kCuteDSL."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from kCuteDSL.aot import CudaStream
from kCuteDSL.linter import lint_source
from kCuteDSL.types import (
    F32,
    F64,
    ByteOffset,
    CuteStreamLike,
    DofIndex,
    DType,
    ElemOffset,
    StageIndex,
)


def test_strong_types_enum_and_nominal_newtypes() -> None:
    assert DType.FLOAT32 == "float32"
    assert DType.FLOAT64 == "float64"
    assert isinstance(CudaStream(7), CuteStreamLike)
    assert ByteOffset(128) == 128
    assert ElemOffset(32) == 32
    assert StageIndex(0) == 0
    assert DofIndex(6) == 6
    assert F32 is not F64


def test_kc504_rejects_weak_any_views_and_stream_any_in_operators() -> None:
    """KC504 forbids GMemRead[Any]/GMemWrite[Any] and stream: Any in concrete OOP operators."""
    weak_src = """
from __future__ import annotations
from typing import Any
from kCuteDSL.aot import aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite

@aot_kernel("weak_op")
class WeakKernel(CuteKernel[Any]):
    @classmethod
    def default_spec(cls) -> Any:
        return None

    def launch(self, a: Any, b: Any, stream: Any) -> None:
        ga = GMemRead(a)
        gb = GMemWrite(b)
        self.kernel(ga, gb)

    def kernel(self, a: GMemRead[Any], b: GMemWrite[Any]) -> None:
        b.store(a.load(0), 0)
"""
    kc504 = [d for d in lint_source(weak_src) if d.code == "KC504"]
    msgs = "\n".join(d.message for d in kc504)
    assert len(kc504) == 5
    assert "Parameter typed ': Any'" in msgs
    assert "Weak capability view" in msgs


def test_basedpyright_strict_catches_element_and_nominal_type_mixups(tmp_path: Path) -> None:
    """Verify basedpyright strict rejects F32->F64 mismatch, ByteOffset->ElemOffset & Option."""
    bad_file = tmp_path / "type_errors.py"
    bad_file.write_text(
        "from __future__ import annotations\n"
        "from kCuteDSL.core import GMemRead\n"
        "from kCuteDSL.types import F32, F64, ByteOffset, ElemOffset\n"
        "\n"
        "def consume_f64(view: GMemRead[F64]) -> None:\n"
        "    _ = view\n"
        "\n"
        "def consume_elem(off: ElemOffset) -> None:\n"
        "    _ = off\n"
        "\n"
        "def bad_calls(v32: GMemRead[F32], opt: GMemRead[F32] | None, b: ByteOffset) -> None:\n"
        "    consume_f64(v32)\n"
        "    consume_elem(b)\n"
        "    _ = opt.load(0)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "basedpyright", str(bad_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert "F64" in combined
    assert "ElemOffset" in combined
    assert "None" in combined


def test_ka202_blocks_pyright_ignore_cast_and_reflection_mutation_hacks() -> None:
    """Audit KA202 must reject bare pyright:ignore, typing.cast, and setattr/__dict__ hacks."""
    from kCuteDSL.audit import audit_source

    hack_src = """
from __future__ import annotations
from typing import cast
from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.types import F32, F64

def cheat_cast(x: GMemRead[F32]) -> GMemRead[F64]:
    y = x  # pyright: ignore
    return cast(GMemRead[F64], y)

class SneakyOp(KernelComponent[object]):
    def mutate_after_init(self) -> None:
        object.__setattr__(self, "_x", 1)
        self.__dict__["_y"] = 2
"""
    ka202 = [d for d in audit_source(hack_src, "<hack.py>") if d.code == "KA202"]
    msgs = "\n".join(d.message for d in ka202)
    assert "Bare '# pyright: ignore'" in msgs
    assert "typing.cast" in msgs
    assert "object.__setattr__" in msgs
    assert "__dict__" in msgs
