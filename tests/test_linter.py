"""Comprehensive unit tests for every kCuteDSL AST, Trait & Ownership linter rule."""

from __future__ import annotations

from kCuteDSL.linter import lint_file, lint_source


def _codes(src: str) -> list[str]:
    return [d.code for d in lint_source(src)]


def test_kc101_encapsulation_violation() -> None:
    bad = """
def f(view: GMemRead):
    return view._tensor
"""
    assert "KC101" in _codes(bad)

    good = """
class Wrapper:
    def get(self):
        return self._tensor
"""
    assert "KC101" not in _codes(good)


def test_kc102_kernel_self_mutation() -> None:
    bad = """
class MyKernel(CuteKernel):
    @cute.kernel
    def kernel(self, src: GMemRead):
        self.counter = 1
        self.items.append(2)
"""
    codes = _codes(bad)
    assert codes.count("KC102") == 2


def test_kc103_raw_cute_tensor_forbidden() -> None:
    bad = """
class MyKernel(CuteKernel):
    @cute.kernel
    def kernel(self, a: cute.Tensor, b: GMemWrite):
        pass
"""
    assert "KC103" in _codes(bad)


def test_kc104_kernel_spec_frozen_and_validate() -> None:
    """KC104 is enforced by frozen KernelSpec inheritance + __post_init__."""
    from dataclasses import dataclass

    import pytest

    from kCuteDSL.core import KernelSpec

    class BadSpec(KernelSpec):
        tile: int = 64

    with pytest.raises(TypeError, match="frozen"):
        dataclass(BadSpec)

    @dataclass(frozen=True)
    class GoodSpec(KernelSpec):
        tile: int = 64

        def validate(self) -> None:
            assert self.tile > 0

    assert GoodSpec().tile == 64


def test_kc201_move_only_aliasing_and_duplicate_arg() -> None:
    bad_alias = """
def f(dst: GMemWrite):
    dst2 = dst
    dst.store(1)
    dst2.store(2)
"""
    assert "KC201" in _codes(bad_alias)

    bad_dup = """
def f(dst: GMemWrite):
    pair_op(dst, dst)
"""
    assert "KC201" in _codes(bad_dup)

    # Custom user @traits(MoveOnly) class must also be enforced automatically!
    bad_custom = """
@traits(MoveOnly)
class MyToken:
    pass

def g(tok: MyToken):
    tok2 = tok
    use(tok)
    use(tok2)
"""
    assert "KC201" in _codes(bad_custom)


def test_kc202_non_assignable_mutation() -> None:
    """KC202 is enforced by basedpyright --strict and runtime NonAssignable immutability."""
    from typing import Any

    import pytest

    from kCuteDSL.core import GMemRead
    from kCuteDSL.traits import ConceptError

    src: Any = GMemRead([1, 2, 3])
    assert not hasattr(src, "store")
    with pytest.raises(ConceptError, match="NonAssignable"):
        src[0] = 42


def test_kc203_linear_resource_use_after_consume_and_leak() -> None:
    bad_use_after = """
def f(pipe: SmemPipeline):
    prod = pipe.produce()
    prod.commit()
    prod.store(1)
"""
    assert "KC203" in _codes(bad_use_after)

    bad_leak = """
def f(pipe: SmemPipeline):
    prod = pipe.produce()
    prod.store(1)
"""
    assert "KC203" in _codes(bad_leak)

    bad_after_with = """
def f(pipe: SmemPipeline):
    with pipe.produce() as prod:
        prod.store(1)
    prod.store(2)
"""
    assert "KC203" in _codes(bad_after_with)

    good_with = """
def f(pipe: SmemPipeline):
    with pipe.produce() as prod:
        prod.store(1)
"""
    assert _codes(good_with) == []


def test_kc204_capability_direction_mismatch() -> None:
    """KC204 is enforced by basedpyright --strict via narrow capability interfaces."""
    from kCuteDSL.core import GMemRead, GMemWrite

    src = GMemRead([1, 2, 3])
    dst = GMemWrite([0, 0, 0])
    assert hasattr(src, "load")
    assert not hasattr(src, "store")
    assert hasattr(dst, "store")
    assert not hasattr(dst, "load")


def test_kc301_smem_allocator_in_loop_and_missing_align() -> None:
    bad = """
def f(smem):
    for i in cutlass.range(2):
        s = smem.allocate_tensor(f32, layout)
"""
    codes = _codes(bad)
    assert codes.count("KC301") == 2

    # Compile-time unrolled range_constexpr with explicit alignment is legal for multi-stage SMEM!
    good_staged = """
def f(smem):
    for i in cutlass.range_constexpr(2):
        s = smem.allocate_tensor(f32, layout, 128)
"""
    assert _codes(good_staged) == []

    good = """
def f(smem):
    s = smem.allocate_tensor(f32, layout, 128)
"""
    assert _codes(good) == []


def test_kc302_bare_range_in_cute_kernel() -> None:
    bad = """
class K(CuteKernel):
    @cute.kernel
    def kernel(self, src: GMemRead):
        for i in range(4):
            _ = src.load(i)
"""
    assert "KC302" in _codes(bad)


def test_kc303_dynamic_constructs_forbidden() -> None:
    bad = """
class K(CuteKernel):
    @cute.kernel
    def kernel(self, src: GMemRead):
        global X
        eval("1 + 1")
"""
    codes = _codes(bad)
    assert codes.count("KC303") == 2


def test_kc304_inline_ignore_requires_reason() -> None:
    bad_no_reason = """
def f(view: GMemRead):
    return view._tensor  # kcutedsl: ignore=KC101
"""
    codes = _codes(bad_no_reason)
    assert "KC304" in codes
    assert "KC101" in codes  # Must NOT suppress without a reason!

    good_with_reason = """
def f(view: GMemRead):
    return view._tensor  # kcutedsl: ignore=KC101 reason="low-level interop bridge"
"""
    assert _codes(good_with_reason) == []


def test_kc401_and_kc402_graph_safety_and_explicit_stream() -> None:
    """KC401 is enforced by Rust ast-grep; KC402 is enforced by CuteKernel.__init_subclass__."""
    import pytest

    from kCuteDSL.core import CuteKernel
    from kCuteDSL.traits import ConceptError

    bad = """
class K(CuteKernel):
    @cute.jit
    def launch(self, a, b):
        torch.cuda.synchronize()
        x = a.item()
"""
    assert _codes(bad).count("KC401") == 2

    with pytest.raises(ConceptError, match="stream"):
        type("NoStreamKernel", (CuteKernel,), {"launch": lambda self, a: None})


def test_kc401_no_host_communication_and_allow_host_comm_exemption() -> None:
    """KC401 blocks H2D/D2H/sync in CuteKernel/Workspace/Component unless @allow_host_comm."""
    import pytest

    from kCuteDSL.core import allow_host_comm
    from kCuteDSL.traits import ConceptError

    bad_comm = """
class SolverKernel(CuteKernel[SolverSpec]):
    def check_norm(self, r: object) -> float:
        _ = r.tolist()
        _ = r.to("cpu")
        _ = r.cuda()
        _ = r.__dlpack__()
        _ = bool(r)
        print(r)
        return float(r.item())
"""
    assert _codes(bad_comm).count("KC401") == 7

    bad_any_param = """
class WeakKernel(CuteKernel[WeakSpec]):
    @cute.jit
    def launch(self, a: Any, stream: CuteStreamLike) -> None:
        _ = (a, stream)
"""
    assert "KC504" in _codes(bad_any_param)

    exempted = """
class SolverKernel(CuteKernel[SolverSpec]):
    @allow_host_comm(reason="read scalar residual norm outside CUDA Graph capture")
    def check_norm(self, r: object) -> float:
        return float(r.item())

    def scoped_check(self, r: object) -> float:
        with allow_host_comm(reason="single scalar convergence check outside capture"):
            val = float(r.item())
        return val
"""
    assert _codes(exempted) == []

    # Calls OUTSIDE the `with allow_host_comm(...)` block must STILL trigger KC401
    leaked_outside_with = """
class SolverKernel(CuteKernel[SolverSpec]):
    def scoped_check(self, r: object) -> float:
        with allow_host_comm(reason="single scalar convergence check outside capture"):
            val = float(r.item())
        _ = r.cpu()
        return val
"""
    assert _codes(leaked_outside_with) == ["KC401"]

    # allow_host_comm is forbidden inside launch() / @cute.jit / @cute.kernel
    bad_in_launch = """
class SolverKernel(CuteKernel[SolverSpec]):
    @cute.jit
    def launch(self, r: CuteTensorLike, stream: CuteStreamLike) -> None:
        with allow_host_comm(reason="attempting to hide sync inside launch path"):
            _ = r.item()
"""
    assert "KC401" in _codes(bad_in_launch)

    # Static KA201 catches trivial/missing reason in allow_host_comm() without running it
    from kCuteDSL.audit import audit_source

    bad_reason_src = """
def f(r: object) -> None:
    with allow_host_comm(reason="ok"):
        _ = r
"""
    assert any(d.code == "KA201" for d in audit_source(bad_reason_src, "<bad_reason.py>"))

    # allow_host_comm rejects trivial/short reasons at runtime and works as `with` block
    exempt_fn = allow_host_comm
    with pytest.raises(ConceptError, match="concrete reason"):
        exempt_fn(reason="ok")

    with allow_host_comm(reason="read scalar convergence norm after graph replay") as ctx:
        assert ctx.reason.startswith("read scalar")

    @allow_host_comm(reason="read scalar convergence norm after graph replay")
    def read_scalar() -> float:
        return 0.0

    assert getattr(read_scalar, "__kcutedsl_allow_host_comm__", "").startswith("read scalar")


def test_golden_example_passes_linter_cleanly() -> None:
    assert lint_file("examples/vec_add/spec.py") == []
    assert lint_file("examples/vec_add/model.py") == []
    assert lint_file("examples/vec_add/kernel.py") == []
