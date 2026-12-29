"""Unit tests for C++20-inspired Traits & Concepts in kCuteDSL."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import pytest

from kCuteDSL.core import GMemRead, GMemWrite, SMemConsumer, SmemPipeline, SMemProducer
from kCuteDSL.traits import (
    AotExportable,
    Assignable,
    ConceptError,
    Copyable,
    DynamicExpr,
    LinearResource,
    Movable,
    MoveOnly,
    NonAssignable,
    NonCopyable,
    Readable,
    TriviallyCopyable,
    Writable,
    get_traits,
    has_trait,
    requires,
    satisfies,
    static_assert,
    traits,
)


def test_trait_implication_and_conflict_rejection() -> None:
    @traits(MoveOnly, LinearResource)
    class ExclusiveHandle:
        pass

    assert satisfies(ExclusiveHandle, MoveOnly, Movable, NonCopyable, LinearResource)
    assert not has_trait(ExclusiveHandle, Copyable)

    with pytest.raises(ConceptError, match="conflicts with"):

        @traits(Copyable, NonCopyable)
        class BadCopy:
            pass

    with pytest.raises(ConceptError, match="conflicts with"):

        @traits(Assignable, NonAssignable)
        class BadAssign:
            pass


def test_non_copyable_and_non_assignable_delete_operations() -> None:
    g_read = GMemRead("fake_tensor", alignment_bytes=16)
    with pytest.raises(ConceptError, match="NonAssignable"):
        g_read[0] = 1.0  # type: ignore[index]  # kcutedsl: ignore=KC202 reason="test NonAssignable"

    g_write = GMemWrite("fake_tensor", alignment_bytes=16)
    with pytest.raises(ConceptError, match="NonCopyable"):
        copy.copy(g_write)
    with pytest.raises(ConceptError, match="NonCopyable"):
        copy.deepcopy(g_write)


def test_trivially_copyable_requires_frozen_dataclass() -> None:
    with pytest.raises(ConceptError, match="frozen=True"):

        @traits(TriviallyCopyable)
        @dataclass
        class MutableSpec:
            tile: int = 128


def test_dynamic_expr_and_aot_exportable_validation() -> None:
    with pytest.raises(ConceptError, match="__extract_mlir_values__"):

        @traits(DynamicExpr)
        class BadDyn:
            pass

    with pytest.raises(ConceptError, match="aot_signature"):

        @traits(AotExportable)
        class BadAot:
            pass


def test_requires_and_static_assert() -> None:
    @requires(Readable, NonAssignable)
    def inspect_readonly(view: object) -> bool:
        return True

    g_read = GMemRead("buf")
    g_write = GMemWrite("buf")
    assert inspect_readonly(g_read) is True
    with pytest.raises(ConceptError, match="requires traits"):
        inspect_readonly(g_write)

    static_assert(has_trait(SMemProducer, Writable))
    static_assert(has_trait(SMemConsumer, Readable))
    static_assert(LinearResource in get_traits(SmemPipeline))

    with pytest.raises(ConceptError, match="must hold"):
        static_assert(False, "must hold")
