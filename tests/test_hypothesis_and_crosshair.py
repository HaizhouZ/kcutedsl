"""Unified Hypothesis PBT, RuleBasedStateMachine, and CrossHair symbolic tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from examples.vec_add import VecAddIndexModel, VecAddSpec
from hypothesis import given, settings, strategies as st

from kCuteDSL.testing import (
    SmemPipelineStateMachine,
    aligned_and_tail_sizes,
    run_crosshair,
    tile_configs,
)

# Register Hypothesis RuleBasedStateMachine as a first-class pytest TestCase.
TestSmemPipelineStateMachine = SmemPipelineStateMachine.TestCase
TestSmemPipelineStateMachine.settings = settings(max_examples=40, stateful_step_count=25)


@given(
    cfg=tile_configs(min_tile_exp=5, max_tile_exp=8, vec_widths=(1, 2, 4, 8)),
    n=aligned_and_tail_sizes(tile_size=128, max_tiles=8),
)
@settings(max_examples=80)
def test_vec_add_index_model_complete_disjoint_coverage(
    cfg: tuple[int, int, int],
    n: int,
) -> None:
    tile_threads, vec_width, align_bytes = cfg
    spec = VecAddSpec(
        threads_per_block=tile_threads,
        vec_width=vec_width,
        align_bytes=align_bytes,
    )
    model = VecAddIndexModel(spec)
    launch = model.launch_config(n)
    num_blocks = launch.grid[0]

    visited: set[int] = set()
    for b in range(num_blocks):
        for t in range(spec.threads_per_block):
            for lane in range(spec.vec_width):
                idx = model.global_index(b, t, lane)
                if model.in_bounds((idx,), (n,)):
                    assert idx not in visited, f"Write collision at global index {idx}"
                    visited.add(idx)

    assert len(visited) == n
    assert min(visited) == 0
    assert max(visited) == n - 1


@given(
    bad_threads=st.integers(min_value=1, max_value=1024).filter(lambda x: x % 32 != 0),
)
def test_vec_add_spec_rejects_non_warp_aligned_blocks(bad_threads: int) -> None:
    with pytest.raises(AssertionError, match="warp-aligned"):
        VecAddSpec(threads_per_block=bad_threads)


@pytest.mark.symbolic
def test_crosshair_proves_core_and_example_symbolic_contracts() -> None:
    res = run_crosshair(
        ["src/kCuteDSL/core/spec.py", "examples/vec_add/model.py"],
        analysis_kind="asserts",
        per_condition_timeout=2.0,
        per_path_timeout=1.0,
    )
    assert res.ok, f"CrossHair found counterexample:\n{res.stdout}\n{res.stderr}"


@pytest.mark.symbolic
def test_crosshair_catches_real_off_by_one_bug(tmp_path: Path) -> None:
    buggy = tmp_path / "buggy_model.py"
    buggy.write_text(
        """
def broken_tile_count(n: int, tile: int) -> None:
    assert n > 0 and tile > 0
    # Intentional off-by-one bug: integer floor instead of ceil
    blocks = n // tile
    assert blocks * tile >= n
""",
        encoding="utf-8",
    )
    res = run_crosshair(
        [str(buggy)],
        analysis_kind="asserts",
        per_condition_timeout=2.0,
        per_path_timeout=1.0,
    )
    assert not res.ok, "CrossHair should have caught the off-by-one tiling bug!"
    assert "AssertionError" in (res.stdout + res.stderr)
