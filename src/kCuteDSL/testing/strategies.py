"""Hypothesis strategies tailored to CuTe DSL tiling, alignment, and tail boundaries."""

from __future__ import annotations

from hypothesis import strategies as st


def power_of_two(min_exp: int = 0, max_exp: int = 10) -> st.SearchStrategy[int]:
    """Generate powers of two ``2**k`` for ``k in [min_exp, max_exp]``."""
    return st.integers(min_value=min_exp, max_value=max_exp).map(lambda k: 1 << k)


def aligned_and_tail_sizes(
    tile_size: int = 128,
    *,
    max_tiles: int = 16,
) -> st.SearchStrategy[int]:
    """Generate problem sizes targeting exact multiples, sub-tile, and +/-1 tail edge cases."""
    exact = st.integers(min_value=1, max_value=max_tiles).map(lambda t: t * tile_size)
    tail_plus_one = st.integers(min_value=0, max_value=max_tiles - 1).map(
        lambda t: t * tile_size + 1
    )
    tail_minus_one = st.integers(min_value=1, max_value=max_tiles).map(
        lambda t: max(1, t * tile_size - 1)
    )
    arbitrary = st.integers(min_value=1, max_value=max_tiles * tile_size)
    return st.one_of(exact, tail_plus_one, tail_minus_one, arbitrary)


def cute_shapes(
    *,
    min_dims: int = 1,
    max_dims: int = 3,
    min_side: int = 1,
    max_side: int = 1024,
) -> st.SearchStrategy[tuple[int, ...]]:
    """Generate 1D–ND problem shapes covering degenerate (1) and non-aligned sizes."""
    return st.lists(
        st.integers(min_value=min_side, max_value=max_side),
        min_size=min_dims,
        max_size=max_dims,
    ).map(tuple)


def tile_configs(
    *,
    min_tile_exp: int = 5,
    max_tile_exp: int = 9,
    vec_widths: tuple[int, ...] = (1, 2, 4, 8),
    alignments: tuple[int, ...] = (16, 32, 64, 128),
) -> st.SearchStrategy[tuple[int, int, int]]:
    """Generate valid ``(tile_size, vec_width, align_bytes)`` triples."""

    @st.composite
    def _builder(draw: st.DrawFn) -> tuple[int, int, int]:
        tile = draw(power_of_two(min_tile_exp, max_tile_exp))
        valid_vecs = [v for v in vec_widths if tile % v == 0]
        vec = draw(st.sampled_from(valid_vecs))
        align = draw(st.sampled_from(alignments))
        return (tile, vec, align)

    return _builder()


def pipeline_stage_counts(min_stages: int = 1, max_stages: int = 8) -> st.SearchStrategy[int]:
    """Generate SMEM software-pipeline stage counts."""
    return st.integers(min_value=min_stages, max_value=max_stages)
