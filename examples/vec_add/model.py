"""Pure-Python tiling/predication model and CrossHair symbolic contracts for VecAdd."""

from __future__ import annotations

from examples.vec_add.spec import VecAddSpec
from kCuteDSL.core import IndexModel, LaunchConfig
from kCuteDSL.testing.symbolic import symbolic_verified


class VecAddIndexModel(IndexModel):
    """Pure-Python coordinate & launch geometry model for 1D vectorized addition."""

    def __init__(self, spec: VecAddSpec) -> None:
        spec.validate()
        self._spec = spec

    @property
    def spec(self) -> VecAddSpec:
        return self._spec

    def num_tiles(self, problem_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(problem_shape) != 1:
            raise ValueError("VecAddIndexModel expects a 1D problem shape")
        n = problem_shape[0]
        if n <= 0:
            raise ValueError("problem size must be positive")
        tile = self._spec.elems_per_block
        blocks = (n + tile - 1) // tile
        assert blocks >= 1
        assert blocks * tile >= n
        return (blocks,)

    def global_index(self, block_idx: int, thread_idx: int, lane: int) -> int:
        if block_idx < 0:
            raise ValueError("block_idx must be non-negative")
        if not (0 <= thread_idx < self._spec.threads_per_block):
            raise ValueError("thread_idx out of block range")
        if not (0 <= lane < self._spec.vec_width):
            raise ValueError("lane out of vector width range")
        idx = (block_idx * self._spec.threads_per_block + thread_idx) * self._spec.vec_width + lane
        assert idx >= 0
        return idx

    def in_bounds(self, coord: tuple[int, ...], problem_shape: tuple[int, ...]) -> bool:
        if len(coord) != 1 or len(problem_shape) != 1:
            raise ValueError("VecAddIndexModel expects 1D coordinates and shape")
        return 0 <= coord[0] < problem_shape[0]

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        (blocks,) = self.num_tiles((n,))
        cfg = LaunchConfig(
            grid=(blocks, 1, 1),
            block=(self._spec.threads_per_block, 1, 1),
            smem_bytes=0,
        )
        cfg.validate()
        assert cfg.grid[0] * cfg.threads_per_block * self._spec.vec_width >= n
        return cfg


# ---------------------------------------------------------------------------
# CrossHair Z3 Symbolic Contracts (checked via `crosshair check --analysis_kind=asserts`)
# ---------------------------------------------------------------------------


@symbolic_verified
def check_vec_add_tile_coverage(n: int, threads_per_block: int, vec_width: int) -> None:
    """Prove every valid element [0, n) is covered by the computed grid geometry."""
    assert n > 0
    assert 0 < threads_per_block <= 1024
    assert threads_per_block % 32 == 0
    assert vec_width in (1, 2, 4, 8)

    elems_per_block = threads_per_block * vec_width
    num_blocks = (n + elems_per_block - 1) // elems_per_block
    assert num_blocks >= 1
    assert num_blocks * elems_per_block >= n
    assert (num_blocks - 1) * elems_per_block < n


@symbolic_verified
def check_vec_add_no_write_collision(
    threads_per_block: int,
    vec_width: int,
    b1: int,
    t1: int,
    l1: int,
    b2: int,
    t2: int,
    l2: int,
) -> None:
    """Prove distinct (block, thread, lane) triples never map to the same output index."""
    assert 0 < threads_per_block <= 1024
    assert vec_width in (1, 2, 4, 8)
    assert b1 >= 0
    assert b2 >= 0
    assert 0 <= t1 < threads_per_block
    assert 0 <= t2 < threads_per_block
    assert 0 <= l1 < vec_width
    assert 0 <= l2 < vec_width

    idx1 = (b1 * threads_per_block + t1) * vec_width + l1
    idx2 = (b2 * threads_per_block + t2) * vec_width + l2
    if (b1, t1, l1) != (b2, t2, l2):
        assert idx1 != idx2
