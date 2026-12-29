"""Pure-Python 2D tiling/SMEM budget model and CrossHair completeness proofs for TiledCopy."""

from __future__ import annotations

from examples.tiled_copy.spec import TiledCopySpec
from kCuteDSL.core import IndexModel, LaunchConfig
from kCuteDSL.testing.symbolic import symbolic_verified


class TiledCopyIndexModel(IndexModel):
    """Pure-Python 2D tile coordinate and SMEM budget model."""

    def __init__(self, spec: TiledCopySpec) -> None:
        spec.validate()
        self._spec = spec

    @property
    def spec(self) -> TiledCopySpec:
        return self._spec

    def num_tiles(self, problem_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(problem_shape) != 2:
            raise ValueError("TiledCopyIndexModel expects a 2D (M, N) problem shape")
        m, n = problem_shape
        if m <= 0 or n <= 0:
            raise ValueError("problem dimensions must be positive")
        tiles_m = (m + self._spec.tile_m - 1) // self._spec.tile_m
        tiles_n = (n + self._spec.tile_n - 1) // self._spec.tile_n
        assert tiles_m >= 1
        assert tiles_n >= 1
        assert tiles_m * self._spec.tile_m >= m
        assert tiles_n * self._spec.tile_n >= n
        return (tiles_m, tiles_n)

    def tile_origin(self, tile_m_idx: int, tile_n_idx: int) -> tuple[int, int]:
        if tile_m_idx < 0 or tile_n_idx < 0:
            raise ValueError("tile indices must be non-negative")
        return (tile_m_idx * self._spec.tile_m, tile_n_idx * self._spec.tile_n)

    def in_bounds(self, coord: tuple[int, ...], problem_shape: tuple[int, ...]) -> bool:
        if len(coord) != 2 or len(problem_shape) != 2:
            raise ValueError("TiledCopyIndexModel expects 2D coordinates and shape")
        return 0 <= coord[0] < problem_shape[0] and 0 <= coord[1] < problem_shape[1]

    def launch_config(self, m: int, n: int) -> LaunchConfig:
        if m <= 0 or n <= 0:
            raise ValueError("M and N must be positive")
        tiles_m, tiles_n = self.num_tiles((m, n))
        cfg = LaunchConfig(
            grid=(tiles_m, tiles_n, 1),
            block=(self._spec.threads_per_block, 1, 1),
            smem_bytes=self._spec.smem_bytes,
        )
        cfg.validate()
        assert cfg.smem_bytes == self._spec.smem_bytes
        return cfg


@symbolic_verified
def check_tiled_copy_2d_coverage(m: int, n: int, tile_m: int, tile_n: int) -> None:
    """Completeness proof 1: 2D tile grid tightly covers [0, m) x [0, n)."""
    assert m > 0
    assert n > 0
    assert tile_m > 0
    assert tile_n > 0
    assert tile_m % 16 == 0
    assert tile_n % 16 == 0

    tiles_m = (m + tile_m - 1) // tile_m
    tiles_n = (n + tile_n - 1) // tile_n

    assert tiles_m * tile_m >= m
    assert (tiles_m - 1) * tile_m < m
    assert tiles_n * tile_n >= n
    assert (tiles_n - 1) * tile_n < n


@symbolic_verified
def check_tiled_copy_no_tile_overlap(
    tile_m: int,
    tile_n: int,
    bm1: int,
    bn1: int,
    lm1: int,
    ln1: int,
    bm2: int,
    bn2: int,
    lm2: int,
    ln2: int,
) -> None:
    """Completeness proof 2: distinct (tile, local) coords never collide on output writes."""
    assert tile_m > 0
    assert tile_n > 0
    assert bm1 >= 0
    assert bn1 >= 0
    assert bm2 >= 0
    assert bn2 >= 0
    assert 0 <= lm1 < tile_m
    assert 0 <= ln1 < tile_n
    assert 0 <= lm2 < tile_m
    assert 0 <= ln2 < tile_n

    g1 = (bm1 * tile_m + lm1, bn1 * tile_n + ln1)
    g2 = (bm2 * tile_m + lm2, bn2 * tile_n + ln2)
    if (bm1, bn1, lm1, ln1) != (bm2, bn2, lm2, ln2):
        assert g1 != g2


@symbolic_verified
def check_tiled_copy_smem_budget(
    tile_m: int,
    tile_n: int,
    num_stages: int,
    elem_bytes: int,
) -> None:
    """Completeness proof 3: SMEM footprint stays non-negative and within hardware budget."""
    assert tile_m in (16, 32, 64)
    assert tile_n in (16, 32, 64)
    assert 1 <= num_stages <= 4
    assert elem_bytes in (2, 4)

    smem_bytes = num_stages * tile_m * tile_n * elem_bytes
    assert smem_bytes > 0
    assert smem_bytes <= 98304


@symbolic_verified
def check_tiled_copy_stage_ring_wrap(stage: int, num_stages: int) -> None:
    """Completeness proof 4: pipeline stage wrap-around stays strictly in [0, num_stages)."""
    assert 1 <= num_stages <= 4
    assert 0 <= stage < num_stages

    next_stage = (stage + 1) % num_stages
    assert 0 <= next_stage < num_stages
