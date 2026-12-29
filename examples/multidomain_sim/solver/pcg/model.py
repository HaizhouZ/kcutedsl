"""Physics-agnostic PCG index model, matrix-free reference solver & CrossHair Z3 proofs."""

from __future__ import annotations

from collections.abc import Callable

from examples.multidomain_sim.solver.pcg.spec import PcgSpec
from kCuteDSL.core import IndexModel, LaunchConfig
from kCuteDSL.testing.symbolic import symbolic_verified


class PcgIndexModel(IndexModel):
    """Domain-agnostic PCG launch geometry and matrix-free Jacobi-PCG reference solver."""

    def __init__(self, spec: PcgSpec) -> None:
        spec.validate()
        self._spec = spec

    @property
    def spec(self) -> PcgSpec:
        return self._spec

    def num_tiles(self, problem_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(problem_shape) != 1 or problem_shape[0] <= 0:
            raise ValueError("PcgIndexModel expects a positive 1D DOF count")
        tpb = self._spec.threads_per_block
        blocks = (problem_shape[0] + tpb - 1) // tpb
        assert blocks * tpb >= problem_shape[0]
        return (blocks,)

    def in_bounds(self, coord: tuple[int, ...], problem_shape: tuple[int, ...]) -> bool:
        if len(coord) != 1 or len(problem_shape) != 1:
            raise ValueError("PcgIndexModel expects 1D coordinate and shape")
        return 0 <= coord[0] < problem_shape[0]

    def launch_config(self, total_dofs: int) -> LaunchConfig:
        if total_dofs <= 0:
            raise ValueError("total_dofs must be positive")
        (blocks,) = self.num_tiles((total_dofs,))
        cfg = LaunchConfig(
            grid=(blocks, 1, 1),
            block=(self._spec.threads_per_block, 1, 1),
            smem_bytes=self._spec.smem_bytes,
        )
        cfg.validate()
        return cfg

    def solve_matrix_free(
        self,
        apply_matvec: Callable[[list[float]], list[float]],
        diagonal: list[float],
        rhs: list[float],
        *,
        tol: float = 1e-7,
    ) -> tuple[list[float], int, float]:
        """Solve ``A x = rhs`` for any matrix-free SPD operator ``apply_matvec``."""
        n = len(rhs)
        if n == 0 or len(diagonal) != n:
            raise ValueError("rhs and diagonal must be non-empty and share the same length")
        if any(d <= 0.0 for d in diagonal):
            raise ValueError("Jacobi preconditioner requires strictly positive diagonal entries")
        diag_inv = [1.0 / d for d in diagonal]

        x = [0.0] * n
        r = list(rhs)
        z = [diag_inv[i] * r[i] for i in range(n)]
        p = list(z)
        rz_old = sum(r[i] * z[i] for i in range(n))
        res_norm = sum(v * v for v in r) ** 0.5
        if res_norm <= tol:
            return x, 0, res_norm

        iters = 0
        for it in range(1, self._spec.max_iters + 1):
            iters = it
            ap = apply_matvec(p)
            p_ap = sum(p[i] * ap[i] for i in range(n))
            if p_ap <= 0.0:
                break
            alpha = rz_old / p_ap
            for i in range(n):
                x[i] += alpha * p[i]
                r[i] -= alpha * ap[i]
            res_norm = sum(v * v for v in r) ** 0.5
            if res_norm <= tol:
                break
            for i in range(n):
                z[i] = diag_inv[i] * r[i]
            rz_new = sum(r[i] * z[i] for i in range(n))
            beta = rz_new / rz_old
            for i in range(n):
                p[i] = z[i] + beta * p[i]
            rz_old = rz_new

        return x, iters, res_norm


@symbolic_verified
def check_pcg_grid_coverage(total_dofs: int, threads_per_block: int) -> None:
    """Completeness proof 1: 1D PCG launch grid tightly covers any multi-domain DOF vector."""
    assert total_dofs > 0
    assert 32 <= threads_per_block <= 1024
    assert threads_per_block % 32 == 0

    blocks = (total_dofs + threads_per_block - 1) // threads_per_block
    assert blocks >= 1
    assert blocks * threads_per_block >= total_dofs
    assert (blocks - 1) * threads_per_block < total_dofs


@symbolic_verified
def check_pcg_no_write_collision(
    threads_per_block: int,
    b1: int,
    t1: int,
    b2: int,
    t2: int,
) -> None:
    """Completeness proof 2: distinct (block, thread) pairs never collide on in-place x/r writes."""
    assert 32 <= threads_per_block <= 1024
    assert b1 >= 0
    assert b2 >= 0
    assert 0 <= t1 < threads_per_block
    assert 0 <= t2 < threads_per_block

    idx1 = b1 * threads_per_block + t1
    idx2 = b2 * threads_per_block + t2
    if (b1, t1) != (b2, t2):
        assert idx1 != idx2
