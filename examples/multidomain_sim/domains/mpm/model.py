"""Independent MPM DomainModule & CrossHair Z3 completeness proofs."""

from __future__ import annotations

from examples.multidomain_sim.domains.mpm.spec import MpmSpec
from kCuteDSL.core import IndexModel, LaunchConfig
from kCuteDSL.testing.symbolic import symbolic_verified


class MpmIndexModel(IndexModel):
    """Independent 3-DOF MPM Eulerian grid model implementing ``DomainModule``."""

    def __init__(
        self,
        spec: MpmSpec,
        *,
        grid_masses: list[float] | None = None,
        grid_stiffness: float = 80.0,
    ) -> None:
        spec.validate()
        if grid_stiffness < 0.0:
            raise ValueError("grid_stiffness must be non-negative")
        masses = (
            [0.5 + 0.05 * i for i in range(spec.dof_count)]
            if grid_masses is None
            else list(grid_masses)
        )
        if len(masses) != spec.dof_count or any(m <= 0.0 for m in masses):
            raise ValueError("grid_masses must have length 3*num_grid_nodes with positive values")
        self._spec = spec
        self._masses = masses
        self._grid_stiffness = grid_stiffness

    @property
    def spec(self) -> MpmSpec:
        return self._spec

    @property
    def domain_name(self) -> str:
        return "mpm"

    @property
    def dof_count(self) -> int:
        return self._spec.dof_count

    def num_tiles(self, problem_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(problem_shape) != 1 or problem_shape[0] <= 0:
            raise ValueError("MpmIndexModel expects positive 1D DOF count")
        tpb = self._spec.threads_per_block
        blocks = (problem_shape[0] + tpb - 1) // tpb
        assert blocks * tpb >= problem_shape[0]
        return (blocks,)

    def in_bounds(self, coord: tuple[int, ...], problem_shape: tuple[int, ...]) -> bool:
        if len(coord) != 1 or len(problem_shape) != 1:
            raise ValueError("Expected 1D coordinate and shape")
        return 0 <= coord[0] < problem_shape[0]

    def launch_config(self) -> LaunchConfig:
        (blocks,) = self.num_tiles((self.dof_count,))
        cfg = LaunchConfig(
            grid=(blocks, 1, 1),
            block=(self._spec.threads_per_block, 1, 1),
            smem_bytes=0,
        )
        cfg.validate()
        return cfg

    def diagonal_reference(self, dt: float) -> list[float]:
        dt2 = dt * dt
        diag = [self._masses[i] + dt2 * self._grid_stiffness for i in range(self.dof_count)]
        for node in range(self._spec.num_grid_nodes - 1):
            for axis in range(3):
                i = node * 3 + axis
                j = (node + 1) * 3 + axis
                diag[i] += dt2 * self._grid_stiffness
                diag[j] += dt2 * self._grid_stiffness
        return diag

    def apply_matvec_reference(self, p_local: list[float], dt: float) -> list[float]:
        if len(p_local) != self.dof_count:
            raise ValueError(f"Expected {self.dof_count} MPM DOFs, got {len(p_local)}")
        dt2 = dt * dt
        ap = [
            (self._masses[i] + dt2 * self._grid_stiffness) * p_local[i]
            for i in range(self.dof_count)
        ]
        for node in range(self._spec.num_grid_nodes - 1):
            for axis in range(3):
                i = node * 3 + axis
                j = (node + 1) * 3 + axis
                f = dt2 * self._grid_stiffness * (p_local[i] - p_local[j])
                ap[i] += f
                ap[j] -= f
        return ap


@symbolic_verified
def check_mpm_grid_3dof_bijection(
    num_grid_nodes: int,
    g1: int,
    a1: int,
    g2: int,
    a2: int,
) -> None:
    """Completeness proof 1: (grid_node, axis_0..2) maps bijectively into [0, 3*G)."""
    assert num_grid_nodes >= 1
    assert 0 <= g1 < num_grid_nodes
    assert 0 <= g2 < num_grid_nodes
    assert 0 <= a1 < 3
    assert 0 <= a2 < 3

    idx1 = g1 * 3 + a1
    idx2 = g2 * 3 + a2
    assert 0 <= idx1 < num_grid_nodes * 3
    if (g1, a1) != (g2, a2):
        assert idx1 != idx2


@symbolic_verified
def check_mpm_grid_coverage(num_grid_nodes: int, threads_per_block: int) -> None:
    """Completeness proof 2: 1D MPM launch grid covers all 3*num_grid_nodes DOFs tightly."""
    assert num_grid_nodes >= 1
    assert 32 <= threads_per_block <= 1024
    assert threads_per_block % 32 == 0

    dofs = num_grid_nodes * 3
    blocks = (dofs + threads_per_block - 1) // threads_per_block
    assert blocks * threads_per_block >= dofs
    assert (blocks - 1) * threads_per_block < dofs
