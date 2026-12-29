"""Maximal-coordinate Rigid Body pure-Python DomainModule & CrossHair Z3 proofs."""

from __future__ import annotations

from examples.multidomain_sim.domains.rigid_body.spec import RigidBodySpec
from kCuteDSL.core import IndexModel, LaunchConfig
from kCuteDSL.testing.symbolic import symbolic_verified


class RigidBodyIndexModel(IndexModel):
    """Independent 6-DOF maximal-coordinate rigid-body model implementing ``DomainModule``."""

    def __init__(
        self,
        spec: RigidBodySpec,
        *,
        body_masses: list[float] | None = None,
        joint_stiffness: float = 200.0,
    ) -> None:
        spec.validate()
        if joint_stiffness < 0.0:
            raise ValueError("joint_stiffness must be non-negative")
        masses = (
            [1.0 + 0.25 * i for i in range(spec.dof_count)]
            if body_masses is None
            else list(body_masses)
        )
        if len(masses) != spec.dof_count or any(m <= 0.0 for m in masses):
            raise ValueError("body_masses must have length 6*num_bodies with positive values")
        self._spec = spec
        self._masses = masses
        self._joint_stiffness = joint_stiffness

    @property
    def spec(self) -> RigidBodySpec:
        return self._spec

    @property
    def domain_name(self) -> str:
        return "rigid_body"

    @property
    def dof_count(self) -> int:
        return self._spec.dof_count

    def num_tiles(self, problem_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(problem_shape) != 1 or problem_shape[0] <= 0:
            raise ValueError("RigidBodyIndexModel expects positive 1D DOF count")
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
        diag = list(self._masses)
        # Bilateral maximal-coordinate chain joints linking body b to body b+1 (translational DOFs)
        for b in range(self._spec.num_bodies - 1):
            for axis in range(3):
                i = b * 6 + axis
                j = (b + 1) * 6 + axis
                diag[i] += dt2 * self._joint_stiffness
                diag[j] += dt2 * self._joint_stiffness
        return diag

    def apply_matvec_reference(self, p_local: list[float], dt: float) -> list[float]:
        if len(p_local) != self.dof_count:
            raise ValueError(f"Expected {self.dof_count} RB DOFs, got {len(p_local)}")
        dt2 = dt * dt
        ap = [self._masses[i] * p_local[i] for i in range(self.dof_count)]
        for b in range(self._spec.num_bodies - 1):
            for axis in range(3):
                i = b * 6 + axis
                j = (b + 1) * 6 + axis
                f = dt2 * self._joint_stiffness * (p_local[i] - p_local[j])
                ap[i] += f
                ap[j] -= f
        return ap


@symbolic_verified
def check_rb_6dof_bijection(
    num_bodies: int,
    b1: int,
    c1: int,
    b2: int,
    c2: int,
) -> None:
    """Completeness proof 1: (body_id, component_0..5) maps bijectively into [0, 6*N)."""
    assert num_bodies >= 1
    assert 0 <= b1 < num_bodies
    assert 0 <= b2 < num_bodies
    assert 0 <= c1 < 6
    assert 0 <= c2 < 6

    idx1 = b1 * 6 + c1
    idx2 = b2 * 6 + c2
    assert 0 <= idx1 < num_bodies * 6
    if (b1, c1) != (b2, c2):
        assert idx1 != idx2


@symbolic_verified
def check_rb_grid_coverage(num_bodies: int, threads_per_block: int) -> None:
    """Completeness proof 2: 1D rigid-body grid covers all 6*num_bodies DOFs tightly."""
    assert num_bodies >= 1
    assert 32 <= threads_per_block <= 1024
    assert threads_per_block % 32 == 0

    dofs = num_bodies * 6
    blocks = (dofs + threads_per_block - 1) // threads_per_block
    assert blocks * threads_per_block >= dofs
    assert (blocks - 1) * threads_per_block < dofs
