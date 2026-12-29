"""Thin multi-domain composition app wiring independent RB, FEM, MPM, and PCG packages."""

from __future__ import annotations

from collections.abc import Sequence

from examples.multidomain_sim.domains.fem import FemIndexModel, FemSpec
from examples.multidomain_sim.domains.mpm import MpmIndexModel, MpmSpec
from examples.multidomain_sim.domains.rigid_body import RigidBodyIndexModel, RigidBodySpec
from examples.multidomain_sim.multidomain import DofPartition, MultiDomainComposer
from examples.multidomain_sim.solver.pcg import PcgIndexModel, PcgSpec
from kCuteDSL.traits import MoveOnly, traits


@traits(MoveOnly)
class MultiDomainSimulatorApp:
    """Thin composition root plugging isolated domain modules into the unified PCG solver."""

    def __init__(
        self,
        rb_spec: RigidBodySpec,
        fem_spec: FemSpec,
        mpm_spec: MpmSpec,
        pcg_spec: PcgSpec,
        *,
        rb_joint_stiffness: float = 200.0,
        fem_edge_stiffness: float = 150.0,
        mpm_grid_stiffness: float = 80.0,
        couplings: Sequence[tuple[tuple[str, int], tuple[str, int], float]] = (),
    ) -> None:
        self._rb = RigidBodyIndexModel(rb_spec, joint_stiffness=rb_joint_stiffness)
        self._fem = FemIndexModel(fem_spec, edge_stiffness=fem_edge_stiffness)
        self._mpm = MpmIndexModel(mpm_spec, grid_stiffness=mpm_grid_stiffness)
        self._pcg = PcgIndexModel(pcg_spec)
        self._composer = MultiDomainComposer(
            domains=(self._rb, self._fem, self._mpm),
            couplings=couplings,
        )

    @property
    def partition(self) -> DofPartition:
        return self._composer.partition

    @property
    def composer(self) -> MultiDomainComposer:
        return self._composer

    def step_reference(
        self,
        rhs: list[float],
        dt: float,
        *,
        tol: float = 1e-7,
    ) -> tuple[list[float], int, float]:
        """Solve one coupled implicit RB + FEM + MPM step via the physics-agnostic PCG solver."""
        diag = self._composer.assemble_diagonal_reference(dt)
        return self._pcg.solve_matrix_free(
            lambda p: self._composer.apply_coupled_system_reference(p, dt),
            diag,
            rhs,
            tol=tol,
        )
