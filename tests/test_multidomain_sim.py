"""Tests for multi-domain modular RB + FEM + MPM + PCG architecture & strict isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from examples.multidomain_sim import MultiDomainSimulatorApp
from examples.multidomain_sim.domains.fem import FemIndexModel, FemKernel, FemSpec
from examples.multidomain_sim.domains.mpm import MpmIndexModel, MpmKernel, MpmSpec
from examples.multidomain_sim.domains.rigid_body import (
    RigidBodyIndexModel,
    RigidBodyKernel,
    RigidBodySpec,
)
from examples.multidomain_sim.multidomain import DofPartition, MultiDomainComposer
from examples.multidomain_sim.solver.pcg import PcgIndexModel, PcgKernel, PcgSpec
from hypothesis import given, settings, strategies as st

from kCuteDSL.audit import audit_paths
from kCuteDSL.core import GMemAtomicWrite, GMemReadWrite
from kCuteDSL.linter import lint_paths
from kCuteDSL.testing import run_crosshair
from kCuteDSL.traits import Copyable, MoveOnly, ReadWritable, Writable, has_trait, satisfies

REPO_ROOT = Path(__file__).resolve().parent.parent
MD_ROOT = REPO_ROOT / "examples" / "multidomain_sim"


def _imported_modules(pkg_dir: Path) -> set[str]:
    imports: set[str] = set()
    for py_file in pkg_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
    return imports


def test_strict_zero_cross_imports_between_domains_and_solver() -> None:
    """Prove rigid_body, fem, mpm, and solver/pcg are strictly decoupled packages."""
    packages = {
        "rigid_body": MD_ROOT / "domains" / "rigid_body",
        "fem": MD_ROOT / "domains" / "fem",
        "mpm": MD_ROOT / "domains" / "mpm",
        "pcg": MD_ROOT / "solver" / "pcg",
    }
    forbidden_tokens = {
        "rigid_body": ("domains.fem", "domains.mpm", "solver.pcg"),
        "fem": ("domains.rigid_body", "domains.mpm", "solver.pcg"),
        "mpm": ("domains.rigid_body", "domains.fem", "solver.pcg"),
        "pcg": ("domains.rigid_body", "domains.fem", "domains.mpm"),
    }
    for name, pkg_dir in packages.items():
        found = _imported_modules(pkg_dir)
        for forbidden in forbidden_tokens[name]:
            leaks = [m for m in found if forbidden in m]
            assert not leaks, f"Package '{name}' illegally imports '{leaks}'"


def test_all_four_independent_modules_pass_lint_audit_and_aot_signatures() -> None:
    assert lint_paths([MD_ROOT]) == []
    assert audit_paths([MD_ROOT], check_completeness=True) == []

    assert RigidBodyKernel(RigidBodyKernel.default_spec()).aot_signature().name == "rb_matvec"
    assert FemKernel(FemKernel.default_spec()).aot_signature().name == "fem_matvec"
    assert MpmKernel(MpmKernel.default_spec()).aot_signature().name == "mpm_matvec"
    assert PcgKernel(PcgKernel.default_spec()).aot_signature().name == "pcg_step"


def test_gmem_readwrite_and_atomic_write_traits_and_permissions() -> None:
    rw_buf = [1.0, 2.0]
    rw = GMemReadWrite(rw_buf)
    assert satisfies(rw, MoveOnly, ReadWritable)
    rw.store(rw.load(0) + 5.0, 0)
    assert rw_buf[0] == 6.0

    atom_buf = [0.0, 0.0]
    aw = GMemAtomicWrite(atom_buf)
    assert satisfies(aw, Copyable, Writable)
    assert not has_trait(aw, MoveOnly)
    assert not hasattr(aw, "load")
    assert not hasattr(aw, "store")
    aw.atomic_add(1.5, 1)
    aw.atomic_add(2.5, 1)
    assert atom_buf[1] == 4.0


def test_extensibility_plug_in_fourth_custom_domain_without_touching_existing_modules() -> None:
    """Verify MultiDomainComposer + PcgIndexModel accept a brand-new 4th domain cleanly."""

    class ClothDomainStub:
        @property
        def domain_name(self) -> str:
            return "cloth"

        @property
        def dof_count(self) -> int:
            return 6

        def diagonal_reference(self, dt: float) -> list[float]:
            return [1.0 + dt * dt * 25.0] * 6

        def apply_matvec_reference(self, p_local: list[float], dt: float) -> list[float]:
            d = 1.0 + dt * dt * 25.0
            return [d * v for v in p_local]

    rb = RigidBodyIndexModel(RigidBodySpec(num_bodies=1))
    fem = FemIndexModel(FemSpec(num_nodes=2))
    mpm = MpmIndexModel(MpmSpec(num_grid_nodes=2))
    cloth = ClothDomainStub()

    composer = MultiDomainComposer(
        domains=(rb, fem, mpm, cloth),
        couplings=[
            (("rigid_body", 0), ("fem", 0), 50.0),
            (("fem", 0), ("cloth", 0), 30.0),
        ],
    )
    assert isinstance(composer.partition, DofPartition)
    assert composer.partition.domain_names == ("rigid_body", "fem", "mpm", "cloth")
    assert composer.partition.total_dofs == 6 + 6 + 6 + 6

    pcg = PcgIndexModel(PcgSpec(max_iters=64))
    dt = 0.005
    rhs = [float(i + 1) * 0.1 for i in range(composer.partition.total_dofs)]
    x, iters, res = pcg.solve_matrix_free(
        lambda p: composer.apply_coupled_system_reference(p, dt),
        composer.assemble_diagonal_reference(dt),
        rhs,
        tol=1e-7,
    )
    assert len(x) == 24
    assert iters <= 64
    assert res < 1e-6


@given(
    num_bodies=st.integers(min_value=1, max_value=3),
    num_fem=st.integers(min_value=1, max_value=4),
    num_mpm=st.integers(min_value=1, max_value=4),
    k_joint=st.floats(min_value=1.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    k_fem=st.floats(min_value=1.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    k_mpm=st.floats(min_value=1.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    k_contact=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40)
def test_multidomain_app_coupled_spd_and_pcg_convergence(
    num_bodies: int,
    num_fem: int,
    num_mpm: int,
    k_joint: float,
    k_fem: float,
    k_mpm: float,
    k_contact: float,
) -> None:
    app = MultiDomainSimulatorApp(
        RigidBodySpec(num_bodies=num_bodies),
        FemSpec(num_nodes=num_fem),
        MpmSpec(num_grid_nodes=num_mpm),
        PcgSpec(max_iters=96),
        rb_joint_stiffness=k_joint,
        fem_edge_stiffness=k_fem,
        mpm_grid_stiffness=k_mpm,
        couplings=[
            (("rigid_body", 0), ("fem", 0), k_contact),
            (("fem", 0), ("mpm", 0), k_contact),
        ],
    )
    n = app.partition.total_dofs
    dt = 0.005
    u = [1.0 + 0.15 * i for i in range(n)]
    v = [2.0 - 0.1 * i for i in range(n)]
    au = app.composer.apply_coupled_system_reference(u, dt)
    av = app.composer.apply_coupled_system_reference(v, dt)
    assert sum(u[i] * av[i] for i in range(n)) == pytest.approx(
        sum(au[i] * v[i] for i in range(n)), rel=1e-9, abs=1e-9
    )
    assert sum(u[i] * au[i] for i in range(n)) > 0.0

    rhs = [(-1.0 if i % 2 else 1.0) * (0.25 + 0.05 * i) for i in range(n)]
    x, iters, res = app.step_reference(rhs, dt, tol=1e-7)
    assert len(x) == n
    assert iters <= 96
    assert res < 1e-6


@pytest.mark.symbolic
def test_crosshair_proves_all_multidomain_and_core_partition_contracts() -> None:
    targets = [
        "examples/multidomain_sim/multidomain.py",
        "examples/multidomain_sim/domains/rigid_body/model.py",
        "examples/multidomain_sim/domains/fem/model.py",
        "examples/multidomain_sim/domains/mpm/model.py",
        "examples/multidomain_sim/solver/pcg/model.py",
    ]
    res = run_crosshair(
        targets,
        analysis_kind="asserts",
        per_condition_timeout=2.0,
        per_path_timeout=1.0,
    )
    assert res.ok, f"CrossHair failed on multidomain proofs:\n{res.stdout}\n{res.stderr}"
