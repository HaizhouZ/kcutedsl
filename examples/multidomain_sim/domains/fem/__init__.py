"""Standalone FEM 3-DOF elasticity domain package."""

from __future__ import annotations

from examples.multidomain_sim.domains.fem.components import FemMatVecOp
from examples.multidomain_sim.domains.fem.kernel import FemKernel
from examples.multidomain_sim.domains.fem.model import FemIndexModel
from examples.multidomain_sim.domains.fem.spec import FemSpec
from examples.multidomain_sim.domains.fem.workspace import FemWorkspace

__all__ = [
    "FemIndexModel",
    "FemKernel",
    "FemMatVecOp",
    "FemSpec",
    "FemWorkspace",
]
