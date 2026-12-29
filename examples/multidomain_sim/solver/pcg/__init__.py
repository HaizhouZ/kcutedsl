"""Standalone physics-agnostic Jacobi-PCG solver package."""

from __future__ import annotations

from examples.multidomain_sim.solver.pcg.components import PcgStepOp
from examples.multidomain_sim.solver.pcg.kernel import PcgKernel
from examples.multidomain_sim.solver.pcg.model import PcgIndexModel
from examples.multidomain_sim.solver.pcg.spec import PcgSpec
from examples.multidomain_sim.solver.pcg.workspace import PcgSmemWorkspace, PcgWorkspace

__all__ = [
    "PcgIndexModel",
    "PcgKernel",
    "PcgSmemWorkspace",
    "PcgSpec",
    "PcgStepOp",
    "PcgWorkspace",
]
