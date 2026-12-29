"""Standalone Maximal-Coordinate Rigid Body domain package."""

from __future__ import annotations

from examples.multidomain_sim.domains.rigid_body.components import RigidBodyMatVecOp
from examples.multidomain_sim.domains.rigid_body.kernel import RigidBodyKernel
from examples.multidomain_sim.domains.rigid_body.model import RigidBodyIndexModel
from examples.multidomain_sim.domains.rigid_body.spec import RigidBodySpec
from examples.multidomain_sim.domains.rigid_body.workspace import RigidBodyWorkspace

__all__ = [
    "RigidBodyIndexModel",
    "RigidBodyKernel",
    "RigidBodyMatVecOp",
    "RigidBodySpec",
    "RigidBodyWorkspace",
]
