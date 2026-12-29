"""Golden OOP CuTe DSL example: Workspace-owned data + separated KernelComponent methods."""

from __future__ import annotations

from examples.tiled_copy.components import TiledCopyLoader, TiledCopyStorer
from examples.tiled_copy.kernel import TiledCopyKernel
from examples.tiled_copy.model import TiledCopyIndexModel
from examples.tiled_copy.spec import TiledCopySpec
from examples.tiled_copy.workspace import TiledCopySmemWorkspace, TiledCopyWorkspace

__all__ = [
    "TiledCopyIndexModel",
    "TiledCopyKernel",
    "TiledCopyLoader",
    "TiledCopySmemWorkspace",
    "TiledCopySpec",
    "TiledCopyStorer",
    "TiledCopyWorkspace",
]
