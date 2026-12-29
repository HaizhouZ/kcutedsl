"""Core OOP primitives: Spec, Workspace, KernelComponent, CuteKernel, Views & SmemArena."""

from __future__ import annotations

from kCuteDSL.core.component import KernelComponent
from kCuteDSL.core.kernel import CuteKernel, allow_host_comm, common_kernel, lightweight_kernel
from kCuteDSL.core.smem_arena import SmemArenaLayout, SmemSliceSpec, align_up
from kCuteDSL.core.spec import IndexModel, KernelSpec, LaunchConfig
from kCuteDSL.core.views import (
    GMemAtomicWrite,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    MemorySpace,
    RMemAccum,
    SMemConsumer,
    SmemPipeline,
    SMemProducer,
    SMemReadView,
    TensorViewBase,
)
from kCuteDSL.core.workspace import (
    KernelWorkspace,
    SmemWorkspace,
    WorkspaceLifetime,
    binding_change,
    private_member,
    public_access,
    require_lifetime,
)

__all__ = [
    "CuteKernel",
    "GMemAtomicWrite",
    "GMemRead",
    "GMemReadWrite",
    "GMemWrite",
    "IndexModel",
    "KernelComponent",
    "KernelSpec",
    "KernelWorkspace",
    "LaunchConfig",
    "MemorySpace",
    "RMemAccum",
    "SMemConsumer",
    "SMemProducer",
    "SMemReadView",
    "SmemArenaLayout",
    "SmemPipeline",
    "SmemSliceSpec",
    "SmemWorkspace",
    "TensorViewBase",
    "WorkspaceLifetime",
    "align_up",
    "allow_host_comm",
    "binding_change",
    "common_kernel",
    "lightweight_kernel",
    "private_member",
    "public_access",
    "require_lifetime",
]
