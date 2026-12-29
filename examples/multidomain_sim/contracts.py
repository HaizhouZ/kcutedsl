"""Design-by-Contract host interfaces for the multidomain_sim example.

Enforced at three levels simultaneously:
1. Module boundaries & public exposure: ``tach.toml`` (``tach check``).
2. Static & O(1) runtime typing: ``basedpyright`` + ``@host_contract`` (``beartype``).
3. Inherited behavioral invariants & Z3 symbolic verification: ``ContractBase`` +
   ``@invariant`` / ``@require`` / ``@ensure`` (``icontract`` + CrossHair).
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Protocol, runtime_checkable

from kCuteDSL.contracts import ContractBase, ensure, host_contract, invariant, require
from kCuteDSL.core import GMemRead, GMemWrite
from kCuteDSL.traits import MoveOnly, traits
from kCuteDSL.types import F32, CuteStreamLike


@runtime_checkable
class LinearOperator(Protocol):
    """Domain-unaware linear system operator consumed by PCG."""

    def apply_matvec(self, x: GMemRead[F32], out: GMemWrite[F32], stream: CuteStreamLike) -> None:
        """Compute y = A x on an explicit CUDA stream without domain knowledge."""
        ...

    def apply_preconditioner(
        self, r: GMemRead[F32], z: GMemWrite[F32], stream: CuteStreamLike
    ) -> None:
        """Compute preconditioned residual z = M^-1 r on an explicit CUDA stream."""
        ...


@invariant(lambda self: self.dof_count() > 0, "Every PhysicsDomain must own at least 1 DOF.")
@traits(MoveOnly)
class PhysicsDomain(ContractBase):
    """Isolated physics domain contract with inherited DbC invariants (LSP)."""

    @abstractmethod
    def dof_count(self) -> int:
        """Return total scalar DOFs owned exclusively by this domain."""
        ...

    @abstractmethod
    def assemble_rhs(self, rhs: GMemWrite[F32], stream: CuteStreamLike) -> None:
        """Assemble domain RHS into an exclusive capability write view."""
        ...


@host_contract
@require(lambda total_dofs, block_size: total_dofs > 0 and 0 < block_size <= 1024)
@ensure(
    lambda total_dofs, block_size, result: (
        result * block_size >= total_dofs and (result - 1) * block_size < total_dofs
    )
)
def compute_domain_grid_blocks(total_dofs: int, block_size: int) -> int:
    """DbC-verified grid block count (runtime icontract + beartype + CrossHair Z3)."""
    return (total_dofs + block_size - 1) // block_size
