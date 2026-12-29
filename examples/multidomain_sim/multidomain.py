"""Multi-domain composition primitives: DofPartition, DomainModule, and MultiDomainComposer.

Allows independent physics/compute domain packages (e.g. ``rigid_body``, ``fem``,
``mpm``) and physics-agnostic solvers (e.g. ``pcg``) to remain strictly isolated
while composing over a provably disjoint global DOF partition and a shared
``CudaStream`` / ``CudaGraphRunner``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from kCuteDSL.aot.graph import CudaGraphRunner
from kCuteDSL.aot.stream import CudaStream
from kCuteDSL.contracts import ContractBase, ensure, host_contract, invariant
from kCuteDSL.traits import (
    ConceptError,
    GraphCapturable,
    MoveOnly,
    StreamAware,
    TriviallyCopyable,
    traits,
)


@invariant(lambda self: bool(self.domain), "DofSlice.domain must be non-empty")
@invariant(lambda self: self.offset >= 0, "DofSlice.offset must be non-negative")
@invariant(lambda self: self.size > 0, "DofSlice.size must be positive")
@traits(TriviallyCopyable)
@dataclass(frozen=True)
class DofSlice(ContractBase):
    """Immutable contiguous range ``[offset, offset + size)`` owned by one domain."""

    domain: str
    offset: int
    size: int

    def __post_init__(self) -> None:
        assert self.domain, "DofSlice.domain must be non-empty"
        assert self.offset >= 0, "DofSlice.offset must be non-negative"
        assert self.size > 0, "DofSlice.size must be positive"

    @property
    def end(self) -> int:
        return self.offset + self.size

    def as_slice(self) -> slice:
        return slice(self.offset, self.end)


@invariant(lambda self: len(self.slices) >= 1, "DofPartition requires >= 1 domain")
@invariant(lambda self: self.total_dofs > 0, "DofPartition.total_dofs must be positive")
@traits(TriviallyCopyable)
@dataclass(frozen=True)
class DofPartition(ContractBase):
    """Validated, gap-free, non-overlapping partition of a unified global DOF vector."""

    slices: tuple[DofSlice, ...]

    def __post_init__(self) -> None:
        assert len(self.slices) >= 1, "DofPartition requires at least one domain"
        seen: set[str] = set()
        cursor = 0
        for sl in self.slices:
            assert sl.domain not in seen, f"Duplicate domain '{sl.domain}' in DofPartition"
            assert sl.offset == cursor, (
                f"Non-contiguous DofSlice for '{sl.domain}': expected offset {cursor}, "
                f"got {sl.offset}"
            )
            seen.add(sl.domain)
            cursor = sl.end

    @classmethod
    @host_contract
    @ensure(lambda result: result.total_dofs > 0)
    def from_domain_sizes(cls, domain_sizes: Sequence[tuple[str, int]]) -> DofPartition:
        if not domain_sizes:
            raise ValueError("domain_sizes must be non-empty")
        built: list[DofSlice] = []
        offset = 0
        for name, size in domain_sizes:
            if size <= 0:
                raise ValueError(f"Domain '{name}' DOF count must be positive, got {size}")
            built.append(DofSlice(domain=name, offset=offset, size=size))
            offset += size
        return cls(tuple(built))

    @property
    def total_dofs(self) -> int:
        return self.slices[-1].end

    @property
    def domain_names(self) -> tuple[str, ...]:
        return tuple(s.domain for s in self.slices)

    def slice_for(self, domain: str) -> DofSlice:
        for sl in self.slices:
            if sl.domain == domain:
                return sl
        raise KeyError(f"Unknown domain '{domain}' in DofPartition")

    def domain_of(self, global_dof: int) -> str:
        if not (0 <= global_dof < self.total_dofs):
            raise ValueError(f"global_dof {global_dof} out of range [0, {self.total_dofs})")
        for sl in self.slices:
            if sl.offset <= global_dof < sl.end:
                return sl.domain
        raise AssertionError("Unreachable: DofPartition is gap-free")


@runtime_checkable
class DomainModule(Protocol):
    """Contract satisfied by any self-contained physics/compute domain module."""

    @property
    def domain_name(self) -> str: ...

    @property
    def dof_count(self) -> int: ...

    def apply_matvec_reference(self, p_local: list[float], dt: float) -> list[float]: ...

    def diagonal_reference(self, dt: float) -> list[float]: ...


@traits(MoveOnly, StreamAware, GraphCapturable)
class MultiDomainComposer:
    """Composes independent ``DomainModule`` instances over a disjoint ``DofPartition``.

    Holds private domain registrations and coupling springs, exposes read-only
    partition metadata, applies the coupled SPD system matrix without any domain
    knowing about sibling domains, and supports explicit ``CudaStream`` /
    ``CudaGraphRunner`` multi-kernel launch orchestration.
    """

    def __init__(
        self,
        domains: Sequence[DomainModule],
        couplings: Sequence[tuple[tuple[str, int], tuple[str, int], float]] = (),
    ) -> None:
        if not domains:
            raise ConceptError("MultiDomainComposer requires at least one DomainModule.")
        self._domains: dict[str, DomainModule] = {}
        size_pairs: list[tuple[str, int]] = []
        for dom in domains:
            if dom.domain_name in self._domains:
                raise ConceptError(f"Duplicate domain module '{dom.domain_name}'.")
            self._domains[dom.domain_name] = dom
            size_pairs.append((dom.domain_name, dom.dof_count))
        self._partition = DofPartition.from_domain_sizes(size_pairs)

        resolved_couplings: list[tuple[int, int, float]] = []
        for (dom_a, local_a), (dom_b, local_b), stiffness in couplings:
            if stiffness < 0.0:
                raise ValueError("Coupling stiffness must be non-negative for SPD guarantee")
            sl_a = self._partition.slice_for(dom_a)
            sl_b = self._partition.slice_for(dom_b)
            if not (0 <= local_a < sl_a.size):
                raise ValueError(f"Local DOF {local_a} out of bounds for domain '{dom_a}'")
            if not (0 <= local_b < sl_b.size):
                raise ValueError(f"Local DOF {local_b} out of bounds for domain '{dom_b}'")
            resolved_couplings.append((sl_a.offset + local_a, sl_b.offset + local_b, stiffness))
        self._couplings: tuple[tuple[int, int, float], ...] = tuple(resolved_couplings)

    @property
    def partition(self) -> DofPartition:
        return self._partition

    @property
    def couplings(self) -> tuple[tuple[int, int, float], ...]:
        return self._couplings

    def get_domain(self, name: str) -> DomainModule:
        return self._domains[name]

    def apply_coupled_system_reference(self, p_global: list[float], dt: float) -> list[float]:
        """Compose per-domain matvecs + cross-domain penalty couplings into global ``Ap``."""
        n = self._partition.total_dofs
        if len(p_global) != n:
            raise ValueError(f"Expected global vector of length {n}, got {len(p_global)}")
        ap = [0.0] * n
        for sl in self._partition.slices:
            dom = self._domains[sl.domain]
            p_local = p_global[sl.offset : sl.end]
            ap_local = dom.apply_matvec_reference(p_local, dt)
            if len(ap_local) != sl.size:
                raise ConceptError(
                    f"Domain '{sl.domain}' returned {len(ap_local)} values, expected {sl.size}."
                )
            ap[sl.offset : sl.end] = ap_local

        dt2 = dt * dt
        for gi, gj, k_ij in self._couplings:
            force = dt2 * k_ij * (p_global[gi] - p_global[gj])
            ap[gi] += force
            ap[gj] -= force
        return ap

    def assemble_diagonal_reference(self, dt: float) -> list[float]:
        """Assemble global SPD diagonal across all domains plus coupling contributions."""
        n = self._partition.total_dofs
        diag = [0.0] * n
        for sl in self._partition.slices:
            dom = self._domains[sl.domain]
            diag[sl.offset : sl.end] = dom.diagonal_reference(dt)

        dt2 = dt * dt
        for gi, gj, k_ij in self._couplings:
            if gi != gj:
                diag[gi] += dt2 * k_ij
                diag[gj] += dt2 * k_ij
        return diag

    def launch_sequence(
        self,
        stages: Sequence[Callable[[CudaStream], None]],
        *,
        stream: CudaStream,
    ) -> None:
        """Dispatch an ordered multi-domain kernel sequence onto one explicit ``CudaStream``."""
        for stage in stages:
            stage(stream)

    def capture_sequence(
        self,
        stages: Sequence[Callable[[CudaStream], None]],
        *,
        warmup_iters: int = 3,
    ) -> CudaGraphRunner:
        """Capture the full multi-domain kernel pipeline into a reusable ``CudaGraphRunner``."""
        runner = CudaGraphRunner(warmup_iters=warmup_iters)
        runner.capture(lambda st: self.launch_sequence(stages, stream=st), owner=self)
        return runner


def check_dof_partition_three_way_disjoint(
    s0: int,
    s1: int,
    s2: int,
    gid: int,
) -> None:
    """CrossHair Z3 proof: 3-domain partition is contiguous, gap-free, and strictly disjoint."""
    assert s0 > 0
    assert s1 > 0
    assert s2 > 0
    assert 0 <= gid < s0 + s1 + s2

    in0 = 0 <= gid < s0
    in1 = s0 <= gid < s0 + s1
    in2 = s0 + s1 <= gid < s0 + s1 + s2
    assert int(in0) + int(in1) + int(in2) == 1
