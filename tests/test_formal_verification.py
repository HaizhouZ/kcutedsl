"""Formal Z3 SMT verification suite proving kCuteDSL's own core theorems."""

from __future__ import annotations

import pytest

from kCuteDSL.verification import (
    prove_all_framework_theorems,
    prove_multidomain_partition_and_spd,
    prove_ownership_lattice_soundness,
    prove_runtime_safety_theorems,
    prove_smem_pipeline_safety_and_liveness,
    prove_trait_algebra_soundness,
)


@pytest.mark.symbolic
def test_z3_proves_trait_algebra_and_runtime_linter_equivalence() -> None:
    results = prove_trait_algebra_soundness()
    assert len(results) == 4
    for res in results:
        assert res.proved, f"Theorem {res.theorem} failed: {res.detail}"


@pytest.mark.symbolic
def test_z3_proves_smem_pipeline_unbounded_safety_and_deadlock_freedom() -> None:
    results = prove_smem_pipeline_safety_and_liveness()
    assert len(results) == 4
    for res in results:
        assert res.proved, f"Theorem {res.theorem} failed: {res.detail}"


@pytest.mark.symbolic
def test_z3_proves_ownership_branch_lattice_soundness() -> None:
    results = prove_ownership_lattice_soundness()
    assert len(results) == 4
    for res in results:
        assert res.proved, f"Theorem {res.theorem} failed: {res.detail}"


@pytest.mark.symbolic
def test_z3_proves_multidomain_partition_and_spd() -> None:
    results = prove_multidomain_partition_and_spd()
    assert len(results) == 2
    for res in results:
        assert res.proved, f"Theorem {res.theorem} failed: {res.detail}"


@pytest.mark.symbolic
def test_z3_proves_runtime_safety_theorems() -> None:
    results = prove_runtime_safety_theorems()
    assert len(results) == 4
    for res in results:
        assert res.proved, f"Theorem {res.theorem} failed: {res.detail}"


@pytest.mark.symbolic
def test_all_18_framework_theorems_hold() -> None:
    all_results = prove_all_framework_theorems()
    assert len(all_results) == 18
    assert all(r.proved for r in all_results)
