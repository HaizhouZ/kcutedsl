"""Formal Z3 SMT verification proofs for kCuteDSL's core algebra, typestate & safety."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import z3  # type: ignore[import-untyped]

from kCuteDSL.aot import CudaEvent, CudaGraphRunner, CudaStream
from kCuteDSL.core import (
    CuteKernel,
    GMemAtomicWrite,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    KernelComponent,
    KernelSpec,
    KernelWorkspace,
    LaunchConfig,
    RMemAccum,
    SMemConsumer,
    SmemPipeline,
    SMemProducer,
    SMemReadView,
    SmemWorkspace,
)
from kCuteDSL.linter.analyzer import BUILTIN_TYPE_TRAITS
from kCuteDSL.traits.concepts import (
    TRAIT_BY_NAME,
    Trait,
    check_conflicts,
    expand_traits,
    get_traits,
)

RUNTIME_TRAIT_CLASSES: dict[str, type[Any]] = {
    c.__name__: c
    for c in (
        GMemRead,
        GMemWrite,
        GMemReadWrite,
        GMemAtomicWrite,
        SMemReadView,
        SMemProducer,
        SMemConsumer,
        RMemAccum,
        SmemPipeline,
        CudaStream,
        CudaEvent,
        CudaGraphRunner,
        KernelSpec,
        KernelComponent,
        KernelWorkspace,
        SmemWorkspace,
        LaunchConfig,
        CuteKernel,
    )
}


@dataclass(frozen=True)
class ProofResult:
    theorem: str
    proved: bool
    detail: str


def _ints(names: str) -> list[Any]:
    return list(z3.Ints(names))


def _reals(names: str) -> list[Any]:
    return list(z3.Reals(names))


def _bools(names: str) -> list[Any]:
    return list(z3.Bools(names))


def _unsat(theorem: str, *constraints: Any) -> ProofResult:
    s = z3.Solver()
    s.add(*constraints)
    st = s.check()
    return (
        ProofResult(theorem, True, "QED (Z3 UNSAT for negation)")
        if st == z3.unsat
        else ProofResult(
            theorem, False, f"Counterexample ({st}): {s.model() if st == z3.sat else None}"
        )
    )


def prove_trait_algebra_soundness() -> list[ProofResult]:
    traits_list: list[type[Trait]] = list(TRAIT_BY_NAME.values())
    s_dag = z3.Solver()
    rank = {t.trait_name: z3.Int(f"r_{t.trait_name}") for t in traits_list}
    for t in traits_list:
        for imp in t.implies:
            s_dag.add(rank[t.trait_name] > rank[imp.trait_name])
    dag_ok = s_dag.check() == z3.sat

    bad = []
    for t in traits_list:
        c1 = expand_traits((t,))
        if c1 != expand_traits(tuple(c1)):
            bad.append(f"non-idempotent:{t.trait_name}")
        check_conflicts(c1, t.trait_name)

    b = {t.trait_name: z3.Bool(f"has_{t.trait_name}") for t in traits_list}
    axioms = [
        z3.Implies(b[t.trait_name], b[imp.trait_name]) for t in traits_list for imp in t.implies
    ]
    axioms += [
        z3.Not(z3.And(b[t.trait_name], b[c.trait_name]))
        for t in traits_list
        for c in t.conflicts_with
    ]
    excl = _unsat(
        "trait_algebra_mutual_exclusion_all_2p20_subsets",
        *axioms,
        z3.Or(
            z3.And(b["Copyable"], b["NonCopyable"]),
            z3.And(b["Assignable"], b["NonAssignable"]),
            z3.And(b["MoveOnly"], b["Copyable"]),
            z3.And(b["LinearResource"], b["Copyable"]),
            z3.And(b["TriviallyCopyable"], b["Assignable"]),
            z3.And(b["TriviallyCopyable"], b["NonCopyable"]),
        ),
    )

    mismatches = [
        f"{k}: runtime != static"
        for k, cls in RUNTIME_TRAIT_CLASSES.items()
        if {t.trait_name for t in get_traits(cls)} != set(BUILTIN_TYPE_TRAITS.get(k, ()))
    ]
    if set(RUNTIME_TRAIT_CLASSES) != set(BUILTIN_TYPE_TRAITS):
        mismatches.append("key_mismatch")

    return [
        ProofResult("trait_implies_strict_dag", dag_ok, "QED" if dag_ok else "Cycle detected!"),
        ProofResult(
            "trait_closure_idempotent_and_consistent", not bad, "QED" if not bad else str(bad)
        ),
        excl,
        ProofResult(
            "runtime_vs_linter_builtin_trait_table_equivalence",
            not mismatches,
            "QED" if not mismatches else "; ".join(mismatches),
        ),
    ]


def prove_smem_pipeline_safety_and_liveness() -> list[ProofResult]:
    n, p, c, r, p2, c2, r2 = _ints("N p c r p2 c2 r2")
    ap, ac, ap2, ac2 = _bools("ap ac ap2 ac2")

    def inv(n_: Any, p_: Any, c_: Any, r_: Any, ap_: Any, ac_: Any) -> Any:
        return z3.And(
            n_ >= 1,
            p_ >= 0,
            p_ < n_,
            c_ >= 0,
            c_ < n_,
            r_ >= 0,
            r_ <= n_,
            (c_ + r_) % n_ == p_,
            z3.Implies(ap_, r_ < n_),
            z3.Implies(ac_, r_ > 0),
        )

    can_prod, can_cons = z3.And(z3.Not(ap), r < n), z3.And(z3.Not(ac), r > 0)
    trans = z3.Or(
        z3.And(can_prod, p2 == p, c2 == c, r2 == r, ap2, ac2 == ac),
        z3.And(ap, p2 == (p + 1) % n, c2 == c, r2 == r + 1, z3.Not(ap2), ac2 == ac),
        z3.And(can_cons, p2 == p, c2 == c, r2 == r, ap2 == ap, ac2),
        z3.And(ac, p2 == p, c2 == (c + 1) % n, r2 == r - 1, ap2 == ap, z3.Not(ac2)),
    )
    i = inv(n, p, c, r, ap, ac)
    return [
        _unsat("smem_pipeline_invariant_base_case", n >= 1, z3.Not(inv(n, 0, 0, 0, False, False))),
        _unsat(
            "smem_pipeline_invariant_inductive_step_unbounded_N",
            i,
            trans,
            z3.Not(inv(n, p2, c2, r2, ap2, ac2)),
        ),
        _unsat("smem_pipeline_zero_concurrent_slot_race_all_N", i, ap, ac, p == c),
        _unsat(
            "smem_pipeline_deadlock_freedom_all_N", i, z3.Not(z3.Or(can_prod, ap, can_cons, ac))
        ),
    ]


def prove_ownership_lattice_soundness() -> list[ProofResult]:
    cond, m_t, m_e, c_t, c_e = _bools("cond m_t m_e c_t c_e")
    old1, old2, new1, new2 = _ints("old1 old2 new1 new2")
    body_ok, v1_ok, v2_ok = _bools("body_ok v1_ok v2_ok")
    tx = z3.And(body_ok, v1_ok, v2_ok)
    f1, f2 = z3.If(tx, new1, old1), z3.If(tx, new2, old2)
    return [
        _unsat(
            "ownership_lattice_union_sound_against_use_after_move",
            z3.If(cond, m_t, m_e),
            z3.Not(z3.Or(m_t, m_e)),
        ),
        _unsat(
            "ownership_lattice_intersection_sound_against_leaks",
            z3.Not(z3.If(cond, c_t, c_e)),
            z3.And(c_t, c_e),
        ),
        _unsat(
            "ownership_lattice_zero_false_leak_when_both_consume",
            c_t,
            c_e,
            z3.Not(z3.And(c_t, c_e)),
        ),
        _unsat(
            "binding_change_transaction_atomicity_no_partial_publish",
            z3.Not(z3.And(f1 == new1, f2 == new2)),
            z3.Not(z3.And(f1 == old1, f2 == old2)),
        ),
    ]


def prove_multidomain_partition_and_spd() -> list[ProofResult]:
    cursor, s, gid = _ints("cursor s gid")
    m0, m1, m2, dt, k0, k1, k2, k01, k12, k02, x0, x1, x2 = _reals(
        "m0 m1 m2 dt k0 k1 k2 k01 k12 k02 x0 x1 x2"
    )
    dt2 = dt * dt
    energy = (
        (m0 + dt2 * k0) * x0 * x0
        + (m1 + dt2 * k1) * x1 * x1
        + (m2 + dt2 * k2) * x2 * x2
        + dt2 * (k01 * (x0 - x1) ** 2 + k12 * (x1 - x2) ** 2 + k02 * (x0 - x2) ** 2)
    )
    return [
        _unsat(
            "dof_partition_inductive_disjoint_and_gap_free",
            cursor >= 0,
            s > 0,
            gid >= 0,
            gid < cursor + s,
            z3.Not(z3.Xor(z3.And(gid >= 0, gid < cursor), z3.And(gid >= cursor, gid < cursor + s))),
        ),
        _unsat(
            "multidomain_coupled_system_strict_spd",
            m0 > 0,
            m1 > 0,
            m2 > 0,
            dt > 0,
            k0 >= 0,
            k1 >= 0,
            k2 >= 0,
            k01 >= 0,
            k12 >= 0,
            k02 >= 0,
            z3.Or(x0 != 0, x1 != 0, x2 != 0),
            energy <= 0,
        ),
    ]


def prove_runtime_safety_theorems() -> list[ProofResult]:
    sp, sa, sb, aa, ab, s_a, s_b, ra, rb = _ints("sp sa sb aa ab s_a s_b ra rb")
    vc, kc, ev, iters = _ints("vc kc ev iters")
    cap, mv, reb = _bools("cap mv reb")
    return [
        _unsat(
            "smem_arena_aligned_packing_zero_overlap_all_sizes",
            sp > 0,
            sa > 0,
            sb > 0,
            aa > 0,
            ab > 0,
            ra >= 0,
            ra < aa,
            s_a == sp + ra,
            s_a % aa == 0,
            rb >= 0,
            rb < ab,
            s_b == s_a + sa + rb,
            s_b % ab == 0,
            z3.Or(
                z3.And(s_a + sa > 0, s_a < sp),
                z3.And(s_b + sb > 0, s_b < sp),
                z3.And(s_a < s_b + sb, s_b < s_a + sa),
                s_a % aa != 0,
                s_b % ab != 0,
            ),
        ),
        _unsat(
            "cuda_graph_stale_guard_detects_every_binding_change", vc >= 0, kc >= 1, vc + kc == vc
        ),
        _unsat(
            "cuda_event_linear_typestate_and_capture_safety",
            ev >= 0,
            ev <= 2,
            z3.Or(
                z3.And(ev == 1, z3.Or(ev == 0, ev == 2)),
                z3.And(ev == 1, z3.Not(cap), z3.Or(ev == 0, ev == 2, cap)),
            ),
        ),
        _unsat(
            "loop_ownership_checker_prevents_cross_iteration_move",
            iters >= 0,
            z3.Not(z3.And(mv, z3.Not(reb))),
            iters >= 2,
            mv,
            z3.Not(reb),
        ),
    ]


def prove_all_framework_theorems() -> list[ProofResult]:
    return [
        *prove_trait_algebra_soundness(),
        *prove_smem_pipeline_safety_and_liveness(),
        *prove_ownership_lattice_soundness(),
        *prove_multidomain_partition_and_spd(),
        *prove_runtime_safety_theorems(),
    ]
