"""Single-source-of-truth rule catalog and ``kcutedsl explain`` CLI."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RuleSpec:
    """Canonical specification for a single ``kCuteDSL`` lint or audit rule."""

    code: str
    category: str
    summary: str
    fix: str
    skill: str
    enforcer: str = "ownership"


_SKILLS = {
    "auth": "skills/kcutedsl-authoring/SKILL.md",
    "aot": "skills/kcutedsl-aot-graph/SKILL.md",
    "test": "skills/kcutedsl-testing/SKILL.md",
    "ver": "skills/kcutedsl-verify/SKILL.md",
}

_RAW_RULES: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "KC101",
        "encapsulation",
        "Private backing field accessed externally.",
        "Expose a narrow @public_access capability view on the owning Workspace/View.",
        "auth",
    ),
    (
        "KC102",
        "immutability",
        "Mutation of self.* inside @cute.kernel or @cute.jit.",
        "Use local SSA values or immutable self.spec constants instead.",
        "auth",
    ),
    (
        "KC103",
        "capability_boundary",
        "Raw cute.Tensor passed directly into @cute.kernel.",
        "Wrap in GMemRead/GMemWrite/GMemReadWrite/GMemAtomicWrite or DynamicExpr.",
        "auth",
    ),
    (
        "KC104",
        "spec_contract",
        "KernelSpec missing @dataclass(frozen=True) or real validate().",
        "Decorate with @dataclass(frozen=True) and assert compile-time invariants.",
        "auth",
    ),
    (
        "KC201",
        "move_only",
        "MoveOnly/NonCopyable value aliased, duplicated, or reused after move.",
        "Transfer ownership once; pass borrowed @public_access views instead.",
        "auth",
    ),
    (
        "KC202",
        "non_assignable",
        "Write attempted on NonAssignable view or KernelSpec.",
        "Use GMemWrite/GMemReadWrite/SMemProducer for mutable targets.",
        "auth",
    ),
    (
        "KC203",
        "linear_resource",
        "LinearResource leaked, reused after consume, or consumed in loop.",
        "Use a 'with' block or explicit commit()/release()/close() exactly once.",
        "auth",
    ),
    (
        "KC204",
        "direction_safety",
        "Read/write direction mismatch on capability view.",
        "Match operation to capability view (GMemRead load, GMemWrite store).",
        "auth",
    ),
    (
        "KC301",
        "smem_allocation",
        "SmemAllocator.allocate_tensor() in dynamic loop or unaligned.",
        "Allocate statically (or range_constexpr) with explicit byte alignment.",
        "auth",
    ),
    (
        "KC302",
        "explicit_loops",
        "Bare Python range(...) inside @cute.kernel.",
        "Explicitly choose cutlass.range(...) or cutlass.range_constexpr(...).",
        "auth",
    ),
    (
        "KC303",
        "jit_hygiene",
        "Forbidden dynamic construct or runtime DbC decorator on GPU.",
        "Remove dynamic/runtime wrappers from @cute.kernel/@cute.jit.",
        "auth",
    ),
    (
        "KC304",
        "ignore_syntax",
        "Malformed or unjustified '# kcutedsl: ignore=...' directive.",
        'Use `# kcutedsl: ignore=KCxxx reason="<concrete >= 8 chars>"`.',
        "ver",
    ),
    (
        "KC401",
        "no_host_communication",
        "Host-device communication or sync inside GPU/launch/operator path.",
        "Remove host sync/D2H/H2D transfer, or exempt with @allow_host_comm(reason='...').",
        "aot",
    ),
    (
        "KC402",
        "stream_discipline",
        "Host launch entrypoint missing explicit 'stream' parameter.",
        "Accept stream: CuteStreamLike and forward to kernel(...).launch(stream=...).",
        "aot",
    ),
    (
        "KC501",
        "oop_entrypoints",
        "Free @cute.kernel/@cute.jit or non-canonical launch*/kernel*.",
        "Place @cute.kernel/@cute.jit on CuteKernel (or @cute.jit on KernelComponent).",
        "auth",
    ),
    (
        "KC502",
        "layer_isolation",
        "Missing CuteKernel[Spec]/@aot_kernel/default_spec() or impure Spec/Model.",
        "Bind CuteKernel[<Op>Spec], add @aot_kernel + default_spec(), keep Spec pure.",
        "auth",
    ),
    (
        "KC503",
        "single_inheritance",
        "Multiple inheritance on a kCuteDSL OOP class.",
        "Use single inheritance plus @traits(...) composition.",
        "auth",
    ),
    (
        "KC504",
        "strict_oop_typing",
        "Missing annotation, public field, weak View[Any], or stream: Any.",
        "Use concrete kCuteDSL.types markers (F32, CuteStreamLike) and self._*.",
        "auth",
    ),
    (
        "KC505",
        "file_purity",
        "Multiple OOP layers in one file or non-canonical suffix.",
        "Split into spec/workspace/components/kernel.py (or @common_kernel in common.py).",
        "auth",
    ),
    (
        "KC506",
        "launch_hygiene",
        "Ad-hoc cute.compile() in launch() or raw tensor to self.kernel().",
        "Wrap tensors in capability views/Workspace; compile via AotCompiler.",
        "aot",
    ),
    (
        "KC507",
        "method_data_separation",
        "KernelComponent owns mutable containers or mutates self.*.",
        "Hold only borrowed views and derived CuTe atoms bound in __init__.",
        "auth",
    ),
    (
        "KC508",
        "workspace_ownership",
        "Workspace has compute loops or non-@public_access buffer exposure.",
        "Move compute to KernelComponent; expose buffers via @public_access views.",
        "auth",
    ),
    (
        "KA101",
        "contract_rigor",
        "Weak @symbolic_verified, trivial assert True, or trivial @icontract.",
        "Write leading precondition + non-tautological postcondition contracts.",
        "test",
    ),
    (
        "KA102",
        "hypothesis_rigor",
        "Hypothesis max_examples < 10 or suppress_health_check.",
        "Keep max_examples >= 10 and fix generators directly.",
        "test",
    ),
    (
        "KA103",
        "tolerance_rigor",
        "Numerical differential tolerance (atol/rtol) exceeds 0.1.",
        "Tighten atol/rtol <= 0.1 or fix numerical discrepancy.",
        "test",
    ),
    (
        "KA104",
        "no_skipped_tests",
        "Unjustified pytest.skip(), @pytest.mark.skip, or @pytest.mark.xfail.",
        "Fix the test or provide an audited exemption with concrete reason.",
        "test",
    ),
    (
        "KA105",
        "no_silent_import_fallback",
        "Silent 'except ImportError: pass' fallback hides missing dependencies.",
        "Fail closed by raising RuntimeError/ImportError with a clear message.",
        "ver",
    ),
    (
        "KA405",
        "no_unscoped_host_comm",
        "Unscoped host-device communication (.cpu/.numpy/.item/.tolist/.synchronize) in GPU code.",
        "Move work to GPU or scope minimal host lines with allow_host_comm(reason='...').",
        "ver",
    ),
    (
        "KA201",
        "ignore_audit",
        "Trivial or filler ignore reason (< 8 chars or 'ok'/'todo'/'hack').",
        "Provide a concrete technical justification >= 8 chars (unsuppressable).",
        "ver",
    ),
    (
        "KA202",
        "anti_hack",
        "Bare ignore, typing.cast, or reflection mutation hack.",
        "Fix the root type/immutability issue without cast/setattr/__dict__.",
        "ver",
    ),
    (
        "KA301",
        "operator_completeness",
        "CuteKernel missing indexed KernelSpec or aot_signature().",
        "Bind CuteKernel[<Op>Spec] and implement aot_signature() -> AotSpec.",
        "aot",
    ),
    (
        "KA302",
        "aot_view_bijection",
        "aot_signature() tensor access modes mismatch launch() views.",
        "Align AotSpec tensor order/access modes 1:1 with launch() views.",
        "aot",
    ),
    (
        "KA401",
        "sealed_module_whitelist",
        "Rogue file, plain class, or free function in enforced_modules.",
        "Use canonical operator files/classes inside sealed modules.",
        "ver",
    ),
    (
        "KA402",
        "sealed_module_backdoor",
        "Bypass GPU/FFI import or direct cute.compile/CUDAGraph.",
        "Route all GPU compilation and execution through kCuteDSL primitives.",
        "ver",
    ),
    (
        "KA403",
        "escaped_gpu_kernel",
        "CuTe DSL kernel/operator defined outside enforced_modules.",
        "Move into a sealed module or register its directory in enforced_modules.",
        "ver",
    ),
    (
        "KA404",
        "strict_ci_integrity",
        "Weakened CI config (pyright, kcutedsl whitelist, tach exact/cycles, empty sealed list).",
        "Restore strict pyright, whitelisted [tool.kcutedsl], enforced_modules, and tach exact.",
        "ver",
    ),
)

_ENFORCERS: dict[str, str] = {
    "KC101": "ast-grep",
    "KC102": "ast-grep",
    "KC103": "ast-grep",
    "KC104": "__init_subclass__",
    "KC201": "ownership",
    "KC202": "basedpyright",
    "KC203": "ownership",
    "KC204": "basedpyright",
    "KC301": "ownership",
    "KC302": "ast-grep",
    "KC303": "ast-grep",
    "KC304": "ownership",
    "KC401": "ast-grep",
    "KC402": "__init_subclass__",
    "KC501": "ast-grep",
    "KC502": "__init_subclass__",
    "KC503": "__init_subclass__",
    "KC504": "ast-grep",
    "KC505": "__init_subclass__",
    "KC506": "ast-grep",
    "KC507": "__init_subclass__",
    "KC508": "ast-grep",
}

RULE_CATALOG: dict[str, RuleSpec] = {
    code: RuleSpec(
        code,
        cat,
        summary,
        fix,
        _SKILLS[sk],
        enforcer=_ENFORCERS.get(code, "auditor" if code.startswith("KA") else "ownership"),
    )
    for code, cat, summary, fix, sk in _RAW_RULES
}


def get_rule(code: str) -> RuleSpec | None:
    """Look up a rule specification by code (case-insensitive)."""
    return RULE_CATALOG.get(code.strip().upper())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kcutedsl-explain",
        description="Look up canonical rule definitions and remediation recipes from code.",
    )
    parser.add_argument("codes", nargs="*", help="Rule code(s) (e.g. KC203 KA401).")
    parser.add_argument("--all", action="store_true", help="List all registered rules.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.all or not args.codes:
        specs = [RULE_CATALOG[k] for k in sorted(RULE_CATALOG)]
    else:
        specs = []
        missing = [raw for raw in args.codes if get_rule(raw) is None]
        if missing:
            print(f"kcutedsl-explain: unknown rule code(s): {', '.join(missing)}")
            return 1
        specs = [RULE_CATALOG[raw.strip().upper()] for raw in args.codes]

    if args.format == "json":
        print(json.dumps([asdict(s) for s in specs], indent=2))
    else:
        for s in specs:
            print(
                f"{s.code} [{s.category}] ({s.skill})\n  Problem: {s.summary}\n  Fix:     {s.fix}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
