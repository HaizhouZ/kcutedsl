"""Path-sensitive ownership (KC201), linear-resource (KC203), and SMEM (KC301) analyzer.

Syntactic rules live in Rust ``ast-grep`` (``rules/kcutedsl.yml``); typing/visibility/direction
rules live in ``basedpyright --strict``; OOP class invariants live in ``__init_subclass__``.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

from kCuteDSL.linter.ast_grep import run_ast_grep, run_ast_grep_source
from kCuteDSL.linter.models import Diagnostic, Severity, parse_inline_ignores
from kCuteDSL.traits.concepts import TRAIT_BY_NAME, Trait

_RAW_BUILTIN_TRAITS: dict[str, str] = {
    "GMemRead": "Copyable NonAssignable Tileable Sliceable Alignable AsyncCopySource DynamicExpr",
    "GMemWrite": "MoveOnly Writable Tileable Sliceable Alignable DynamicExpr",
    "GMemReadWrite": "MoveOnly ReadWritable Tileable Sliceable Alignable DynamicExpr",
    "GMemAtomicWrite": "Copyable Writable Alignable DynamicExpr",
    "SMemReadView": "Copyable NonAssignable Readable Tileable Sliceable Alignable DynamicExpr",
    "SMemProducer": "MoveOnly AsyncCopyDest LinearResource DynamicExpr",
    "SMemConsumer": "MoveOnly NonAssignable Readable LinearResource DynamicExpr",
    "RMemAccum": "MoveOnly ReadWritable DynamicExpr",
    "SmemPipeline": "MoveOnly LinearResource",
    "CudaStream": "Copyable NonAssignable StreamAware",
    "CudaEvent": "MoveOnly LinearResource StreamAware",
    "CudaGraphRunner": "MoveOnly LinearResource StreamAware",
    "KernelSpec": "TriviallyCopyable",
    "KernelComponent": "NonAssignable DynamicExpr",
    "KernelWorkspace": "MoveOnly DynamicExpr",
    "SmemWorkspace": "MoveOnly LinearResource",
    "LaunchConfig": "TriviallyCopyable",
    "CuteKernel": "GraphCapturable AotExportable",
}
LINEAR_TERMINAL_METHODS = frozenset({"commit", "release", "close"})
FACTORY_RETURN_TYPES = {
    "produce": "SMemProducer",
    "consume": "SMemConsumer",
    "produce_stage": "SMemProducer",
    "consume_stage": "SMemConsumer",
    "as_read_view": "SMemReadView",
}
_PRESERVING_METHODS = frozenset({"tile", "slice"})
_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
)


def _expand_traits(names: set[str]) -> frozenset[str]:
    out, stack = set(), list(names)
    while stack:
        n = stack.pop()
        if n not in out:
            out.add(n)
            tr: type[Trait] | None = TRAIT_BY_NAME.get(n)
            if tr is not None:
                stack.extend(imp.trait_name for imp in tr.implies)
    return frozenset(out)


BUILTIN_TYPE_TRAITS: dict[str, frozenset[str]] = {
    k: _expand_traits(set(v.split())) for k, v in _RAW_BUILTIN_TRAITS.items()
}


def attr_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        p = attr_chain(node.value)
        return f"{p}.{node.attr}" if p else node.attr
    if isinstance(node, ast.Subscript):
        return attr_chain(node.value)
    return attr_chain(node.func) if isinstance(node, ast.Call) else ""


def base_type_name(ann: ast.AST | None) -> str | None:
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    if isinstance(ann, ast.Subscript):
        return base_type_name(ann.value)
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        raw = ann.value.split("[", 1)[0].strip()
        return raw.rsplit(".", 1)[-1] if raw else None
    return None


def decorator_names(decs: list[ast.expr]) -> set[str]:
    return {x for d in decs if (c := attr_chain(d)) for x in (c, c.rsplit(".", 1)[-1])}


def _is_ctor_call(call: ast.Call, known: dict[str, frozenset[str]]) -> bool:
    if (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Call)
        and isinstance(call.func.value.func, ast.Name)
        and call.func.value.func.id == "super"
    ):
        return False
    callee = attr_chain(call.func).rsplit(".", 1)[-1]
    return bool(callee) and (
        callee in known or (callee[0].isupper() and isinstance(call.func, ast.Name))
    )


class FileAnalyzer:
    """Path-sensitive ownership (KC201), linear-resource (KC203), and SMEM (KC301) analyzer."""

    def __init__(
        self,
        source: str,
        path: str | Path,
        *,
        external_type_traits: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self.source, self.path = source, str(path)
        self.diagnostics: list[Diagnostic] = []
        self.type_traits = dict(BUILTIN_TYPE_TRAITS)
        if external_type_traits:
            self.type_traits.update(external_type_traits)

    def analyze(self, *, run_ast_grep_check: bool = True) -> list[Diagnostic]:
        sup, ignore_diags = parse_inline_ignores(self.source, self.path)
        self.diagnostics.extend(ignore_diags)
        try:
            tree = ast.parse(self.source, filename=self.path)
        except SyntaxError as exc:
            self.diagnostics.append(
                Diagnostic(
                    "KC000", f"SyntaxError: {exc.msg}", self.path, exc.lineno or 1, exc.offset or 1
                )
            )
            return self.diagnostics

        self.index_classes(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._check_function(node)

        out = [
            d for d in self.diagnostics if d.code == "KC304" or d.code not in sup.get(d.line, set())
        ]
        if run_ast_grep_check:
            seen = {(d.path, d.line, d.col, d.code) for d in out}
            for d in run_ast_grep_source(
                self.source, path=self.path, prefix="KC", suppressions=sup
            ):
                if (d.path, d.line, d.col, d.code) not in seen:
                    out.append(d)
        out.sort(key=lambda d: (d.line, d.col, d.code))
        return out

    def _emit(self, code: str, node: ast.AST, msg: str) -> None:
        self.diagnostics.append(
            Diagnostic(
                code,
                msg,
                self.path,
                getattr(node, "lineno", 1),
                getattr(node, "col_offset", 0) + 1,
                Severity.ERROR,
            )
        )

    def index_classes(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            inh = {
                t
                for b in node.bases
                if (bn := base_type_name(b)) in self.type_traits
                for t in self.type_traits[bn]
            }
            dec = {
                attr_chain(a).rsplit(".", 1)[-1]
                for d in node.decorator_list
                if isinstance(d, ast.Call) and attr_chain(d.func).rsplit(".", 1)[-1] == "traits"
                for a in d.args
                if attr_chain(a)
            }
            if comb := _expand_traits(inh | dec):
                self.type_traits[node.name] = comb

    def _check_function(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        vtypes: dict[str, str] = {
            a.arg: tn
            for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
            if (tn := base_type_name(a.annotation)) and tn in self.type_traits
        }
        moved: dict[str, int] = {}
        unmanaged: dict[str, ast.AST] = {}
        consumed: set[str] = set()
        returned: set[str] = set()

        def traits_of(name: str) -> frozenset[str]:
            return self.type_traits.get(vtypes.get(name, ""), frozenset())

        def infer_type(expr: ast.AST | None) -> str | None:
            if isinstance(expr, ast.Name):
                return vtypes.get(expr.id)
            if isinstance(expr, ast.Call):
                if isinstance(expr.func, ast.Name) and expr.func.id in self.type_traits:
                    return expr.func.id
                if isinstance(expr.func, ast.Attribute):
                    m = expr.func.attr
                    if m in FACTORY_RETURN_TYPES:
                        return FACTORY_RETURN_TYPES[m]
                    if m in _PRESERVING_METHODS:
                        return infer_type(expr.func.value)
                    if m in self.type_traits:
                        return m
            return None

        def check_use(node: ast.Name) -> None:
            if (v := node.id) not in moved:
                return
            tr = traits_of(v)
            if "LinearResource" in tr and v in consumed:
                self._emit(
                    "KC203", node, f"Use-after-consume of LinearResource '{v}' (line {moved[v]})."
                )
            elif tr & {"MoveOnly", "NonCopyable"}:
                self._emit("KC201", node, f"Use-after-move of MoveOnly '{v}' (line {moved[v]}).")

        def bind(
            targets: list[ast.expr], value: ast.expr | None, ann: ast.expr | None, st: ast.stmt
        ) -> None:
            if value is not None:
                walk_expr(value, consume_moves=True)
            rt = infer_type(value)
            if isinstance(value, ast.Name) and (traits_of(value.id) & {"MoveOnly", "NonCopyable"}):
                moved[value.id] = st.lineno
                consumed.discard(value.id)
                unmanaged.pop(value.id, None)
            at = base_type_name(ann) if ann is not None else None
            res = at if at and at in self.type_traits else rt
            for tgt in targets:
                if isinstance(tgt, ast.Name) and res:
                    if tgt.id in unmanaged and tgt.id not in consumed:
                        self._emit(
                            "KC203",
                            unmanaged[tgt.id],
                            f"LinearResource '{tgt.id}' overwritten before being consumed.",
                        )
                    vtypes[tgt.id] = res
                    moved.pop(tgt.id, None)
                    consumed.discard(tgt.id)
                    if value is not None and "LinearResource" in self.type_traits.get(
                        res, frozenset()
                    ):
                        unmanaged[tgt.id] = st

        def walk_expr(expr: ast.AST | None, *, consume_moves: bool = False) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Name):
                if isinstance(expr.ctx, ast.Load):
                    check_use(expr)
                return
            if isinstance(expr, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
                items = (
                    [
                        x
                        for k, v in zip(expr.keys, expr.values, strict=True)
                        for x in ([k, v] if k else [v])
                    ]
                    if isinstance(expr, ast.Dict)
                    else list(expr.elts)
                )
                seen_p: set[str] = set()
                for it in items:
                    walk_expr(it)
                    if isinstance(it, ast.Name) and (
                        traits_of(it.id) & {"MoveOnly", "NonCopyable"}
                    ):
                        if it.id in seen_p:
                            self._emit(
                                "KC201", it, f"Duplicate MoveOnly '{it.id}' packed into container."
                            )
                        seen_p.add(it.id)
                        if consume_moves:
                            moved[it.id] = it.lineno
                            unmanaged.pop(it.id, None)
                return
            if isinstance(expr, ast.Call):
                args = [*expr.args, *(kw.value for kw in expr.keywords)]
                seen_m, moved_ctor, is_ctor = set(), [], _is_ctor_call(expr, self.type_traits)
                for a in args:
                    if isinstance(a, ast.Name) and (tr := traits_of(a.id)) & {
                        "MoveOnly",
                        "NonCopyable",
                    }:
                        if a.id in seen_m:
                            self._emit("KC201", a, f"MoveOnly '{a.id}' passed multiple times.")
                        seen_m.add(a.id)
                        if is_ctor and "LinearResource" not in tr:
                            moved_ctor.append(a.id)
                if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name):
                    recv, meth = expr.func.value.id, expr.func.attr
                    check_use(expr.func.value)
                    for a in args:
                        walk_expr(a)
                    if meth in LINEAR_TERMINAL_METHODS and "LinearResource" in traits_of(recv):
                        consumed.add(recv)
                        moved[recv] = getattr(expr, "lineno", 1)
                    return
                walk_expr(expr.func)
                for a in args:
                    walk_expr(a)
                for tv in moved_ctor:
                    moved[tv] = getattr(expr, "lineno", 1)
                return
            for ch in ast.iter_child_nodes(expr):
                walk_expr(ch)

        def snap() -> tuple[dict[str, str], dict[str, int], set[str], dict[str, ast.AST]]:
            return dict(vtypes), dict(moved), set(consumed), dict(unmanaged)

        def restore(s: tuple[dict[str, str], dict[str, int], set[str], dict[str, ast.AST]]) -> None:
            for dst, src in ((vtypes, s[0]), (moved, s[1]), (unmanaged, s[3])):
                dst.clear()
                dst.update(src)  # type: ignore[arg-type]
            consumed.clear()
            consumed.update(s[2])

        def walk_loop(
            loop: ast.For | ast.While, *, body_loop: bool, is_ce: bool, outer_loop: bool
        ) -> None:
            pre_v, pre_m, pre_c = set(vtypes), dict(moved), set(consumed)
            assigned = {
                n.id
                for s in loop.body
                for n in ast.walk(s)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            }
            walk_block(loop.body, in_loop=body_loop)
            for v, ml in list(moved.items()):
                if v in pre_v and v not in pre_m and v not in assigned:
                    tr = traits_of(v)
                    if "LinearResource" in tr and v in consumed:
                        self._emit(
                            "KC203",
                            loop,
                            f"Outer LinearResource '{v}' consumed in loop (line {ml}).",
                        )
                    elif tr & {"MoveOnly", "NonCopyable"}:
                        self._emit(
                            "KC201", loop, f"Outer MoveOnly '{v}' moved in loop (line {ml})."
                        )
            if not is_ce:
                consumed.difference_update(pre_v - pre_c)
            walk_block(loop.orelse, in_loop=outer_loop)

        def walk_block(stmts: list[ast.stmt], *, in_loop: bool = False) -> None:
            for st in stmts:
                if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)):
                    for sub in ast.walk(st):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "allocate_tensor"
                        ):
                            if in_loop:
                                self._emit(
                                    "KC301",
                                    sub,
                                    "SmemAllocator.allocate_tensor() forbidden in dynamic loop.",
                                )
                            if not (
                                len(sub.args) >= 3
                                or any(
                                    kw.arg in {"byte_alignment", "alignment"} for kw in sub.keywords
                                )
                            ):
                                self._emit(
                                    "KC301",
                                    sub,
                                    "SmemAllocator.allocate_tensor() requires explicit alignment.",
                                )
                if isinstance(st, ast.Assign):
                    bind(st.targets, st.value, None, st)
                elif isinstance(st, ast.AnnAssign):
                    bind([st.target], st.value, st.annotation, st)
                elif isinstance(st, (ast.AugAssign, ast.Expr)):
                    walk_expr(st.value)
                elif isinstance(st, ast.Assert):
                    walk_expr(st.test)
                    walk_expr(st.msg)
                elif isinstance(st, ast.Return) and st.value is not None:
                    walk_expr(st.value, consume_moves=True)
                    if isinstance(st.value, ast.Name):
                        returned.add(st.value.id)
                elif isinstance(st, ast.With):
                    bound: list[str] = []
                    for item in st.items:
                        walk_expr(item.context_expr)
                        if isinstance(item.optional_vars, ast.Name) and (
                            ct := infer_type(item.context_expr)
                        ):
                            vn = item.optional_vars.id
                            vtypes[vn] = ct
                            moved.pop(vn, None)
                            consumed.discard(vn)
                            unmanaged.pop(vn, None)
                            if "LinearResource" in self.type_traits.get(ct, frozenset()):
                                bound.append(vn)
                    walk_block(st.body, in_loop=in_loop)
                    for vn in bound:
                        consumed.add(vn)
                        moved[vn] = st.end_lineno or st.lineno
                elif isinstance(st, ast.For):
                    is_ce = (
                        isinstance(st.iter, ast.Call)
                        and attr_chain(st.iter.func).rsplit(".", 1)[-1] == "range_constexpr"
                    )
                    walk_expr(st.iter)
                    walk_loop(st, body_loop=in_loop or not is_ce, is_ce=is_ce, outer_loop=in_loop)
                elif isinstance(st, ast.While):
                    walk_expr(st.test)
                    walk_loop(st, body_loop=True, is_ce=False, outer_loop=in_loop)
                elif isinstance(st, ast.If):
                    walk_expr(st.test)
                    s0 = snap()
                    walk_block(st.body, in_loop=in_loop)
                    th = snap()
                    restore(s0)
                    walk_block(st.orelse, in_loop=in_loop)
                    el = snap()
                    restore((s0[0] | th[0] | el[0], th[1] | el[1], th[2] & el[2], dict(s0[3])))
                    for bu, bc in ((th[3], th[2]), (el[3], el[2])):
                        for v, cnode in bu.items():
                            if v not in s0[3] and v not in bc:
                                unmanaged[v] = cnode
                elif isinstance(st, ast.Try):
                    for blk in (st.body, *(h.body for h in st.handlers), st.orelse, st.finalbody):
                        walk_block(blk, in_loop=in_loop)

        walk_block(fn.body, in_loop=False)
        for vn, cnode in unmanaged.items():
            if vn not in consumed and vn not in returned:
                self._emit(
                    "KC203", cnode, f"LinearResource '{vn}' ({vtypes.get(vn)}) never consumed."
                )


def collect_project_type_traits(paths: Sequence[str | Path]) -> dict[str, frozenset[str]]:
    traits = dict(BUILTIN_TYPE_TRAITS)
    for fp in discover_python_files(paths):
        src = fp.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(fp))
        except SyntaxError:
            continue
        h = FileAnalyzer(src, fp)
        h.index_classes(tree)
        traits.update(h.type_traits)
    return traits


def lint_source(
    source: str,
    path: str | Path = "<memory>",
    *,
    external_type_traits: dict[str, frozenset[str]] | None = None,
    run_ast_grep_check: bool = True,
) -> list[Diagnostic]:
    return FileAnalyzer(source, path, external_type_traits=external_type_traits).analyze(
        run_ast_grep_check=run_ast_grep_check
    )


def lint_file(
    path: str | Path,
    *,
    external_type_traits: dict[str, frozenset[str]] | None = None,
    run_ast_grep_check: bool = True,
) -> list[Diagnostic]:
    p = Path(path)
    return lint_source(
        p.read_text(encoding="utf-8"),
        p,
        external_type_traits=external_type_traits,
        run_ast_grep_check=run_ast_grep_check,
    )


def discover_python_files(paths: Sequence[str | Path]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file() and p.suffix == ".py":
            out.append(p)
        elif p.is_dir():
            out.extend(
                c
                for c in sorted(p.rglob("*.py"))
                if not any(part in _SKIP_DIRS for part in c.parts)
            )
    return out


def lint_paths(
    paths: Sequence[str | Path],
    *,
    select: set[str] | None = None,
    ignore: set[str] | None = None,
) -> list[Diagnostic]:
    ext = collect_project_type_traits(paths)
    res = [
        d
        for fp in discover_python_files(paths)
        for d in lint_file(fp, external_type_traits=ext, run_ast_grep_check=False)
        if (not select or d.code in select) and (not ignore or d.code not in ignore)
    ]
    seen = {(d.path, d.line, d.col, d.code) for d in res}
    for d in run_ast_grep(paths, prefix="KC"):
        if (
            (not select or d.code in select)
            and (not ignore or d.code not in ignore)
            and (d.path, d.line, d.col, d.code) not in seen
        ):
            res.append(d)
    res.sort(key=lambda d: (d.path, d.line, d.col, d.code))
    return res
