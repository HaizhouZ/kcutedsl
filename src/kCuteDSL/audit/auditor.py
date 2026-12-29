"""Independent anti-cheating, sealed-module, and AOT-bijection auditor (KA101-KA404)."""

from __future__ import annotations

import ast
import io
import re
import tokenize
import tomllib
from collections.abc import Sequence
from pathlib import Path

from kCuteDSL.config import KCuteConfig
from kCuteDSL.linter.analyzer import (
    attr_chain as _attr_chain,
    base_type_name as _base_type_name,
    decorator_names as _decorator_names,
    discover_python_files,
)
from kCuteDSL.linter.ast_grep import run_ast_grep, run_ast_grep_source
from kCuteDSL.linter.models import Diagnostic, Severity, parse_inline_ignores

_FILLER_REASONS = frozenset(
    ["ok", "todo", "fixme", "temp", "tmp", "hack", "bypass", "ignore", "later", "wip", "test"]
)
_IGNORE_REASON_RE = re.compile(
    r"#\s*kcutedsl\s*:\s*ignore\s*=\s*[A-Za-z0-9_,\s-]+?\s+reason\s*=\s*"
    r"(?:\"([^\"]*)\"|'([^']*)'|(\S+))\s*$"
)
_TOLERANCE_CALLEES = frozenset(
    {"assert_kernel_matches_ref", "assert_graph_capture_matches_eager", "assert_close", "allclose"}
)
_SUPPRESSIBLE_AUDIT_CODES = frozenset({"KA103", "KA104"})
_CANONICAL_SEALED_FILES = frozenset(
    [
        "__init__.py",
        "common.py",
        "spec.py",
        "workspace.py",
        "components.py",
        "kernel.py",
        "model.py",
    ]
)
_CANONICAL_SEALED_BASES = frozenset(
    [
        "KernelSpec",
        "KernelWorkspace",
        "SmemWorkspace",
        "KernelComponent",
        "CuteKernel",
        "IndexModel",
        "ContractBase",
        "Protocol",
    ]
)
_ALLOWED_SEALED_IMPORT_ROOTS = frozenset(
    [
        "__future__",
        "abc",
        "collections",
        "dataclasses",
        "enum",
        "functools",
        "math",
        "typing",
        "typing_extensions",
        "kCuteDSL",
        "cutlass",
    ]
)
_FORBIDDEN_BYPASS_CALLS = frozenset(
    {"cute.compile", "cutlass.cute.compile", "torch.cuda.CUDAGraph", "torch.cuda.synchronize"}
)
_GPU_OP_BASES = frozenset({"CuteKernel", "KernelWorkspace", "SmemWorkspace", "KernelComponent"})
_ALLOWED_PYRIGHT_KEYS = frozenset(
    [
        "pythonVersion",
        "include",
        "exclude",
        "typeCheckingMode",
        "venvPath",
        "venv",
        "extraPaths",
        "executionEnvironments",
    ]
)
_ALLOWED_PYRIGHT_NON_ERROR = frozenset(
    {
        ("reportMissingImports", "warning"),
        ("reportMissingTypeStubs", "none"),
        ("reportUnknownMemberType", "none"),
        ("reportUnknownVariableType", "none"),
        ("reportUnknownArgumentType", "none"),
        ("reportUnknownLambdaType", "none"),
    }
)
_ALLOWED_KCUTEDSL_STRICT_KEYS = frozenset(
    [
        "strict_ci",
        "strict-ci",
        "enforced_modules",
        "enforced-modules",
        "lint_paths",
        "lint-paths",
        "test_paths",
        "test-paths",
        "symbolic_targets",
        "symbolic-targets",
        "lightweight_max_lines",
        "lightweight-max-lines",
    ]
)
_VIEW_TO_ACCESS = {
    "GMemRead": "read",
    "GMemWrite": "write",
    "GMemAtomicWrite": "write",
    "GMemReadWrite": "readwrite",
}
_CUTE_DECS = frozenset({"cute.kernel", "cutlass.cute.kernel", "cute.jit", "cutlass.cute.jit"})
_ALLOWED_SEALED_TOP_STMTS = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.FunctionDef,
    ast.Assign,
    ast.AnnAssign,
    ast.Expr,
)
_ALLOWED_SEALED_BODY_STMTS = (
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.Expr,
    ast.Return,
    ast.Pass,
    ast.Assert,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.With,
    ast.Raise,
)


def _is_trivial_expr(test: ast.expr) -> bool:
    if isinstance(test, ast.Constant) and bool(test.value) is True:
        return True
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], (ast.Eq, ast.Is, ast.LtE, ast.GtE))
        and len(test.comparators) == 1
        and ast.dump(test.left) == ast.dump(test.comparators[0])
    )


def _num_const(node: ast.expr) -> float | None:
    return (
        float(node.value)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
        else None
    )


def _cls_base_names(cls: ast.ClassDef) -> set[str]:
    return {
        _attr_chain(b.value if isinstance(b, ast.Subscript) else b).rsplit(".", 1)[-1]
        for b in cls.bases
    }


def _is_under_any(file_path: Path, roots: Sequence[Path]) -> bool:
    resolved = file_path.resolve()
    return any(resolved == r or r in resolved.parents for r in roots)


def _diag(
    code: str, msg: str, path: str, node: ast.AST | None = None, hint: str = ""
) -> Diagnostic:
    return Diagnostic(
        code=code,
        message=msg,
        path=path,
        line=getattr(node, "lineno", 1) if node else 1,
        col=(getattr(node, "col_offset", 0) + 1) if node else 1,
        severity=Severity.ERROR,
        hint=hint,
    )


def audit_source(
    source: str, path: str | Path = "<memory>", *, run_ast_grep_check: bool = True
) -> list[Diagnostic]:
    """Run single-file anti-cheating audit checks (KA101-KA202)."""
    path_str = str(path)
    suppressions, ignore_diags = parse_inline_ignores(source, path_str)
    diags: list[Diagnostic] = list(ignore_diags)

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError:
        tokens = []
    for tok in tokens:
        if tok.type == tokenize.COMMENT and (m := _IGNORE_REASON_RE.search(tok.string)):
            reason = (m.group(1) or m.group(2) or m.group(3) or "").strip()
            if len(reason) < 8 or reason.lower().strip(".! ") in _FILLER_REASONS:
                diags.append(
                    Diagnostic(
                        "KA201",
                        f"Trivial suppression reason {reason!r} is rejected by audit.",
                        path_str,
                        tok.start[0],
                        tok.start[1] + 1,
                        hint="Provide a concrete technical justification (>= 8 chars, non-filler).",
                    )
                )

    try:
        tree = ast.parse(source, filename=path_str)
    except SyntaxError:
        return diags

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and (dn := _attr_chain(dec.func).rsplit(".", 1)[-1])
                    in {"require", "ensure", "invariant"}
                    and dec.args
                    and isinstance(dec.args[0], ast.Lambda)
                    and _is_trivial_expr(dec.args[0].body)
                ):
                    diags.append(
                        _diag(
                            "KA101",
                            f"Trivial '@{dn}' contract on '{node.name}' is forbidden.",
                            path_str,
                            dec,
                        )
                    )

        if isinstance(node, ast.FunctionDef):
            if node.name == "validate":
                for a in (
                    n
                    for n in ast.walk(node)
                    if isinstance(n, ast.Assert) and _is_trivial_expr(n.test)
                ):
                    diags.append(
                        _diag(
                            "KA101",
                            "Trivial/tautological assert inside validate() is forbidden.",
                            path_str,
                            a,
                        )
                    )

            decs = _decorator_names(node.decorator_list)
            if decs & {"symbolic_verified", "kCuteDSL.testing.symbolic_verified"}:
                first = next(
                    (
                        s
                        for s in node.body
                        if not (
                            isinstance(s, ast.Expr)
                            and isinstance(s.value, ast.Constant)
                            and isinstance(s.value.value, str)
                        )
                    ),
                    None,
                )
                if not isinstance(first, ast.Assert):
                    diags.append(
                        _diag(
                            "KA101",
                            f"@symbolic_verified '{node.name}' must start with "
                            "precondition assert(s).",
                            path_str,
                            node,
                        )
                    )
                asserts = [n for n in ast.walk(node) if isinstance(n, ast.Assert)]
                if len(asserts) < 2:
                    diags.append(
                        _diag(
                            "KA101",
                            f"@symbolic_verified '{node.name}' has fewer than 2 asserts.",
                            path_str,
                            node,
                        )
                    )
                for a in asserts:
                    if _is_trivial_expr(a.test):
                        diags.append(
                            _diag(
                                "KA101",
                                f"Trivial assert inside @symbolic_verified '{node.name}'.",
                                path_str,
                                a,
                            )
                        )

            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and _attr_chain(dec.func).rsplit(".", 1)[-1] == "settings"
                ):
                    for kw in dec.keywords:
                        if (
                            kw.arg == "max_examples"
                            and (val := _num_const(kw.value)) is not None
                            and val < 10
                        ):
                            diags.append(
                                _diag(
                                    "KA102",
                                    f"Hypothesis max_examples={int(val)} is too low (< 10).",
                                    path_str,
                                    kw,
                                )
                            )

        if isinstance(node, ast.Call):
            leaf = _attr_chain(node.func).rsplit(".", 1)[-1]
            if leaf == "allow_host_comm":
                r_kw = next((kw.value for kw in node.keywords if kw.arg == "reason"), None)
                r_val = (
                    r_kw.value.strip()
                    if isinstance(r_kw, ast.Constant) and isinstance(r_kw.value, str)
                    else ""
                )
                if len(r_val) < 8 or r_val.lower().strip(".! ") in _FILLER_REASONS:
                    diags.append(
                        _diag(
                            "KA201",
                            "allow_host_comm requires a literal concrete reason "
                            f"(>= 8 chars, non-filler), got {r_val!r}.",
                            path_str,
                            node,
                        )
                    )
            if leaf in _TOLERANCE_CALLEES:
                for kw in node.keywords:
                    if (
                        kw.arg in {"atol", "rtol"}
                        and (val := _num_const(kw.value)) is not None
                        and val > 0.1
                    ):
                        diags.append(
                            _diag(
                                "KA103",
                                f"Overly loose tolerance {kw.arg}={val} (> 0.1) in '{leaf}()'.",
                                path_str,
                                kw,
                            )
                        )

    filtered = [
        d
        for d in diags
        if not (d.code in _SUPPRESSIBLE_AUDIT_CODES and d.code in suppressions.get(d.line, set()))
    ]
    if run_ast_grep_check:
        filtered.extend(
            run_ast_grep_source(
                source,
                path=path_str,
                prefix="KA",
                suppressions=suppressions,
                suppressible_codes=_SUPPRESSIBLE_AUDIT_CODES,
            )
        )
    filtered.sort(key=lambda d: (d.line, d.col, d.code))
    return filtered


def audit_sealed_modules(
    paths: Sequence[str | Path],
    *,
    config: KCuteConfig | None = None,
    strict_ci: bool = False,
    base_dir: Path | None = None,
) -> list[Diagnostic]:
    """Enforce sealed kCuteDSL module boundaries and strict CI config whitelists (KA401-KA404)."""
    root = (base_dir or Path.cwd()).resolve()
    cfg = config if config is not None else KCuteConfig.load(root)
    diags: list[Diagnostic] = []
    enforced_roots = [
        (root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        for p in cfg.enforced_modules
    ]
    test_roots = [
        (root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        for p in cfg.test_paths
    ]
    framework_root = (root / "src" / "kCuteDSL").resolve()

    if strict_ci or cfg.strict_ci:
        pp = root / "pyproject.toml"
        p_str = str(pp)
        if pp.is_file():
            tool_tbl = tomllib.loads(pp.read_text(encoding="utf-8")).get("tool", {})
            for k, v in tool_tbl.get("kcutedsl", {}).items():
                if k not in _ALLOWED_KCUTEDSL_STRICT_KEYS and v:
                    diags.append(
                        _diag(
                            "KA404",
                            f"strict_ci forbids non-whitelisted [tool.kcutedsl].{k} = {v!r}.",
                            p_str,
                        )
                    )
            pyright = tool_tbl.get("pyright", {})
            if pyright.get("typeCheckingMode") != "strict":
                diags.append(
                    _diag(
                        "KA404",
                        f"strict_ci requires typeCheckingMode = 'strict' "
                        f"(got {pyright.get('typeCheckingMode')!r}).",
                        p_str,
                    )
                )
            for k, v in pyright.items():
                if k.startswith("report"):
                    if v not in {"error", True} and (k, v) not in _ALLOWED_PYRIGHT_NON_ERROR:
                        diags.append(
                            _diag(
                                "KA404",
                                f"strict_ci forbids [tool.pyright].{k} = {v!r} (whitelist-only).",
                                p_str,
                            )
                        )
                elif k not in _ALLOWED_PYRIGHT_KEYS:
                    diags.append(
                        _diag(
                            "KA404",
                            f"strict_ci forbids non-whitelisted [tool.pyright].{k} = {v!r}.",
                            p_str,
                        )
                    )
            for ex in pyright.get("exclude", ()):
                ex_p = (root / str(ex)).resolve()
                if any(
                    ex_p == er or ex_p in er.parents or er in ex_p.parents for er in enforced_roots
                ):
                    diags.append(
                        _diag(
                            "KA404",
                            f"strict_ci forbids [tool.pyright].exclude covering "
                            f"sealed module {ex!r}.",
                            p_str,
                        )
                    )
        else:
            for name, v in (
                ("ignore_rules", cfg.ignore_rules),
                ("baseline", cfg.baseline),
                ("exclude", cfg.exclude),
                ("per_path_select", cfg.per_path_select),
            ):
                if v:
                    diags.append(
                        _diag("KA404", f"strict_ci forbids [tool.kcutedsl].{name} ({v!r}).", p_str)
                    )
        if not cfg.enforced_modules:
            diags.append(
                _diag(
                    "KA404",
                    "strict_ci requires non-empty [tool.kcutedsl].enforced_modules.",
                    p_str,
                )
            )
        tach_path = root / "tach.toml"
        if tach_path.is_file():
            td = tomllib.loads(tach_path.read_text(encoding="utf-8"))
            for key in ("forbid_circular_dependencies", "exact"):
                if td.get(key) is not True:
                    diags.append(
                        _diag(
                            "KA404",
                            f"strict_ci requires {key} = true in tach.toml.",
                            str(tach_path),
                        )
                    )

    if not enforced_roots:
        return diags

    sealed_prefixes = {
        ".".join(er.relative_to(br).parts)
        for er in enforced_roots
        for br in (root, root / "src")
        if er == br or br in er.parents
    } - {""}

    def _allowed_import(mod: str) -> bool:
        return mod.split(".", 1)[0] in _ALLOWED_SEALED_IMPORT_ROOTS or any(
            mod == p or mod.startswith(f"{p}.") for p in sealed_prefixes
        )

    for fp in discover_python_files(paths):
        p_str = str(fp)
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=p_str)
        except SyntaxError:
            continue

        if _is_under_any(fp, enforced_roots):
            has_lw = any(
                isinstance(s, ast.ClassDef)
                and "lightweight_kernel" in _decorator_names(s.decorator_list)
                for s in tree.body
            )
            if fp.name not in _CANONICAL_SEALED_FILES and not has_lw:
                diags.append(
                    _diag("KA401", f"Non-canonical file '{fp.name}' inside sealed module.", p_str)
                )
            if fp.name != "__init__.py":
                for st in tree.body:
                    # General closed-world top-level statement whitelist
                    if not isinstance(st, _ALLOWED_SEALED_TOP_STMTS) or (
                        isinstance(st, ast.Expr)
                        and not (
                            isinstance(st.value, ast.Constant) and isinstance(st.value.value, str)
                        )
                    ):
                        diags.append(
                            _diag(
                                "KA402",
                                f"Non-whitelisted top-level statement '{type(st).__name__}' "
                                "in sealed module.",
                                p_str,
                                st,
                            )
                        )
                        continue
                    if isinstance(st, ast.ClassDef):
                        if not (_cls_base_names(st) & _CANONICAL_SEALED_BASES):
                            diags.append(
                                _diag(
                                    "KA401", f"Rogue class '{st.name}' in sealed module.", p_str, st
                                )
                            )
                        for member in st.body:
                            if isinstance(member, ast.FunctionDef):
                                for sub in ast.walk(member):
                                    if (
                                        sub is not member
                                        and isinstance(sub, ast.stmt)
                                        and not isinstance(sub, _ALLOWED_SEALED_BODY_STMTS)
                                    ):
                                        diags.append(
                                            _diag(
                                                "KA402",
                                                f"Non-whitelisted statement '{type(sub).__name__}' "
                                                f"in sealed method '{st.name}.{member.name}'.",
                                                p_str,
                                                sub,
                                            )
                                        )
                            elif not isinstance(member, _ALLOWED_SEALED_BODY_STMTS):
                                diags.append(
                                    _diag(
                                        "KA402",
                                        f"Non-whitelisted class body statement "
                                        f"'{type(member).__name__}' in sealed class '{st.name}'.",
                                        p_str,
                                        member,
                                    )
                                )
                    elif isinstance(st, ast.FunctionDef):
                        decs = _decorator_names(st.decorator_list)
                        allowed_fn = (
                            ("common_kernel" in decs and bool(decs & _CUTE_DECS))
                            or bool(decs & {"cute.extern", "cutlass.cute.extern"})
                            or (
                                fp.name == "model.py"
                                and bool(
                                    decs
                                    & {"symbolic_verified", "host_contract", "require", "ensure"}
                                )
                            )
                        )
                        if not allowed_fn:
                            diags.append(
                                _diag(
                                    "KA401",
                                    f"Free-standing function '{st.name}' in sealed module.",
                                    p_str,
                                    st,
                                )
                            )
                        for sub in ast.walk(st):
                            if (
                                sub is not st
                                and isinstance(sub, ast.stmt)
                                and not isinstance(sub, _ALLOWED_SEALED_BODY_STMTS)
                            ):
                                diags.append(
                                    _diag(
                                        "KA402",
                                        f"Non-whitelisted statement '{type(sub).__name__}' "
                                        f"in sealed function '{st.name}'.",
                                        p_str,
                                        sub,
                                    )
                                )
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if not _allowed_import(a.name):
                            diags.append(
                                _diag(
                                    "KA402",
                                    f"Non-whitelisted import '{a.name}' in sealed module.",
                                    p_str,
                                    node,
                                )
                            )
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and node.module
                    and not _allowed_import(node.module)
                ):
                    diags.append(
                        _diag(
                            "KA402",
                            f"Non-whitelisted import 'from {node.module}' in sealed module.",
                            p_str,
                            node,
                        )
                    )
                elif isinstance(node, ast.Call):
                    ch = _attr_chain(node.func)
                    if ch in _FORBIDDEN_BYPASS_CALLS or ch.startswith("torch.ops."):
                        diags.append(
                            _diag(
                                "KA402",
                                f"Direct bypass GPU call '{ch}(...)' in sealed module.",
                                p_str,
                                node,
                            )
                        )
        elif _is_under_any(fp, [root]) and not _is_under_any(fp, [framework_root, *test_roots]):
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and (_cls_base_names(node) & _GPU_OP_BASES):
                    diags.append(
                        _diag(
                            "KA403",
                            f"Escaped operator '{node.name}' outside enforced_modules.",
                            p_str,
                            node,
                        )
                    )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    _decorator_names(node.decorator_list) & _CUTE_DECS
                ):
                    diags.append(
                        _diag(
                            "KA403",
                            f"Escaped CuTe DSL function '{node.name}' outside enforced_modules.",
                            p_str,
                            node,
                        )
                    )

    return diags


def _check_operator_completeness(paths: Sequence[str | Path]) -> list[Diagnostic]:
    """Cross-file KA301/KA302 completeness and AOT-to-launch bijection check."""
    spec_names: set[str] = set()
    kernels: list[tuple[str, ast.ClassDef]] = []
    test_sources: list[str] = []
    for p in discover_python_files(paths):
        text = p.read_text(encoding="utf-8")
        if p.name.startswith("test_") or "tests" in p.parts:
            test_sources.append(text)
            continue
        try:
            tree = ast.parse(text, filename=str(p))
        except SyntaxError:
            continue
        for s in tree.body:
            if isinstance(s, ast.ClassDef):
                bset = _cls_base_names(s)
                if "KernelSpec" in bset:
                    spec_names.add(s.name)
                elif "CuteKernel" in bset:
                    kernels.append((str(p), s))

    has_tests_scope = bool(test_sources) or any(
        Path(p).name == "tests" or "tests" in Path(p).parts for p in paths
    )
    all_tests_text = "\n".join(test_sources)
    diags: list[Diagnostic] = []
    for p_str, cls in kernels:
        spec_name = next(
            (
                _base_type_name(b.slice)
                for b in cls.bases
                if isinstance(b, ast.Subscript) and _base_type_name(b) == "CuteKernel"
            ),
            None,
        )
        aot_fn = next(
            (m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "aot_signature"),
            None,
        )
        launch_fn = next(
            (m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "launch"), None
        )
        if not spec_name or spec_name not in spec_names:
            diags.append(
                _diag(
                    "KA301",
                    f"CuteKernel '{cls.name}' has no indexed KernelSpec ('{spec_name}').",
                    p_str,
                    cls,
                )
            )
        if aot_fn is None:
            diags.append(
                _diag("KA301", f"CuteKernel '{cls.name}' is missing aot_signature().", p_str, cls)
            )
        if has_tests_scope and cls.name not in all_tests_text:
            diags.append(
                _diag(
                    "KA301",
                    f"CuteKernel '{cls.name}' has no test coverage/reference in tests/.",
                    p_str,
                    cls,
                )
            )
        if aot_fn is None or launch_fn is None:
            continue

        aot_specs: list[tuple[str, str, bool]] = []
        for sub in ast.walk(aot_fn):
            if (
                isinstance(sub, ast.Call)
                and _attr_chain(sub.func).rsplit(".", 1)[-1] == "SymbolicTensorSpec"
            ):
                kw_map = {
                    kw.arg: kw.value.value
                    for kw in sub.keywords
                    if isinstance(kw.value, ast.Constant)
                }
                t_name = str(
                    kw_map.get(
                        "name",
                        sub.args[0].value
                        if sub.args and isinstance(sub.args[0], ast.Constant)
                        else "<unnamed>",
                    )
                )
                mode = str(
                    kw_map.get(
                        "access",
                        sub.args[4].value
                        if len(sub.args) >= 5 and isinstance(sub.args[4], ast.Constant)
                        else "read",
                    )
                )
                aot_specs.append((t_name, mode, bool(kw_map.get("optional", False))))

        params = [
            a.arg
            for a in launch_fn.args.posonlyargs + launch_fn.args.args + launch_fn.args.kwonlyargs
            if a.arg not in {"self", "stream"}
        ]
        order = {n: i for i, n in enumerate(params)}
        found = [
            (order.get(arg, 10_000 + idx), arg, _VIEW_TO_ACCESS[callee])
            for idx, sub in enumerate(ast.walk(launch_fn))
            if isinstance(sub, ast.Call)
            and (callee := _attr_chain(sub.func).rsplit(".", 1)[-1]) in _VIEW_TO_ACCESS
            for arg in (
                sub.args[0].id if sub.args and isinstance(sub.args[0], ast.Name) else "<expr>",
            )
        ]
        found.sort(key=lambda x: x[0])
        launch_entries = [(a, m) for _, a, m in found]
        seen: set[str] = set()
        if dups := [p for p, _ in launch_entries if p != "<expr>" and (p in seen or seen.add(p))]:
            diags.append(
                _diag(
                    "KA302",
                    f"CuteKernel '{cls.name}' wraps launch parameter(s) {dups} multiple times.",
                    p_str,
                    cls,
                )
            )
            continue

        n_s, n_v = len(aot_specs), len(launch_entries)
        dp = [[False] * (n_v + 1) for _ in range(n_s + 1)]
        dp[0][0] = True
        for i in range(1, n_s + 1):
            _, s_mode, is_opt = aot_specs[i - 1]
            for j in range(n_v + 1):
                if (is_opt and dp[i - 1][j]) or (
                    j > 0 and dp[i - 1][j - 1] and s_mode == launch_entries[j - 1][1]
                ):
                    dp[i][j] = True
        if not dp[n_s][n_v]:
            diags.append(
                _diag(
                    "KA302",
                    f"CuteKernel '{cls.name}' positional AOT/view mismatch: "
                    f"{[(n, m) for n, m, _ in aot_specs]} vs {launch_entries}.",
                    p_str,
                    cls,
                )
            )
    return diags


def audit_paths(
    paths: Sequence[str | Path],
    *,
    check_completeness: bool = True,
    strict_ci: bool = False,
    base_dir: Path | None = None,
) -> list[Diagnostic]:
    """Run single-file anti-cheating checks, completeness audit, and sealed-module CI checks."""
    results = [
        d
        for fp in discover_python_files(paths)
        for d in audit_source(fp.read_text(encoding="utf-8"), fp, run_ast_grep_check=False)
    ]
    results.extend(run_ast_grep(paths, prefix="KA", suppressible_codes=_SUPPRESSIBLE_AUDIT_CODES))
    results.extend(audit_sealed_modules(paths, strict_ci=strict_ci, base_dir=base_dir))
    if check_completeness:
        results.extend(_check_operator_completeness(paths))
    results.sort(key=lambda d: (d.path, d.line, d.col, d.code))
    return results
