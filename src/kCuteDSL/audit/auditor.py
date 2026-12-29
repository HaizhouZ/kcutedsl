"""Independent anti-cheating auditor (KVerus Audit equivalent for kCuteDSL).

Detects verification shortcuts and gaming behaviors that can slip past basic
linting: weak CrossHair contracts, low-rigor Hypothesis settings, loose
numerical tolerances, skipped tests, filler ignore reasons, bare noqa/type:ignore,
and incomplete 4-layer operator decomposition across files.
"""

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
    {"ok", "todo", "fixme", "temp", "tmp", "hack", "bypass", "ignore", "later", "wip", "test"}
)
_IGNORE_REASON_RE = re.compile(
    r"#\s*kcutedsl\s*:\s*ignore\s*=\s*[A-Za-z0-9_,\s-]+?\s+reason\s*=\s*"
    r"(?:\"([^\"]*)\"|'([^']*)'|(\S+))\s*$"
)
_BARE_NOQA_RE = re.compile(r"#\s*noqa\b(?!\s*:\s*[A-Za-z0-9_,\s-]+)")
_BARE_TYPE_IGNORE_RE = re.compile(r"#\s*type\s*:\s*ignore\b(?!\s*\[[^\]]+\])")
_BARE_PYRIGHT_IGNORE_RE = re.compile(r"#\s*pyright\s*:\s*ignore\b(?!\s*\[[^\]]+\])")
_OOP_LOCKED_BASES = frozenset(
    {"CuteKernel", "KernelWorkspace", "SmemWorkspace", "KernelComponent", "KernelSpec"}
)
_TOLERANCE_CALLEES = frozenset(
    {
        "assert_kernel_matches_ref",
        "assert_graph_capture_matches_eager",
        "assert_close",
        "allclose",
    }
)


def _first_code_stmt(body: list[ast.stmt]) -> ast.stmt | None:
    for stmt in body:
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        return stmt
    return None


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


def _is_trivial_assert(node: ast.Assert) -> bool:
    return _is_trivial_expr(node.test)


def _numeric_constant(node: ast.expr) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    return None


_SUPPRESSIBLE_AUDIT_CODES = frozenset({"KA103", "KA104"})


def audit_source(
    source: str, path: str | Path = "<memory>", *, run_ast_grep_check: bool = True
) -> list[Diagnostic]:
    """Run all single-file anti-cheating audit checks (KA101-KA202)."""
    path_str = str(path)
    suppressions, ignore_diags = parse_inline_ignores(source, path_str)
    diagnostics: list[Diagnostic] = list(ignore_diags)

    # Comment-level audits (KA201, KA202) using tokenizer so strings/docstrings are ignored.
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError:
        tokens = []

    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        comment = tok.string
        lineno, col = tok.start

        m_reason = _IGNORE_REASON_RE.search(comment)
        if m_reason:
            reason = (m_reason.group(1) or m_reason.group(2) or m_reason.group(3) or "").strip()
            normalized = reason.lower().strip(".! ")
            if len(reason) < 8 or normalized in _FILLER_REASONS:
                diagnostics.append(
                    Diagnostic(
                        code="KA201",
                        message=f"Trivial suppression reason {reason!r} is rejected by audit.",
                        path=path_str,
                        line=lineno,
                        col=col + 1,
                        hint="Provide a concrete technical justification (>= 8 chars, non-filler).",
                    )
                )

        if _BARE_NOQA_RE.search(comment):
            diagnostics.append(
                Diagnostic(
                    code="KA202",
                    message="Bare '# noqa' without specific rule code(s) is forbidden.",
                    path=path_str,
                    line=lineno,
                    col=col + 1,
                    hint="Specify exact ruff codes (e.g. '# noqa: E501') or fix the root issue.",
                )
            )
        if _BARE_TYPE_IGNORE_RE.search(comment):
            diagnostics.append(
                Diagnostic(
                    code="KA202",
                    message="Bare '# type: ignore' without specific [error-code] is forbidden.",
                    path=path_str,
                    line=lineno,
                    col=col + 1,
                    hint="Use scoped '# type: ignore[code]' or fix the type annotation.",
                )
            )
        if _BARE_PYRIGHT_IGNORE_RE.search(comment):
            diagnostics.append(
                Diagnostic(
                    code="KA202",
                    message="Bare '# pyright: ignore' without specific [rule-code] is forbidden.",
                    path=path_str,
                    line=lineno,
                    col=col + 1,
                    hint="Use scoped '# pyright: ignore[rule]' or fix the type annotation.",
                )
            )

    try:
        tree = ast.parse(source, filename=path_str)
    except SyntaxError:
        return diagnostics

    def emit(code: str, node: ast.AST, message: str, hint: str = "") -> None:
        diagnostics.append(
            Diagnostic(
                code=code,
                message=message,
                path=path_str,
                line=getattr(node, "lineno", 1),
                col=getattr(node, "col_offset", 0) + 1,
                severity=Severity.ERROR,
                hint=hint,
            )
        )

    for node in ast.walk(tree):
        # KA202: Forbid reflection-based immutability bypasses (typing.cast handled by ast-grep)
        if isinstance(node, ast.ClassDef):
            base_names = {
                _attr_chain(b.value if isinstance(b, ast.Subscript) else b).rsplit(".", 1)[-1]
                for b in node.bases
            }
            if base_names & _OOP_LOCKED_BASES:
                for stmt in node.body:
                    if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if stmt.name == "__setattr__":
                        continue
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Call):
                            c = _attr_chain(sub.func)
                            if c in {"object.__setattr__", "setattr", "delattr"}:
                                emit(
                                    "KA202",
                                    sub,
                                    f"Reflection mutation hack '{c}(...)' inside "
                                    f"'{node.name}.{stmt.name}' is forbidden.",
                                )
                        elif isinstance(sub, ast.Assign):
                            for tgt in sub.targets:
                                if (
                                    isinstance(tgt, ast.Subscript)
                                    and isinstance(tgt.value, ast.Attribute)
                                    and tgt.value.attr == "__dict__"
                                ):
                                    emit(
                                        "KA202",
                                        sub,
                                        f"Direct '__dict__' mutation inside "
                                        f"'{node.name}.{stmt.name}' is forbidden.",
                                    )

        # KA101: Weak or trivially-true @icontract (@require/@ensure/@invariant) on classes & funcs
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    dname = _attr_chain(dec.func).rsplit(".", 1)[-1]
                    if dname in {"require", "ensure", "invariant"} and dec.args:
                        pred = dec.args[0]
                        if isinstance(pred, ast.Lambda) and _is_trivial_expr(pred.body):
                            emit(
                                "KA101",
                                dec,
                                f"Trivial '@{dname}' contract on '{node.name}' is forbidden.",
                            )

        # KA101: Trivial asserts inside KernelSpec.validate()
        if isinstance(node, ast.FunctionDef) and node.name == "validate":
            for a in (n for n in ast.walk(node) if isinstance(n, ast.Assert)):
                if _is_trivial_assert(a):
                    emit(
                        "KA101",
                        a,
                        "Trivial/tautological assert inside validate() is forbidden.",
                    )

        # KA101: Weak or trivially-true @symbolic_verified contracts
        if isinstance(node, ast.FunctionDef):
            decs = _decorator_names(node.decorator_list)
            if "symbolic_verified" in decs or "kCuteDSL.testing.symbolic_verified" in decs:
                first_stmt = _first_code_stmt(node.body)
                if not isinstance(first_stmt, ast.Assert):
                    emit(
                        "KA101",
                        node,
                        f"@symbolic_verified function '{node.name}' must start with leading "
                        "precondition assert(s) for CrossHair.",
                    )
                asserts = [n for n in ast.walk(node) if isinstance(n, ast.Assert)]
                if len(asserts) < 2:
                    emit(
                        "KA101",
                        node,
                        f"@symbolic_verified function '{node.name}' has fewer than 2 asserts "
                        "(missing precondition or postcondition).",
                    )
                for a in asserts:
                    if _is_trivial_assert(a):
                        emit(
                            "KA101",
                            a,
                            f"Trivial/tautological assert inside @symbolic_verified '{node.name}'.",
                        )

            # KA104: Skipped or xfailed tests
            for dec in node.decorator_list:
                chain = _attr_chain(dec)
                if chain in {"pytest.mark.skip", "pytest.mark.xfail"}:
                    emit(
                        "KA104",
                        dec,
                        f"Test '{node.name}' uses '@{chain}', which bypasses verification.",
                    )

            # KA102: Low-rigor Hypothesis @settings(...)
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and _attr_chain(dec.func).rsplit(".", 1)[-1] == "settings"
                ):
                    for kw in dec.keywords:
                        if kw.arg == "max_examples":
                            val = _numeric_constant(kw.value)
                            if val is not None and val < 10:
                                emit(
                                    "KA102",
                                    kw,
                                    f"Hypothesis max_examples={int(val)} is too low (< 10).",
                                )
                        if kw.arg == "suppress_health_check":
                            emit(
                                "KA102",
                                kw,
                                "Hypothesis suppress_health_check hides generator issues.",
                            )

        # KA103 call-site tolerance checks (KA104 pytest.skip handled by Rust ast-grep)
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            leaf = chain.rsplit(".", 1)[-1] if chain else ""
            if leaf in _TOLERANCE_CALLEES:
                for kw in node.keywords:
                    if kw.arg in {"atol", "rtol"}:
                        val = _numeric_constant(kw.value)
                        if val is not None and val > 0.1:
                            emit(
                                "KA103",
                                kw,
                                f"Overly loose numerical tolerance {kw.arg}={val} (> 0.1) "
                                f"in '{leaf}()'.",
                            )

    # Whitelist-only inline suppression for audit rules: ONLY KA103/KA104 may ever be
    # suppressed with an audited reason. Every other audit rule (including KA101, KA102,
    # KA201, KA202, KA301-KA404, and any future rule) is unsuppressable by default.
    filtered: list[Diagnostic] = []
    for diag in diagnostics:
        if diag.code in _SUPPRESSIBLE_AUDIT_CODES and diag.code in suppressions.get(
            diag.line, set()
        ):
            continue
        filtered.append(diag)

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


_CANONICAL_SEALED_FILES = frozenset(
    {
        "__init__.py",
        "common.py",
        "spec.py",
        "workspace.py",
        "components.py",
        "kernel.py",
        "model.py",
    }
)
_CANONICAL_SEALED_BASES = frozenset(
    {
        "KernelSpec",
        "KernelWorkspace",
        "SmemWorkspace",
        "KernelComponent",
        "CuteKernel",
        "IndexModel",
        "ContractBase",
        "Protocol",
    }
)
_ALLOWED_SEALED_IMPORT_ROOTS = frozenset(
    {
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
    }
)
_FORBIDDEN_BYPASS_CALLS = frozenset(
    {
        "cute.compile",
        "cutlass.cute.compile",
        "torch.cuda.CUDAGraph",
        "torch.cuda.synchronize",
    }
)
_GPU_OP_BASES = frozenset({"CuteKernel", "KernelWorkspace", "SmemWorkspace", "KernelComponent"})


def _is_under_any(file_path: Path, roots: Sequence[Path]) -> bool:
    resolved = file_path.resolve()
    for root in roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


_ALLOWED_PYRIGHT_KEYS = frozenset(
    {
        "pythonVersion",
        "include",
        "exclude",
        "typeCheckingMode",
        "venvPath",
        "venv",
        "extraPaths",
        "executionEnvironments",
    }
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
    {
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
    }
)


def _cls_base_names(cls: ast.ClassDef) -> set[str]:
    return {
        _attr_chain(b.value if isinstance(b, ast.Subscript) else b).rsplit(".", 1)[-1]
        for b in cls.bases
    }


def audit_sealed_modules(
    paths: Sequence[str | Path],
    *,
    config: KCuteConfig | None = None,
    strict_ci: bool = False,
    base_dir: Path | None = None,
) -> list[Diagnostic]:
    """Enforce sealed kCuteDSL module boundaries and strict CI config integrity (KA401-KA404)."""
    root = (base_dir or Path.cwd()).resolve()
    cfg = config if config is not None else KCuteConfig.load(root)
    diagnostics: list[Diagnostic] = []

    def add(code: str, msg: str, path: str, node: ast.AST | None = None) -> None:
        diagnostics.append(
            Diagnostic(
                code=code,
                message=msg,
                path=path,
                line=getattr(node, "lineno", 1) if node else 1,
                col=(getattr(node, "col_offset", 0) + 1) if node else 1,
            )
        )

    enforced_roots = [
        (root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        for p in cfg.enforced_modules
    ]
    test_roots = [
        (root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        for p in cfg.test_paths
    ]
    framework_root = (root / "src" / "kCuteDSL").resolve()

    # KA404: Strict CI configuration anti-tamper checks (closed-world whitelist)
    if strict_ci or cfg.strict_ci:
        pyproject_path = root / "pyproject.toml"
        p_str = str(pyproject_path)
        if pyproject_path.is_file():
            tool_tbl = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("tool", {})
            kcutedsl_tbl = tool_tbl.get("kcutedsl", {})
            for key, val in kcutedsl_tbl.items():
                if key not in _ALLOWED_KCUTEDSL_STRICT_KEYS and val:
                    add(
                        "KA404",
                        f"strict_ci forbids non-whitelisted [tool.kcutedsl].{key} = {val!r}.",
                        p_str,
                    )
            pyright_cfg = tool_tbl.get("pyright", {})
            mode = pyright_cfg.get("typeCheckingMode")
            if mode != "strict":
                add(
                    "KA404",
                    f"strict_ci requires typeCheckingMode = 'strict' (got {mode!r}).",
                    p_str,
                )
            for key, val in pyright_cfg.items():
                if key.startswith("report"):
                    if val not in {"error", True} and (key, val) not in _ALLOWED_PYRIGHT_NON_ERROR:
                        add(
                            "KA404",
                            f"strict_ci forbids [tool.pyright].{key} = {val!r} (whitelist-only).",
                            p_str,
                        )
                elif key not in _ALLOWED_PYRIGHT_KEYS:
                    add(
                        "KA404",
                        f"strict_ci forbids non-whitelisted [tool.pyright].{key} = {val!r}.",
                        p_str,
                    )
            for ex in pyright_cfg.get("exclude", ()):
                ex_path = (root / str(ex)).resolve()
                if any(
                    ex_path == er or ex_path in er.parents or er in ex_path.parents
                    for er in enforced_roots
                ):
                    add(
                        "KA404",
                        f"strict_ci forbids [tool.pyright].exclude covering sealed module {ex!r}.",
                        p_str,
                    )
        else:
            for field_name, val in (
                ("ignore_rules", cfg.ignore_rules),
                ("baseline", cfg.baseline),
                ("exclude", cfg.exclude),
                ("per_path_select", cfg.per_path_select),
            ):
                if val:
                    add(
                        "KA404", f"strict_ci forbids [tool.kcutedsl].{field_name} ({val!r}).", p_str
                    )
        tach_path = root / "tach.toml"
        if tach_path.is_file():
            tach_data = tomllib.loads(tach_path.read_text(encoding="utf-8"))
            if tach_data.get("forbid_circular_dependencies") is not True:
                add(
                    "KA404",
                    "strict_ci requires forbid_circular_dependencies = true in tach.toml.",
                    str(tach_path),
                )
            if tach_data.get("exact") is not True:
                add(
                    "KA404",
                    "strict_ci requires exact = true in tach.toml.",
                    str(tach_path),
                )

    if not enforced_roots:
        return diagnostics

    sealed_prefixes: set[str] = set()
    for er in enforced_roots:
        for base_root in (root, root / "src"):
            try:
                rel_mod = ".".join(er.relative_to(base_root).parts)
                if rel_mod:
                    sealed_prefixes.add(rel_mod)
            except ValueError:
                continue

    def _is_allowed_sealed_import(mod: str) -> bool:
        top = mod.split(".", 1)[0]
        if top in _ALLOWED_SEALED_IMPORT_ROOTS:
            return True
        return any(mod == p or mod.startswith(f"{p}.") for p in sealed_prefixes)

    for file_path in discover_python_files(paths):
        path_str = str(file_path)
        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=path_str)
        except SyntaxError:
            continue

        if _is_under_any(file_path, enforced_roots):
            has_lightweight = any(
                isinstance(s, ast.ClassDef)
                and "lightweight_kernel" in _decorator_names(s.decorator_list)
                for s in tree.body
            )
            if file_path.name not in _CANONICAL_SEALED_FILES and not has_lightweight:
                add(
                    "KA401",
                    f"Non-canonical file '{file_path.name}' inside sealed module.",
                    path_str,
                )

            if file_path.name != "__init__.py":
                for stmt in tree.body:
                    if isinstance(stmt, ast.ClassDef):
                        if not (_cls_base_names(stmt) & _CANONICAL_SEALED_BASES):
                            add(
                                "KA401",
                                f"Rogue class '{stmt.name}' in sealed module.",
                                path_str,
                                stmt,
                            )
                    elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        decs = _decorator_names(stmt.decorator_list)
                        is_common_k = "common_kernel" in decs and bool(
                            decs
                            & {"cute.kernel", "cutlass.cute.kernel", "cute.jit", "cutlass.cute.jit"}
                        )
                        is_extern = bool(decs & {"cute.extern", "cutlass.cute.extern"})
                        is_model_contract = file_path.name == "model.py" and bool(
                            decs & {"symbolic_verified", "host_contract", "require", "ensure"}
                        )
                        if not (is_common_k or is_extern or is_model_contract):
                            add(
                                "KA401",
                                f"Free-standing function '{stmt.name}' in sealed module.",
                                path_str,
                                stmt,
                            )

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if not _is_allowed_sealed_import(alias.name):
                            add(
                                "KA402",
                                f"Non-whitelisted import '{alias.name}' in sealed module.",
                                path_str,
                                node,
                            )
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    if not _is_allowed_sealed_import(node.module):
                        add(
                            "KA402",
                            f"Non-whitelisted import 'from {node.module}' in sealed module.",
                            path_str,
                            node,
                        )
                elif isinstance(node, ast.Call):
                    chain = _attr_chain(node.func)
                    if chain in _FORBIDDEN_BYPASS_CALLS or chain.startswith("torch.ops."):
                        add(
                            "KA402",
                            f"Direct bypass GPU call '{chain}(...)' in sealed module.",
                            path_str,
                            node,
                        )
        else:
            if not _is_under_any(file_path, [root]) or _is_under_any(
                file_path, [framework_root, *test_roots]
            ):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and (_cls_base_names(node) & _GPU_OP_BASES):
                    add(
                        "KA403",
                        f"Escaped operator '{node.name}' outside enforced_modules.",
                        path_str,
                        node,
                    )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    _decorator_names(node.decorator_list)
                    & {"cute.kernel", "cutlass.cute.kernel", "cute.jit", "cutlass.cute.jit"}
                ):
                    add(
                        "KA403",
                        f"Escaped CuTe DSL function '{node.name}' outside enforced_modules.",
                        path_str,
                        node,
                    )

    return diagnostics


_VIEW_TO_ACCESS = {
    "GMemRead": "read",
    "GMemWrite": "write",
    "GMemAtomicWrite": "write",
    "GMemReadWrite": "readwrite",
}


def _check_operator_completeness(paths: Sequence[str | Path]) -> list[Diagnostic]:
    """Cross-file KA301/KA302 completeness check without a separate graph module."""
    spec_names: set[str] = set()
    kernels: list[tuple[str, ast.ClassDef]] = []
    for p in discover_python_files(paths):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError:
            continue
        for s in tree.body:
            if isinstance(s, ast.ClassDef):
                bset = _cls_base_names(s)
                if "KernelSpec" in bset:
                    spec_names.add(s.name)
                elif "CuteKernel" in bset:
                    kernels.append((str(p), s))

    diags: list[Diagnostic] = []
    for path_str, cls in kernels:
        spec_name: str | None = None
        for b in cls.bases:
            if isinstance(b, ast.Subscript) and _base_type_name(b) == "CuteKernel":
                spec_name = _base_type_name(b.slice)
        aot_fn = next(
            (m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "aot_signature"),
            None,
        )
        launch_fn = next(
            (m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "launch"),
            None,
        )
        if not spec_name or spec_name not in spec_names:
            diags.append(
                Diagnostic(
                    "KA301",
                    f"CuteKernel '{cls.name}' has no indexed KernelSpec ('{spec_name}').",
                    path_str,
                    cls.lineno,
                    1,
                )
            )
        if aot_fn is None:
            diags.append(
                Diagnostic(
                    "KA301",
                    f"CuteKernel '{cls.name}' is missing aot_signature().",
                    path_str,
                    cls.lineno,
                    1,
                )
            )
        if aot_fn is not None and launch_fn is not None:
            aot_specs: list[tuple[str, str, bool]] = []
            for sub in ast.walk(aot_fn):
                if (
                    isinstance(sub, ast.Call)
                    and _attr_chain(sub.func).rsplit(".", 1)[-1] == "SymbolicTensorSpec"
                ):
                    t_name = (
                        sub.args[0].value
                        if sub.args
                        and isinstance(sub.args[0], ast.Constant)
                        and isinstance(sub.args[0].value, str)
                        else "<unnamed>"
                    )
                    mode = (
                        sub.args[4].value
                        if len(sub.args) >= 5
                        and isinstance(sub.args[4], ast.Constant)
                        and isinstance(sub.args[4].value, str)
                        else "read"
                    )
                    opt = False
                    for kw in sub.keywords:
                        if isinstance(kw.value, ast.Constant):
                            if kw.arg == "name" and isinstance(kw.value.value, str):
                                t_name = kw.value.value
                            elif kw.arg == "access" and isinstance(kw.value.value, str):
                                mode = kw.value.value
                            elif kw.arg == "optional" and isinstance(kw.value.value, bool):
                                opt = kw.value.value
                    aot_specs.append((t_name, mode, opt))

            params = [
                a.arg
                for a in (
                    launch_fn.args.posonlyargs + launch_fn.args.args + launch_fn.args.kwonlyargs
                )
                if a.arg not in {"self", "stream"}
            ]
            order = {n: i for i, n in enumerate(params)}
            found: list[tuple[int, str, str]] = []
            for sub in ast.walk(launch_fn):
                if isinstance(sub, ast.Call):
                    callee = _attr_chain(sub.func).rsplit(".", 1)[-1]
                    if callee in _VIEW_TO_ACCESS:
                        arg = (
                            sub.args[0].id
                            if sub.args and isinstance(sub.args[0], ast.Name)
                            else "<expr>"
                        )
                        found.append(
                            (order.get(arg, 10_000 + len(found)), arg, _VIEW_TO_ACCESS[callee])
                        )
            found.sort(key=lambda x: x[0])
            launch_entries = [(a, m) for _, a, m in found]

            seen: set[str] = set()
            dups = [p for p, _ in launch_entries if p != "<expr>" and (p in seen or seen.add(p))]
            if dups:
                diags.append(
                    Diagnostic(
                        "KA302",
                        f"CuteKernel '{cls.name}' wraps launch parameter(s) {dups} multiple times.",
                        path_str,
                        cls.lineno,
                        1,
                    )
                )
            else:
                n_s, n_v = len(aot_specs), len(launch_entries)
                dp = [[False] * (n_v + 1) for _ in range(n_s + 1)]
                dp[0][0] = True
                for i in range(1, n_s + 1):
                    _, s_mode, is_opt = aot_specs[i - 1]
                    if is_opt:
                        for j in range(n_v + 1):
                            if dp[i - 1][j]:
                                dp[i][j] = True
                    for j in range(1, n_v + 1):
                        if dp[i - 1][j - 1] and s_mode == launch_entries[j - 1][1]:
                            dp[i][j] = True
                if not dp[n_s][n_v]:
                    diags.append(
                        Diagnostic(
                            "KA302",
                            f"CuteKernel '{cls.name}' positional AOT/view mismatch: "
                            f"{[(n, m) for n, m, _ in aot_specs]} vs {launch_entries}.",
                            path_str,
                            cls.lineno,
                            1,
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
    results: list[Diagnostic] = []
    for file_path in discover_python_files(paths):
        results.extend(
            audit_source(file_path.read_text(encoding="utf-8"), file_path, run_ast_grep_check=False)
        )
    results.extend(run_ast_grep(paths, prefix="KA", suppressible_codes=_SUPPRESSIBLE_AUDIT_CODES))

    results.extend(audit_sealed_modules(paths, strict_ci=strict_ci, base_dir=base_dir))
    if check_completeness:
        results.extend(_check_operator_completeness(paths))

    results.sort(key=lambda d: (d.path, d.line, d.col, d.code))
    return results
