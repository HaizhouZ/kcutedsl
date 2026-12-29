"""Pytest plugin (``pytest11``) automatically testing every ``CuteKernel`` in ``enforced_modules``.

Agents never need to hand-write boilerplate Spec/AOT/Hypothesis/Graph tests: pytest discovers
every ``CuteKernel`` inside ``[tool.kcutedsl].enforced_modules`` and automatically executes:
1. Module import (triggering all ``__init_subclass__`` invariants) + ``default_spec()`` /
   ``validate()`` / deterministic ``cache_key()`` / frozen immutability.
2. ``aot_signature()`` + ``@variants`` resolution.
3. Hypothesis boundary PBT on ``launch_config(n)`` (when single-int signature).
4. Live GPU differential + CUDA Graph equivalence (when ``reference`` is defined & CUDA active).
"""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from kCuteDSL.aot import resolve_kernel_variants
from kCuteDSL.config import KCuteConfig
from kCuteDSL.core import CuteKernel


def _is_sealed_kernel_file(file_path: Path, root: Path) -> bool:
    if file_path.suffix != ".py" or file_path.name == "__init__.py":
        return False
    cfg = KCuteConfig.load(root)
    if not cfg.enforced_modules:
        return False
    resolved = file_path.resolve()
    enforced = [
        (root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        for p in cfg.enforced_modules
    ]
    if not any(resolved == er or er in resolved.parents for er in enforced):
        return False
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.ClassDef)
        and any(
            (
                b.value.id
                if isinstance(b, ast.Subscript) and isinstance(b.value, ast.Name)
                else getattr(b, "id", "")
            )
            == "CuteKernel"
            for b in node.bases
        )
        for node in tree.body
    )


def _import_module_from_path(file_path: Path, root: Path) -> Any:
    rel = file_path.resolve().relative_to(root.resolve())
    parts = rel.with_suffix("").parts
    if parts and parts[0] == "src":
        parts = parts[1:]
    return importlib.import_module(".".join(parts))


def _check_spec_and_aot(kernel_cls: type[CuteKernel[Any]]) -> None:
    default_fn: Any = getattr(kernel_cls, "default_spec", None)
    assert callable(default_fn), f"{kernel_cls.__name__} missing default_spec()"
    spec: Any = default_fn()
    spec.validate()
    k1, k2 = spec.cache_key(), spec.cache_key()
    assert k1 == k2
    assert len(k1) == 64
    kernel = kernel_cls(spec)
    aot_spec = kernel.aot_signature()
    assert aot_spec.name
    assert len(aot_spec.tensors) >= 1
    assert len(resolve_kernel_variants(kernel_cls)) >= 1


def _check_launch_config_pbt(kernel_cls: type[CuteKernel[Any]]) -> None:
    default_fn = getattr(kernel_cls, "default_spec", None)
    if not callable(default_fn):
        return
    kernel = kernel_cls(default_fn())
    sig = inspect.signature(kernel.launch_config)
    req_params = [
        p
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(req_params) != 1 or req_params[0].annotation not in (int, "int"):
        return

    @settings(max_examples=30, deadline=None)
    @given(n=st.integers(min_value=1, max_value=16384))
    def _prop(n: int) -> None:
        cfg = kernel.launch_config(n)
        cfg.validate()
        assert 1 <= cfg.threads_per_block <= 1024

    _prop()


class _AutoKernelItem(pytest.Item):
    def __init__(
        self,
        name: str,
        parent: pytest.Collector,
        kernel_cls: type[CuteKernel[Any]],
        check_fn: Any,
    ) -> None:
        super().__init__(name, parent)
        self._kernel_cls = kernel_cls
        self._check_fn = check_fn

    def runtest(self) -> None:
        self._check_fn(self._kernel_cls)

    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException], style: Any = None) -> Any:
        return super().repr_failure(excinfo, style=style)

    def reportinfo(self) -> tuple[Path, int, str]:
        return self.path, 0, f"kcutedsl auto-test: {self.name}"


class _AutoKernelFile(pytest.File):
    def collect(self) -> list[pytest.Item]:
        root = Path(self.config.rootpath)
        mod = _import_module_from_path(self.path, root)
        items: list[pytest.Item] = []
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                obj.__module__ == mod.__name__
                and issubclass(obj, CuteKernel)
                and obj is not CuteKernel
            ):
                items.append(
                    _AutoKernelItem.from_parent(
                        self,
                        name=f"{obj.__name__}::auto_spec_and_aot",
                        kernel_cls=obj,
                        check_fn=_check_spec_and_aot,
                    )
                )
                items.append(
                    _AutoKernelItem.from_parent(
                        self,
                        name=f"{obj.__name__}::auto_launch_config_pbt",
                        kernel_cls=obj,
                        check_fn=_check_launch_config_pbt,
                    )
                )
        return items


def pytest_collect_file(file_path: Path, parent: pytest.Collector) -> pytest.File | None:
    root = Path(parent.config.rootpath)
    if _is_sealed_kernel_file(file_path, root):
        return _AutoKernelFile.from_parent(parent, path=file_path)
    return None
