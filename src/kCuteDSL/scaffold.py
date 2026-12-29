"""Canonical OOP operator scaffolder CLI (``kcutedsl new-op``)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _to_pascal(snake: str) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", snake) if p]
    if not parts:
        raise ValueError(f"Invalid operator name: {snake!r}")
    return "".join(p[0].upper() + p[1:] for p in parts)


def _render_spec(pascal: str) -> str:
    return f"""@invariant(
    lambda self: 0 < self.threads_per_block <= 1024 and self.threads_per_block % 32 == 0,
    "threads_per_block must be warp-aligned in (0, 1024]",
)
@dataclass(frozen=True)
class {pascal}Spec(KernelSpec):
    \"\"\"Immutable compile-time specification.\"\"\"

    dtype: str = "float32"
    threads_per_block: int = 128
    align_bytes: int = 16

    def validate(self) -> None:
        assert 0 < self.threads_per_block <= 1024
        assert self.threads_per_block % 32 == 0
        assert self.align_bytes in (4, 8, 16, 32, 64, 128)
"""


def _render_kernel(op_name: str, pascal: str, *, lightweight: bool) -> str:
    prefix = "@lightweight_kernel\n" if lightweight else ""
    body = (
        "        if idx < n_elems:\n            dst.store(src.load(idx), idx)"
        if lightweight
        else (
            f"        ws = {pascal}Workspace(self.spec, src, dst)\n"
            f"        op = {pascal}Operator(self.spec, ws.src_read(), ws.dst_write())\n"
            "        if idx < n_elems:\n            op.apply_element(idx)"
        )
    )
    return f"""{prefix}@aot_kernel("{op_name}")
class {pascal}Kernel(CuteKernel[{pascal}Spec]):
    \"\"\"OOP CuteKernel for {op_name}.\"\"\"

    @classmethod
    def default_spec(cls) -> {pascal}Spec:
        return {pascal}Spec()

    def aot_signature(self) -> AotSpec:
        n_dim = SymDim("N", divisibility=4)
        s = self.spec
        return AotSpec(
            name="{op_name}",
            tensors=(
                SymbolicTensorSpec("src", s.dtype, (n_dim,), s.align_bytes, "read"),
                SymbolicTensorSpec("dst", s.dtype, (n_dim,), s.align_bytes, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        tpb = self.spec.threads_per_block
        return LaunchConfig(grid=((n + tpb - 1) // tpb, 1, 1), block=(tpb, 1, 1))

    @cute.jit
    def launch(
        self, mSrc: CuteTensorLike, mDst: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        g_src: GMemRead[F32] = GMemRead(mSrc, alignment_bytes=self.spec.align_bytes)
        g_dst: GMemWrite[F32] = GMemWrite(mDst, alignment_bytes=self.spec.align_bytes)
        n_elems, tpb = mSrc.shape[0], self.spec.threads_per_block
        self.kernel(g_src, g_dst, n_elems).launch(
            grid=((n_elems + tpb - 1) // tpb, 1, 1), block=(tpb, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, src: GMemRead[F32], dst: GMemWrite[F32], n_elems: IndexLike
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = bidx * self.spec.threads_per_block + tidx
{body}
"""


def scaffold_operator(
    op_name: str,
    *,
    dest_dir: str | Path,
    tests_dir: str | Path | None = None,
    package_prefix: str | None = None,
    lightweight: bool = False,
    with_model: bool = False,
) -> list[Path]:
    """Generate a canonical kCuteDSL operator skeleton that passes lint & audit out of the box."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", op_name):
        raise ValueError(f"op_name must be snake_case identifier, got {op_name!r}")
    pascal, root, created = _to_pascal(op_name), Path(dest_dir), []
    mod = f"{package_prefix}.{op_name}" if package_prefix else op_name

    if lightweight:
        root.mkdir(parents=True, exist_ok=True)
        op_file = root / f"{op_name}.py"
        op_file.write_text(
            f'"""Lightweight kCuteDSL operator: {pascal}."""\n\n'
            "from __future__ import annotations\n\n"
            "from dataclasses import dataclass\n\n"
            "from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel\n"
            "from kCuteDSL.contracts import invariant\n"
            "from kCuteDSL.core import (\n"
            "    CuteKernel, GMemRead, GMemWrite, KernelSpec, LaunchConfig, lightweight_kernel,\n"
            ")\n"
            "from kCuteDSL.dsl import cute\n"
            "from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike, IndexLike\n\n\n"
            f"{_render_spec(pascal)}\n\n{_render_kernel(op_name, pascal, lightweight=True)}",
            encoding="utf-8",
        )
        created.append(op_file)
    else:
        pkg = root / op_name
        pkg.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {
            "__init__.py": (
                f'"""Canonical kCuteDSL operator package: {op_name}."""\n\n'
                "from __future__ import annotations\n\n"
                f"from {mod}.components import {pascal}Operator\n"
                f"from {mod}.kernel import {pascal}Kernel\n"
                f"from {mod}.spec import {pascal}Spec\n"
                f"from {mod}.workspace import {pascal}Workspace\n\n"
                "__all__ = [\n"
                f'    "{pascal}Kernel", "{pascal}Operator", "{pascal}Spec", "{pascal}Workspace",\n'
                "]\n"
            ),
            "spec.py": (
                f'"""Spec for {pascal}Kernel."""\n\nfrom __future__ import annotations\n\n'
                "from dataclasses import dataclass\n\n"
                "from kCuteDSL.contracts import invariant\n"
                f"from kCuteDSL.core import KernelSpec\n\n\n{_render_spec(pascal)}"
            ),
            "workspace.py": f'''"""Workspace for {pascal}Kernel."""

from __future__ import annotations

from {mod}.spec import {pascal}Spec
from kCuteDSL.core import GMemRead, GMemWrite, KernelWorkspace, public_access
from kCuteDSL.types import F32


class {pascal}Workspace(KernelWorkspace[{pascal}Spec]):
    """Exclusive data owner for {op_name}."""

    def __init__(
        self, spec: {pascal}Spec, src: GMemRead[F32], dst: GMemWrite[F32]
    ) -> None:
        super().__init__(spec)
        self._src = src
        self._dst = dst

    @public_access
    def src_read(self) -> GMemRead[F32]:
        return self._src

    @public_access
    def dst_write(self) -> GMemWrite[F32]:
        return self._dst
''',
            "components.py": f'''"""Component for {pascal}Kernel."""

from __future__ import annotations

from {mod}.spec import {pascal}Spec
from kCuteDSL.core import GMemRead, GMemWrite, KernelComponent
from kCuteDSL.types import F32, IndexLike


class {pascal}Operator(KernelComponent[{pascal}Spec]):
    """Stateless method object for {op_name}."""

    _src: GMemRead[F32]
    _dst: GMemWrite[F32]

    def __init__(
        self, spec: {pascal}Spec, src: GMemRead[F32], dst: GMemWrite[F32]
    ) -> None:
        super().__init__(spec)
        self._src = src
        self._dst = dst

    def apply_element(self, idx: IndexLike) -> None:
        self._dst.store(self._src.load(idx), idx)
''',
            "kernel.py": (
                f'"""CuteKernel for {op_name}."""\n\nfrom __future__ import annotations\n\n'
                f"from {mod}.components import {pascal}Operator\n"
                f"from {mod}.spec import {pascal}Spec\n"
                f"from {mod}.workspace import {pascal}Workspace\n"
                "from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel\n"
                "from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig\n"
                "from kCuteDSL.dsl import cute\n"
                "from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike, IndexLike\n\n\n"
                f"{_render_kernel(op_name, pascal, lightweight=False)}"
            ),
        }
        if with_model:
            files["model.py"] = f'''"""IndexModel for {pascal}Kernel."""

from __future__ import annotations

from {mod}.spec import {pascal}Spec
from kCuteDSL.core import IndexModel, LaunchConfig
from kCuteDSL.testing import symbolic_verified


class {pascal}IndexModel(IndexModel):
    def __init__(self, spec: {pascal}Spec) -> None:
        spec.validate()
        self._spec = spec

    @property
    def spec(self) -> {pascal}Spec:
        return self._spec

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        tpb = self._spec.threads_per_block
        return LaunchConfig(grid=((n + tpb - 1) // tpb, 1, 1), block=(tpb, 1, 1))


@symbolic_verified
def check_{op_name}_grid_coverage(n: int, tpb: int) -> int:
    assert 0 < n
    assert 0 < tpb <= 1024
    grid_x = (n + tpb - 1) // tpb
    assert grid_x * tpb >= n
    assert (grid_x - 1) * tpb < n
    return grid_x
'''
        for fname, content in files.items():
            target = pkg / fname
            target.write_text(content, encoding="utf-8")
            created.append(target)

    if tests_dir is not None:
        tdir = Path(tests_dir)
        tdir.mkdir(parents=True, exist_ok=True)
        tfile = tdir / f"test_{op_name}.py"
        tfile.write_text(
            f'''"""Smoke & property tests for {pascal}Kernel."""

from __future__ import annotations

from hypothesis import given, settings, strategies as st

from {mod} import {pascal}Kernel, {pascal}Spec


def test_{op_name}_spec_and_aot_signature() -> None:
    kernel = {pascal}Kernel({pascal}Kernel.default_spec())
    assert kernel.aot_signature().name == "{op_name}"


@settings(max_examples=20)
@given(n=st.integers(min_value=1, max_value=8192))
def test_{op_name}_launch_config_covers_n(n: int) -> None:
    spec = {pascal}Spec()
    cfg = {pascal}Kernel(spec).launch_config(n)
    assert cfg.grid[0] * cfg.block[0] >= n
''',
            encoding="utf-8",
        )
        created.append(tfile)
    return created


def register_enforced_module(op_path: Path, pyproject_path: Path = Path("pyproject.toml")) -> bool:
    """Append ``op_path`` to ``[tool.kcutedsl].enforced_modules`` if not already present."""
    if not pyproject_path.is_file():
        return False
    rel = op_path.as_posix().rstrip("/")
    text = pyproject_path.read_text(encoding="utf-8")
    if f'"{rel}"' in text or f"'{rel}'" in text or "enforced_modules" not in text:
        return False
    idx = text.find("enforced_modules")
    bracket_end = text.find("]", idx)
    if bracket_end == -1:
        return False
    prefix = text[:bracket_end].rstrip()
    comma = "" if prefix.endswith(("[", ",")) else ","
    updated = f'{prefix}{comma}\n    "{rel}",\n{text[bracket_end:]}'
    pyproject_path.write_text(updated, encoding="utf-8")
    return True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kcutedsl new-op", description="Scaffold a kCuteDSL operator.")
    p.add_argument("op_name", help="Snake_case operator name.")
    p.add_argument("--dest", type=Path, default=Path("src"))
    p.add_argument("--tests-dir", type=Path, default=Path("tests"))
    p.add_argument("--package-prefix", default=None)
    p.add_argument("--lightweight", action="store_true")
    p.add_argument("--with-model", action="store_true")
    p.add_argument(
        "--register",
        action="store_true",
        help="Register the new operator in [tool.kcutedsl].enforced_modules.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    created = scaffold_operator(
        a.op_name,
        dest_dir=a.dest,
        tests_dir=a.tests_dir,
        package_prefix=a.package_prefix,
        lightweight=a.lightweight,
        with_model=a.with_model,
    )
    for p in created:
        print(f"created: {p}")
    op_dir = a.dest / a.op_name
    registered = register_enforced_module(op_dir) if a.register else False
    if registered:
        print(f"registered: {op_dir.as_posix()} -> pyproject.toml [tool.kcutedsl].enforced_modules")
    test_flag = (
        f" --pytest-targets {(a.tests_dir / f'test_{a.op_name}.py').as_posix()}"
        if a.tests_dir
        else ""
    )
    print(
        f"next: uv run kcutedsl run {op_dir.as_posix()} "
        f"--fix --stop-on-fail --format json{test_flag}"
    )
    if not registered:
        print(
            f'note: if strict_ci is enabled, add "{op_dir.as_posix()}" to '
            "[tool.kcutedsl].enforced_modules (or pass --register)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
