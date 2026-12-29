"""CLI entrypoint for inspecting and exporting kCuteDSL AOT kernels & CMake targets."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from kCuteDSL.aot.compiler import AOT_REGISTRY, AotCompiler, AotSpec, resolve_kernel_variants
from kCuteDSL.aot.stubs import write_cmake_fragment, write_pyi_stubs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kcutedsl aot", description="Export AOT kernels & CMake.")
    p.add_argument("modules", nargs="+", help="Dotted Python modules with @aot_kernel classes.")
    p.add_argument("--export-dir", type=Path, default=None)
    p.add_argument("--build-shared", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--emit-stubs", type=Path, default=None)
    p.add_argument("--emit-cmake", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (cwd := str(Path.cwd())) not in sys.path:
        sys.path.insert(0, cwd)
    for mod in args.modules:
        importlib.import_module(mod)
    if not AOT_REGISTRY:
        print("No @aot_kernel classes discovered.", file=sys.stderr)
        return 1

    compiler = AotCompiler(cache_dir=args.export_dir)
    report: list[dict[str, Any]] = []
    stub_entries: list[tuple[str, AotSpec]] = []

    for name, kernel_cls in sorted(AOT_REGISTRY.items()):
        for symbol, spec in resolve_kernel_variants(kernel_cls, base_symbol=name):
            kernel = kernel_cls(spec)
            aot_spec = kernel.aot_signature()
            fp = aot_spec.fingerprint(kernel)
            stub_entries.append((symbol, aot_spec))
            entry: dict[str, Any] = {
                "name": name,
                "symbol": symbol,
                "aot_name": aot_spec.name,
                "fingerprint": fp,
                "options": aot_spec.compile_options_str(),
                "tensors": [t.name for t in aot_spec.tensors],
            }
            if not args.dry_run:
                art = compiler.compile(
                    kernel, export_dir=args.export_dir, build_shared=args.build_shared
                )
                entry["header"] = str(art.c_header_path) if art.c_header_path else None
                entry["object"] = str(art.object_path) if art.object_path else None
            report.append(entry)

    if args.emit_stubs is not None:
        write_pyi_stubs(args.emit_stubs, stub_entries)
    if args.emit_cmake is not None:
        write_cmake_fragment(
            args.emit_cmake,
            [(e["symbol"], e["fingerprint"]) for e in report],
            export_dir=args.export_dir or args.emit_cmake.parent,
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
