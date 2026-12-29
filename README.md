# kCuteDSL

A **strong-typed, OOP-first, Design-by-Contract (DbC)** Python framework for NVIDIA CUTLASS CuTe DSL, providing end-to-end static checks, path-sensitive ownership analysis, AOT/CMake export, automatic `pytest11` operator testing, and a strict self-verifying CI gate.

## Core Capabilities

- **Strong Typing & Zero-Boilerplate OOP (`kCuteDSL.types`, `kCuteDSL.dsl`, `kCuteDSL.core`)**:
  - Typed primitives (`F16`/`BF16`/`F32`/`F64`/`I32`, `ByteOffset`/`ElemOffset`, `CuteTensorLike`/`CuteStreamLike`) and a unified typed `kCuteDSL.dsl` facade (fail-closed when CuTe DSL is absent).
  - Zero-overhead `DynamicExpression` capability views (`GMemRead`, `GMemWrite`, `GMemReadWrite`, `GMemAtomicWrite`, `SMemProducer`, `SMemConsumer`, `SMemReadView`, `RMemAccum`, `SmemPipeline`, `SmemArena`).
  - Canonical 4+1 OOP base classes: `KernelSpec`, `KernelWorkspace` / `SmemWorkspace` (with `WorkspaceLifetime` and transactional `binding_change` rollback), `KernelComponent` (auto-freeze and auto-view registration via `__init_subclass__`), `CuteKernel` (plus `@common_kernel` and scoped `with allow_host_comm(reason="...")`), and optional `IndexModel`.
- **Layered Enforcement Stack (Zero Reinvented Wheels)**:
  - **Tach (`tach.toml`)**: Strictly acyclic module dependencies and public-interface boundaries (`exact = true`).
  - **`basedpyright --strict` (`reportPrivateUsage = "error"`)**: Strict static typing, private visibility, `NonAssignable` (`KC202`), and capability direction (`KC204`).
  - **Rust `ast-grep` (`src/kCuteDSL/linter/rules/kcutedsl.yml`) + `ruff` (`PGH`)**: Declarative CuTe DSL, no-host-communication, `: Any` ban, and audit syntax rules (`KC101`–`KC103`, `KC302`–`KC303`, `KC401`, `KC501`, `KC504`, `KC506`, `KC508`, `KA102`, `KA104`, `KA202`).
  - **Path-Sensitive Ownership Analyzer (`src/kCuteDSL/linter/analyzer.py`)**: `MoveOnly` aliasing/move/loop checks (`KC201`), `LinearResource` leak/overwrite/branch-join checks (`KC203`), and `SmemAllocator.allocate_tensor` loop/alignment checks (`KC301`).
  - **Host DbC (`kCuteDSL.contracts`)**: `icontract` (`@require`/`@ensure`/`@invariant`) + `beartype` (`@host_contract`) + CrossHair Z3 symbolic execution.
  - **Closed-World Anti-Cheating & Sealed-Module Audit (`KA101`–`KA404`)**: Python AST grammar-subset whitelist, import whitelist, canonical file/base whitelist, AOT–launch view bijection (`KA301`–`KA302`), and strict CI config whitelist (`KA404`).
- **Automated Testing (`pytest11` Plugin)**: Automatically discovers and tests every `CuteKernel` inside `[tool.kcutedsl].enforced_modules` (import/`__init_subclass__`, `default_spec()`, `validate()`, `cache_key()`, `aot_signature()`, `@variants`, and Hypothesis `launch_config` PBT) with zero boilerplate test files.
- **Automated AOT / CMake / Stream / CUDA Graph (`kCuteDSL.aot`)**: `AotSpec`, `@variants(...)`, `--emit-stubs`, `--emit-cmake`, explicit `CudaStream`/`CudaEvent`, and stale-guarded `CudaGraphRunner`.
- **Self-Verification (`kcutedsl verify-framework`)**: 18 Z3 architecture/trait theorems, 1:1 rule/trait parity checks, executable skill contract verification, and `tach check --exact`.

## Quick Start

```bash
# Install base and verification dependencies (Python 3.12)
uv sync

# Install full CUDA / CuTe DSL runtime (GPU environment)
uv sync --extra cuda

# Fast incremental iteration (git-changed files + pytest-testmon + auto-format)
uv run --no-sync kcutedsl check --changed --fix --stop-on-fail --format json

# Full strict CI gate (parallelized: ruff, basedpyright, ast-grep/ownership, CrossHair, pytest -n 4, audit/tach)
uv run --no-sync kcutedsl check --strict-ci

# Framework meta-completeness verifier (18 Z3 theorems + 5 skills + tach --exact + ast-grep)
uv run --no-sync kcutedsl verify-framework

# Look up canonical rule definitions and remediation recipes
uv run --no-sync kcutedsl explain --all

# Scaffold and register a canonical new GPU operator
uv run --no-sync kcutedsl new-op my_op --dest examples --register

# Dry-run AOT discovery and emit a CMake integration fragment
uv run --no-sync kcutedsl aot examples.vec_add.kernel --dry-run --emit-cmake build/kcutedsl_aot.cmake

# Install skills, AGENTS.md, CI workflow, ast-grep rules, and CODEOWNERS into a downstream repo
./scripts/install-skills.sh /path/to/your-cutedsl-repo --all
```

## Project Layout

```text
├── .github/workflows/
│   ├── ci.yml                       # Mandatory PR/push CI gate (lockfile + check --strict-ci)
│   └── gpu-ci.yml                   # Self-hosted GPU AOT / CUDA Graph verification workflow
├── AGENTS.md                        # Repository governance & module classification rules
├── LICENSE                          # MIT + No Capture License (MITNC-1.1)
├── tach.toml                        # Exact acyclic module & public-interface boundary config
├── sgconfig.yml                     # Root Rust ast-grep entrypoint (points to bundled rules/)
├── templates/                       # Downstream templates (AGENTS.template.md / ci.template.yml / CODEOWNERS.template)
├── skills/                          # 5 contract-verified Agent skills
│   ├── kcutedsl-arch/SKILL.md
│   ├── kcutedsl-authoring/SKILL.md
│   ├── kcutedsl-aot-graph/SKILL.md
│   ├── kcutedsl-testing/SKILL.md
│   └── kcutedsl-verify/SKILL.md
├── src/kCuteDSL/
│   ├── traits/                      # C++20-style traits & concepts
│   ├── core/                        # KernelSpec, Workspace, KernelComponent, views, SmemArena, CuteKernel
│   ├── aot/                         # AotCompiler, CudaStream, CudaEvent, CudaGraphRunner, Stubs/CMake
│   ├── linter/                      # Path-sensitive ownership analyzer + bundled Rust ast-grep rules
│   ├── audit/                       # Closed-world anti-cheating & sealed-module auditor (KA101–KA404)
│   ├── testing/                     # pytest11 auto-plugin, Hypothesis strategies, StateMachine, CrossHair, differential
│   └── verification/                # Z3 theorem prover, skill verifier, meta-completeness verifier
├── examples/
│   ├── vec_add/                     # 4-layer OOP reference operator
│   ├── tiled_copy/                  # Workspace + KernelComponent + SmemPipeline reference operator
│   └── multidomain_sim/             # Multi-domain simulator (RigidBody / FEM / MPM + domain-unaware PCG)
└── tests/                           # Unified verification test suite (including live GPU tests)
```

## License

MIT + No Capture License (`LicenseRef-MITNC-1.1`, source-available) — see [LICENSE](LICENSE) for full terms.
