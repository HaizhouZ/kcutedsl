# AGENTS.md — kCuteDSL Repository Governance

You are working inside **kCuteDSL**, a strong-typed, OOP-first, Design-by-Contract Python framework for NVIDIA CUTLASS CuTe DSL.
Every change (human or AI) MUST obey the contracts and unified verification gate below.

## 1. Trust Boundary & Core Rules
- **Trust Boundary**: `kCuteDSL` governs business OOP architecture, ownership/permissions, module boundaries, and AOT/CUDA-Graph hygiene — **not** CuTe DSL hardware internals. Call `TiledCopy`, `TiledMma`, `Swizzle`, TMA, WGMMA, `tcgen05`, `SmemAllocator`, and `@cute.extern` directly inside `CuteKernel` / `KernelComponent`.
- **Module Classification (Decide Before Writing Code)**:
  - **New GPU operator**: MUST run `uv run kcutedsl new-op <name> --dest examples --register` (or create canonical `spec/workspace/components/kernel.py` + register in `[tool.kcutedsl].enforced_modules`). Standard Spec/AOT/Hypothesis tests run automatically via the `pytest11` plugin — do not hand-write boilerplate tests.
  - **Shared low-level GPU primitive**: MUST live in `common.py` inside a sealed module and be decorated with `@common_kernel` + `@cute.kernel`/`@cute.jit`.
  - **Host orchestration / multi-domain glue**: lives outside `enforced_modules` with zero `@cute.kernel`/`@cute.jit` (`KA403`), calling operators only through public `tach.toml` interfaces.
- **Canonical OOP Layers** (inside every sealed operator module):
  1. `spec.py`: `@dataclass(frozen=True)` `KernelSpec` with `@invariant` and/or real `validate(self)`.
  2. `workspace.py`: `MoveOnly` `KernelWorkspace` / `SmemWorkspace` owning private `self._*` buffers and exposing only `@public_access` typed views (`GMemRead[F32]`, etc.); zero compute loops.
  3. `components.py`: `NonAssignable` `KernelComponent` holding borrowed views and derived CuTe atoms (auto-frozen after `__init__`, no `object.__setattr__`).
  4. `kernel.py`: `@aot_kernel` `CuteKernel` importing `cute`/`cutlass` from `kCuteDSL.dsl`, explicit `stream: CuteStreamLike`, zero host-device communication/sync (`KC401` — avoid `allow_host_comm` whenever possible; if unavoidable outside CUDA Graph capture, scope the minimal lines with `with allow_host_comm(reason="..."):`), and 1:1 `aot_signature()` ↔ `launch()` capability views.
  5. `model.py` (optional): pure-Python `IndexModel` & `@symbolic_verified` CrossHair contracts.
- **Design by Contract & Enforcement Stack**:
  - `tach.toml` (`tach check`): strictly acyclic module dependencies and public interfaces.
  - `basedpyright --strict` (`reportPrivateUsage = "error"`): strict typing, private visibility, `NonAssignable` (`KC202`), and capability direction (`KC204`).
  - Rust `ast-grep` (`src/kCuteDSL/linter/rules/kcutedsl.yml`): declarative CuTe DSL & audit syntax rules (`KC101`–`KC103`, `KC302`–`KC303`, `KC401`, `KC501`, `KC504`, `KC506`, `KC508`, `KA104`, `KA202`).
  - Python ownership analyzer (`src/kCuteDSL/linter/analyzer.py`): path-sensitive `MoveOnly` (`KC201`), `LinearResource` (`KC203`), and `SmemAllocator` (`KC301`).
  - `__init_subclass__`: class invariants (`KC104`, `KC402`, `KC502`, `KC503`, `KC505`, `KC507`).
  - `kCuteDSL.contracts` (`ContractBase`, `@require`, `@ensure`, `@invariant`, `@host_contract`): host-only DbC — NEVER decorate `@cute.kernel`/`@cute.jit`.
  - Sealed-module CI (`[tool.kcutedsl].enforced_modules` + `--strict-ci`): enforces `KA101`–`KA404`.
- **Zero Fallback Policy**: NEVER write `try/except` fake `cute`/`cutlass` fallbacks, `except ImportError: pass` returning `None`/raw handles, CPU fallback paths inside GPU operators, fake CPU mocks, silent full-step (`alpha=1.0`) acceptance when a line search rejects a step, silently discarded strategy parameters (`_ = arg`), or fail-open checks — always fail closed and fix the root cause.
- **Auto-Generated Architecture Graphs**: Always generate module dependency diagrams with `uv run tach show --mermaid -o -` — NEVER hand-draw them in docs (escape dotted IDs for Mermaid rendering).
- **Rule Lookup (Single Source of Truth)**: Run `uv run kcutedsl explain --all` or `uv run kcutedsl explain <CODE>`.

## 2. Unified Verification Gate (Never Bypass CI or `--no-verify`)
```bash
# Fast incremental fix loop (git-changed files + pytest-testmon + auto-format):
uv run --no-sync kcutedsl check --changed --fix --stop-on-fail --format json
# Full pre-commit / CI gate:
uv run --no-sync kcutedsl verify-framework
uv run --no-sync kcutedsl check --strict-ci
```

## 3. Available Skills (Read On Demand)
- `skills/kcutedsl-arch/SKILL.md` — Design by Contract & module boundaries (`tach.toml`, `icontract`, `@host_contract`).
- `skills/kcutedsl-authoring/SKILL.md` — Canonical OOP layers, `SmemArena`, `@cute.jit` helpers, `@cute.extern`, scaffolder, & `KC*` rules.
- `skills/kcutedsl-aot-graph/SKILL.md` — `AotSpec`, `@variants(...)`, `--emit-stubs`, `--emit-cmake`, `CudaStream`/`CudaEvent`, and stale-guarded `CudaGraphRunner`.
- `skills/kcutedsl-testing/SKILL.md` — Hypothesis PBT, `RuleBasedStateMachine`, GPU differential/Graph checks, and CrossHair `@symbolic_verified`.
- `skills/kcutedsl-verify/SKILL.md` — Unified `kcutedsl check` triage loop and anti-cheating / sealed-module audit (`KA101`–`KA404`).
