# kCuteDSL

面向 NVIDIA CUTLASS CuTe DSL 的 **强类型、OOP 优先、完整 Design-by-Contract (DbC)** Python 框架，提供端到端静态检查、所有权分析、AOT/CMake 导出与自验证 CI 门禁。

## 核心能力

- **强类型与零样板 OOP (`kCuteDSL.types`, `kCuteDSL.dsl`, `kCuteDSL.core`)**：
  - 强类型原语（`F16`/`BF16`/`F32`/`F64`/`I32`、`ByteOffset`/`ElemOffset`、`CuteTensorLike`/`CuteStreamLike`）与统一类型化 `kCuteDSL.dsl` 门面。
  - 零开销 `DynamicExpression` 能力视图（`GMemRead`、`GMemWrite`、`GMemReadWrite`、`GMemAtomicWrite`、`SMemProducer`、`SMemConsumer`、`SMemReadView`、`RMemAccum`、`SmemPipeline`、`SmemArena`）。
  - 规范化 4+1 分层基类：`KernelSpec`、`KernelWorkspace` / `SmemWorkspace`（支持 `WorkspaceLifetime` 与事务回滚 `binding_change`）、`KernelComponent`（`__init_subclass__` 自动冻结与视图注册）、`CuteKernel` 与可选 `IndexModel`。
- **分层执行器（零重复造轮子）**：
  - **Tach (`tach.toml`)**：模块依赖无环与公开接口静态边界检查。
  - **`basedpyright --strict` (`reportPrivateUsage = "error"`)**：严格静态类型、私有字段保护、只读不可变（`KC202`）与能力读写方向（`KC204`）。
  - **Rust `ast-grep` (`src/kCuteDSL/linter/rules/kcutedsl.yml`)**：声明式 CuTe DSL 与审计语法规则（`KC101`–`KC103`, `KC302`–`KC303`, `KC401`, `KC501`, `KC504`, `KC506`, `KC508`, `KA104`, `KA202`）。
  - **路径敏感所有权分析 (`src/kCuteDSL/linter/analyzer.py`)**：`MoveOnly` 别名/转移/循环检查（`KC201`）、`LinearResource` 泄漏与分支汇合检查（`KC203`）、`SmemAllocator.allocate_tensor` 动态循环/对齐检查（`KC301`）。
  - **Host DbC (`kCuteDSL.contracts`)**：`icontract` (`@require`/`@ensure`/`@invariant`) + `beartype` (`@host_contract`) + CrossHair Z3 符号验证。
  - **独立防作弊与封锁模块审计 (`KA101`–`KA404`)**：拦截弱断言、跳过测试、敷衍豁免、裸 ignore、AOT–launch 视图失配及 `[tool.kcutedsl].enforced_modules` 绕过。
- **自动化 AOT / CMake / Stream / CUDA Graph (`kCuteDSL.aot`)**：支持 `AotSpec`、`@variants(...)`、`--emit-stubs`、`--emit-cmake`、显式 `CudaStream`/`CudaEvent` 与防陈旧 `CudaGraphRunner`。
- **形式化自验证 (`kcutedsl verify-framework`)**：18 条 Z3 架构/Trait 定理、规则目录 1:1 一致性检查、Skill 契约/路由形式化校验与 `tach check`。

## 快速开始

```bash
# 安装基础与验证依赖（Python 3.12）
uv sync

# 安装完整 CUDA / CuTe DSL 运行时（GPU 环境）
uv sync --extra cuda

# 运行框架元验证（18 条 Z3 定理 + 5 份 Skill 校验 + Tach + ast-grep）
uv run --no-sync kcutedsl verify-framework

# 运行统一严格验证门禁（ruff -> basedpyright -> ast-grep/ownership -> crosshair -> pytest -> audit/tach）
uv run --no-sync kcutedsl check --strict-ci

# 快速增量迭代（git 改动文件 + pytest-testmon + 自动格式化）
uv run --no-sync kcutedsl check --changed --fix --stop-on-fail --format json

# 查询任意规则的定义与修复方法
uv run --no-sync kcutedsl explain --all

# 脚手架生成规范化新算子
uv run --no-sync kcutedsl new-op my_op --dest examples

# AOT 干跑并生成 CMake 集成片段
uv run --no-sync kcutedsl aot examples.vec_add.kernel --dry-run --emit-cmake build/kcutedsl_aot.cmake

# 向目标 CuTe DSL 仓库一键安装 skills + AGENTS.md + CI + ast-grep 规则 + CODEOWNERS
./scripts/install-skills.sh /path/to/your-cutedsl-repo --all
```

## 目录结构

```text
├── .github/workflows/
│   ├── ci.yml                       # PR/Push 强制 CI 门禁（lockfile + verify-framework + check --strict-ci）
│   └── gpu-ci.yml                   # Self-hosted GPU 实机 AOT / CUDA Graph 验证工作流
├── AGENTS.md                        # 本仓库 AI/开发者硬约束指南
├── tach.toml                        # 模块依赖与公开接口边界配置
├── sgconfig.yml                     # 根目录 Rust ast-grep 入口（指向包内 rules/）
├── templates/                       # 下游项目模板（AGENTS.template.md / ci.template.yml / CODEOWNERS.template）
├── skills/                          # 5 份带形式化 frontmatter 契约的 AI Agent 技能
│   ├── kcutedsl-arch/SKILL.md
│   ├── kcutedsl-authoring/SKILL.md
│   ├── kcutedsl-aot-graph/SKILL.md
│   ├── kcutedsl-testing/SKILL.md
│   └── kcutedsl-verify/SKILL.md
├── src/kCuteDSL/
│   ├── traits/                      # C++20 风格 Traits & Concepts
│   ├── core/                        # KernelSpec, Workspace, KernelComponent, 能力视图, SmemArena, CuteKernel
│   ├── aot/                         # AotCompiler, CudaStream, CudaEvent, CudaGraphRunner, Stubs/CMake
│   ├── linter/                      # 路径敏感所有权分析器 + Rust ast-grep 规则集与运行器
│   ├── audit/                       # 独立防作弊与封锁模块审计器 (KA101–KA404)
│   ├── testing/                     # Hypothesis Strategies, StateMachine, CrossHair, 差分验证
│   └── verification/                # Z3 形式化定理证明器、Skill 验证器、框架完备性验证器
├── examples/
│   ├── vec_add/                     # 4 层 OOP 标杆算子
│   ├── tiled_copy/                  # Workspace + KernelComponent + SmemPipeline 标杆算子
│   └── multidomain_sim/             # 多域物理仿真器（RigidBody / FEM / MPM + Domain-Unaware PCG）
└── tests/                           # 统一验证测试集（含实机 GPU 测试）
```
