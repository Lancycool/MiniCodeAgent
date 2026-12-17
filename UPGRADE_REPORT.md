# MiniCodeAgent 工程升级与加固报告（阶段一 + 阶段二）

> **更新日期**：2026-12-17  
> **验证状态**：`ruff check src tests` **0 errors** ｜ `pytest` **105 passed**（新增 12 项核心专项单测，原 93 项全部通过）

---

## 一、升级背景与目标

在完成 `MiniCodeAgent` 核心运行时、AST 索引、Review 重构引擎、OpenTelemetry 双写追踪与 SWE-bench 评测闭环后，本次针对代码库做了一次全面工程审阅，集中解决**运行时与并发 Bug、纵深安全缺口、静态分析精度偏差**（阶段一），并同步落地**分级绿灯回滚、多处原子编辑、PageRank 符号级 Repo Map、Model Routing 与成本核算、CLI 实时进度与补丁落盘**（阶段二），使项目从“功能完备的原型”演进为“可落地、可观测、抗作弊的生产级 Coding Agent 引擎”。

---

## 二、阶段一：稳定性、安全性与静态分析精度加固

### 1. 运行时与并发缺陷修复

| 问题项 | 原有缺陷 | 本次改进 | 涉及文件 |
|---|---|---|---|
| **私有 Endpoint 泄露风险** | `LLMSettings.base_url` 默认硬编码了私有阿里云百炼地址 | 改为公开通用的 `https://api.deepseek.com` 与 `deepseek-chat`，同步更新 `.env.example` | `src/mca/config.py`<br>`.env.example` |
| **并发 OTel Span 串扰** | `OTelSink.finish_run(run_id)` 清空全局 `_step_spans`，并发多任务时一个 run 结束会误杀其他正在运行任务的 step span | `_step_spans` 改为记录 `(owner_run_id, span)`，`finish_run` 仅关闭属于当前 `run_id` 的 span | `src/mca/observability/otel.py` |
| **Docker 容器启动失败泄漏** | `DockerSandbox.start()` 在容器启动后若 `git init` 失败，不会触发 `__aexit__`，残留孤儿容器与临时目录 | `start()` 增加 `try/except`，异常时自动调用 `await self.stop()` 清理容器与临时目录 | `src/mca/sandbox/docker_sandbox.py` |
| **ContextManager 状态与协议缺陷** | ① 摘要 LLM 调用未计入 Token/成本与 Tracer；② `summary_msg` 用 `user` 角色，紧跟 `prefix` 后出现连续 `user` 消息；③ 跨 run 复用时摘要缓存未清空 | ① 新增 `consume_summary_resp()` 将摘要消耗计入 `AgentState` 与 `Tracer`；② 改用 `system` 角色承载工作记忆；③ 新增 `reset()` 并在 `AgentLoop.run()` 开头重置 | `src/mca/agent/context.py`<br>`src/mca/agent/loop.py` |
| **双重 git checkpoint 开销** | `edit_file` 与 `AgentLoop` 各自调用了一次 `sandbox.checkpoint()` | 在 `ToolContext` 记录 `last_checkpoint_sha`，`AgentLoop` 直接复用，消除冗余 git 子进程/容器 `exec` | `src/mca/tools/base.py`<br>`src/mca/tools/edit_tools.py`<br>`src/mca/agent/loop.py` |
| **SWE-bench 并发 clone 竞态 & tar 安全** | 多协程首次同时 `git clone` 同仓库会目录冲突；`tarfile.extractall()` 缺少安全过滤 | 引入按 repo 分片的 `threading.Lock`；`extractall` 启用 `filter="data"` | `src/mca/harness/swebench.py` |
| **HTTP 连接池释放** | `OpenAICompatClient` 未提供关闭接口 | 新增 `aclose()` 与 `async with` 上下文管理，CLI 入口统一托管释放 | `src/mca/llm/client.py`<br>`src/mca/cli.py` |

### 2. 纵深安全闭环

- **封堵 `run_command` 篡改测试文件的 Reward Hacking 漏洞**：
  - 在 `Sandbox` 协议、`LocalSandbox`、`DockerSandbox` 中新增 `changed_files()`（基于 `git diff --cached --name-only baseline_sha`）；
  - `AgentLoop._step_verifying` 在运行 `Verifier` 前先对所有变更路径执行 `ctx.is_protected()` 确定性校验，即使模型绕过 `edit_file` 用 `python -c` 或 shell 重定向篡改了 `tests/*`，也会在验证阶段被拦截并打回（超限则以 `exit_reason="protected_file_tampered"` 失败）。
- **新增受控的 `create_file` 工具**：
  - 新增 `CreateFileTool`（`src/mca/tools/edit_tools.py`），统一接受路径越界检查、敏感文件拦截、受保护文件拦截、防误覆盖（默认 `overwrite=False`）以及 Python AST 语法预检，避免模型因无法新建文件而被迫使用 `run_command`。
- **加固 `run_tests` 参数校验**：
  - `RunTestsTool` 的 `keyword` 参数由黑名单字符检查升级为严格白名单正则 `^[A-Za-z0-9_.\-\s()]+$`，彻底消除引号逃逸与 pytest CLI 参数注入风险。

### 3. Review 引擎静态分析精度与重构双裁决

- **修复 `LongIfElifChain` 重复计数与嵌套定义污染**（`src/mca/review/detectors.py`）：
  - 新增 `_iter_own_nodes()`，遍历函数内部语句时跳过嵌套函数/类定义，并跳过作为父级 `If.orelse` 的 `elif` 子节点，6 层 `if-elif` 链仅准确上报 1 次。
- **`ruff` 告警精准归因到函数/方法热点**（`src/mca/review/scanner.py`）：
  - 新增 `_extract_symbol_line_spans()` 与 `_resolve_symbol_for_line()`，将 `ruff` 的行号映射到所属方法/函数/类符号（最小范围优先），不再全部堆叠到 `<module>`。
- **新增 `RefactorVerifier`（测试 + 复杂度双裁决）**（`src/mca/review/refactor.py`）：
  - 重构提交时不仅要求 `pytest` 全绿且 `git diff` 非空，还通过确定性度量确认目标公开符号未被删除、且圈复杂度/行数/嵌套深度确有改善且未恶化，防止“只改注释的假重构”。

### 4. 工程基建与 CI

- 在 `pyproject.toml` 新增 `[tool.ruff]` 统一代码规范（`E, F, I, UP, B, SIM`），清理全仓所有 lint 告警至 **0 errors**；
- 新增 GitHub Actions CI 工作流（`.github/workflows/ci.yml`），覆盖 Python 3.11 / 3.12 自动执行 `ruff check` 与 `pytest -v`。

---

## 三、阶段二：核心能力跃升与体验打磨

### 1. 分级绿灯检查点回滚（Tiered Checkpoint Rollback）

- 在 `AgentState` 中新增 `last_green_sha`：每当 `run_tests` 返回 `PASSED` 时，记录当前最新检查点 SHA；
- 当 `LoopGuard` 触发 `RECOVERING` 时，若存在最近绿灯检查点且当前工作区已偏离该检查点，优先回滚到 `last_green_sha` 保留已通过测试的阶段性成果，而非一刀切回退到初始 `baseline_sha`。

### 2. 编辑工具增强与输出截断恢复

- **`edit_file` 支持同文件多处原子替换**：新增可选 `edits: list[dict[str, str]]` 参数（保持扁平 JSON Schema，兼容 `simplify_schema`），支持在单次工具调用内完成同文件多处修改，且全部通过唯一性检查与 AST 语法预检后才原子落盘；
- **`finish_reason == "length"` 专项恢复引导**：当模型输出因 `max_tokens` 截断导致未生成完整工具调用时，`AgentLoop` 记录 `guard_event="truncated_output"` 并注入针对性引导，提示精简思考或拆小编辑粒度。

### 3. `CodeIndex` 升级（Import/继承图 + 阻尼 PageRank + 符号粒度裁剪）

- **更完整的跨文件引用图**（`src/mca/codeindex/parser.py`）：除函数/方法调用 `call` 外，补齐 `import_from_statement`（含别名导入）与 `class_definition` 基类继承引用；
- **2 轮阻尼 PageRank + 符号粒度预算裁剪**（`src/mca/codeindex/index.py`）：
  - 基于跨文件引用有向图计算 2 轮阻尼 PageRank（`damping=0.85`），更准确地把“被核心业务模块广泛依赖的基础模块”排在前列；
  - Repo Map 裁剪由“整文件丢弃”升级为“符号粒度截断”（超出剩余预算时保留高优先级文件头部符号并标注 `... (N more symbols)`），防止大仓库的核心大文件从视野中彻底消失。

### 4. Model Routing 与实时成本核算（`cost_usd`）

- **Model Routing**：在 `LLMSettings` 新增 `fast_model`，`OpenAICompatClient` 提供 `fast_client()`；上下文二级摘要（`ContextManager`）与批量静态热点研判（`judge_hotspots`）自动优先走轻量模型降本提速；
- **含缓存折扣的成本核算**：支持按百万 Token 单价（`input_price_per_1m` / `cached_input_price_per_1m` / `output_price_per_1m`）实时计算 `cost_usd`，全链路写入 `Usage`、`AgentState`、`RunResult`、SQLite `TraceStore`（含旧库自动 `ALTER TABLE` 迁移）、`OTelSink` 属性与终端 Trace 回放。

### 5. CLI 实时进度与补丁落盘

- `AgentLoop` 新增 `on_event` 回调，CLI（`mca fix`）在 `stderr` 实时输出步骤编号、FSM Phase、工具耗时与状态、LoopGuard 回滚与验证结果，消除运行期黑屏；
- `mca fix` 与 `mca review --refactor` 新增 `--apply`（仅在确定性验证通过后用 `git apply` 安全合入原仓库）与 `--patch-out <path>`（导出标准 `.patch` 文件）；`mca review --refactor` 同步透传 `--otel`。

---

## 四、验证结果汇总

| 检查项 | 升级前 | 升级后 |
|---|---|---|
| 单元测试数量与结果 | 93 passed | **105 passed**（+12 专项单测，100% 通过） |
| `ruff check src tests` | 未配置规则，存在多处告警 | **All checks passed! (0 errors)** |
| CI 自动化检查 | 无 | GitHub Actions（Python 3.11 / 3.12） |
| 安全防线 | 仅 `edit_file` 拦截受保护文件 | `edit_file` + `create_file` + 验证期 `git diff` 确定性防篡改 |
| 熔断回滚策略 | 仅回滚至 `baseline_sha` | 优先回滚至最近绿灯检查点（`last_green_sha`） |
| 成本可观测性 | 仅统计 Token | Token + 缓存命中折扣 `cost_usd` + SQLite/OTel 双写 |
