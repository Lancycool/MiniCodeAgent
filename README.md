# MiniCodeAgent (`mca`)

> 一个从零手写、**不依赖 LangChain 等黑盒框架**的轻量级代码 Agent 运行时与评测 Harness。
> 支持 **Fix（自主定位与修复 Bug）** 与 **Review（遗留“屎山代码”静态诊断 + 测试护航安全重构）** 两种工作模式。

## 为什么做这个项目

相比“调包套壳 + 简单 RAG”，本项目聚焦于真实 Coding Agent 工程落地的核心难题：
- **可控的多轮状态机**：显式 FSM（`INIT → RUNNING → RECOVERING / VERIFYING → DONE / FAILED`），`submit` 不等于结束，必须经确定性测试裁决；
- **模型与确定性代码的边界**：AST 语法预检、单/多处原子 Search-Replace 与 `create_file`、确定性防测试篡改（`git diff` 校验）、4 条确定性 LoopGuard 死循环熔断与 **绿灯检查点分级回滚**；
- **结构化代码检索与上下文压缩**：`tree-sitter` 容错 AST 索引（含 `import` / 继承关系图与阻尼 PageRank）+ 符号粒度裁剪 Repo Map + 观察折叠 + 工作记忆摘要（支持 **Model Routing** 轻量模型降本）；
- **纵深安全沙箱**：加固 `DockerSandbox`（断网 / cgroups / 非 root / 去特权 / 只读根文件系统 / 失败自动清理）+ 敏感文件隔离与输出密钥脱敏；
- **全链路可观测性与评测 Harness**：SQLite 四表 Trace + OpenTelemetry（GenAI 语义约定，支持并发多 Run 隔离）+ Token 缓存折扣成本核算（`cost_usd`）+ 自建 `MiniBench` & 真实 `SWE-bench Lite` 并发评测框架。

---

## 系统架构

```mermaid
flowchart TD
    CLI["统一 CLI: mca fix / review / trace / bench / swebench"] --> Loop
    CLI --> Review["Review 引擎: AST检测器 + radon + ruff(符号归因) → 热点排序 → Structured Output 研判"]

    subgraph Runtime["Agent Runtime (自研 FSM)"]
        Loop["AgentLoop<br/>INIT / RUNNING / RECOVERING / VERIFYING"] --> Ctx["ContextManager<br/>固定前缀 + 观察折叠 + 摘要(Model Routing)"]
        Loop --> Guard["LoopGuard & Budget<br/>死循环熔断 + 绿灯分级回滚 + 防篡改校验"]
        Loop --> LLM["LLMClient<br/>OpenAI 兼容 + 错误分类退避 + 成本核算"]
    end

    Loop --> Reg["ToolRegistry (Skill 插件层)<br/>Pydantic 校验 / 异常隔离 / 密钥脱敏 / 截断"]
    Reg --> Nav["导航 & AST: list_dir / read_file / search_code / view_outline / search_symbol / find_references"]
    Reg --> Edit["编辑: edit_file (单/多处原子替换) / create_file + AST 预检"]
    Reg --> Exec["执行: run_command (黑名单) / run_tests / submit"]

    Nav --> Index["CodeIndex (tree-sitter + PageRank 符号级 Repo Map)"]
    Edit --> Sandbox["Sandbox 接口<br/>DockerSandbox (加固常驻容器) / LocalSandbox"]
    Exec --> Sandbox
    Loop --> Tracer["Tracer (SQLite 四表 + OpenTelemetry 双写)"]
    Bench["MiniBench & SWE-bench Lite Harness (asyncio 并发 + 隐藏测试裁决)"] --> Loop
```

---

## 核心实测数据

### 1. MiniBench 消融实验（E1：开启 AST 检索 & Repo Map vs 关闭）

测试模型：`deepseek-v4.1-flash`｜6 道多类别 Python 任务（含隐藏测试防作弊）｜`asyncio` 并发运行｜详见 `bench/results/`

| 配置 | 隐藏测试通过率 | 正式验收通过率 (`verified`) | 平均步数 | 平均总 Token | 平均耗时 | 触发恢复次数 |
|---|---:|---:|---:|---:|---:|---:|
| **`full`（AST + Repo Map 全开）** | **6/6 (100.0%)** | **6/6 (100.0%)** | **6.7** | **24,555** | **11.0s** | **0** |
| `no_ast`（关闭 AST 与 Repo Map） | 6/6 (100.0%) | 5/6 (83.3%) | 10.2 | 32,487 | 16.9s | 1 |
| **相对提升** | 持平 | **+16.7 pp** | **-34.3%** | **-24.4%** | **-34.9%** | **卡死归零** |

### 2. Review 模式：遗留代码诊断与测试护航安全重构

对内置高复杂度订单模块 `order_processor.py::process_order` 执行“静态扫描 → 热点排序 → Structured Output 研判 → 沙箱安全重构（保持原函数签名、禁改测试）”：

| 指标 | 重构前 | 重构后 | 降幅 |
|---|---:|---:|---:|
| 圈复杂度（CC） | 16 | **3** | **-81.3%** |
| 函数行数 | 36 | **5** | **-86.1%** |
| 最大嵌套深度 | 5 | **1** | **-80.0%** |

### 3. 安全沙箱实测耗时 & 测试覆盖

- **加固 `DockerSandbox`**：容器冷启动 **353ms**，常驻容器内 `pytest` 执行 **229ms**（`LocalSandbox` 启动 **163ms**）。
- **工程质量**：全项目 **105 个单元测试全部通过**，`ruff check src tests` 零告警，并接入 GitHub Actions CI（Python 3.11 / 3.12 矩阵）。

---

## 快速开始

```powershell
# 1. 创建虚拟环境并安装（Python 3.11+）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. 配置 API Key（支持 DeepSeek / 百炼 / Qwen / OpenAI 等兼容接口）
copy .env.example .env

# 3. 运行全量单元测试（105 passed，无需联网）与代码规范检查
pytest -v
ruff check src tests

# 4. （可选）构建加固 Docker 沙箱镜像
docker build -t mca-python:3.11 -f sandbox_images/python.Dockerfile .
```

### CLI 使用示例

```powershell
# 自动修复指定仓库的 Bug（支持 --docker 沙箱、--apply 自动合入、--patch-out 导出补丁、--otel 追踪）
mca --otel console fix ./path/to/repo --issue "描述要修复的问题" --docker --apply

# 对遗留 Python 项目做“屎山代码”诊断，生成 runs/review_report.md（加 --refactor 执行测试+复杂度双裁决安全重构）
mca review ./path/to/legacy_repo --top-k 5 --refactor --patch-out runs/refactor.patch

# 查看全链路 Trace、回放单次运行或运行 SQL 指标统计
mca trace list
mca trace show <run_id>
mca trace stats

# 运行 MiniBench 并发消融实验
mca bench --configs full,no_ast --concurrency 2

# 运行 SWE-bench Lite 真实开源仓库子集评测（Docker 官方 test_patch 裁决）
mca swebench --preset top10 --configs full --concurrency 2
```

---

