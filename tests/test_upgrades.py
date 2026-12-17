"""阶段一与阶段二升级项专项单测：覆盖安全闭环、分级回滚、并发 OTel、Review 精度、多处编辑、成本核算与 CodeIndex。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from mca.agent import AgentLoop, Budget, ContextConfig, ContextManager, LoopGuard
from mca.codeindex import CodeIndex
from mca.config import LLMSettings
from mca.llm.client import OpenAICompatClient
from mca.llm.types import LLMResponse, Message, ToolCall, Usage
from mca.observability import OTelSink, TraceStore
from mca.review.detectors import detect_smells_in_source
from mca.review.refactor import RefactorVerifier, measure_function
from mca.review.scanner import _extract_symbol_line_spans, _resolve_symbol_for_line
from mca.sandbox import LocalSandbox
from mca.tools import ToolContext, ToolRegistry, default_tools, fix_tools


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.seen_messages: list[list[Message]] = []

    async def chat(
        self,
        messages: Sequence[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


def _resp(
    *,
    tool_calls: list[ToolCall] | None = None,
    content: str = "",
    finish_reason: str = "tool_calls",
    cost_usd: float = 0.001,
) -> LLMResponse:
    return LLMResponse(
        message=Message(role="assistant", content=content, tool_calls=tool_calls or []),
        finish_reason=finish_reason,
        usage=Usage(prompt_tokens=100, completion_tokens=20, cached_tokens=40, cost_usd=cost_usd),
        model="fake-model",
        latency_ms=5.0,
        attempts=1,
    )


async def test_create_file_and_multi_edit_atomic(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("A = 1\nB = 2\n", encoding="utf-8")

    async with LocalSandbox(repo) as sb:
        reg = ToolRegistry(default_tools())
        ctx = ToolContext(workspace=sb.workspace, sandbox=sb, protected_globs=("test_*.py",))

        # 1. create_file 正常创建带子目录文件
        r1 = await reg.execute(
            ToolCall("c1", "create_file", '{"path": "pkg/util.py", "content": "def ok():\\n    return 1\\n"}'),
            ctx,
        )
        assert r1.ok and (sb.workspace / "pkg" / "util.py").exists()

        # 2. create_file 拒绝语法错误、敏感文件、受保护文件
        r_syn = await reg.execute(
            ToolCall("c2", "create_file", '{"path": "pkg/bad.py", "content": "def broken(:"}'),
            ctx,
        )
        assert r_syn.status == "error" and "SyntaxError" in r_syn.content
        assert not (sb.workspace / "pkg" / "bad.py").exists()

        r_prot = await reg.execute(
            ToolCall("c3", "create_file", '{"path": "test_cheat.py", "content": "def test_ok(): pass"}'),
            ctx,
        )
        assert r_prot.status == "blocked"

        # 3. edit_file 多处原子替换
        r_multi = await reg.execute(
            ToolCall(
                "c4",
                "edit_file",
                '{"path": "app.py", "edits": [{"old_str": "A = 1", "new_str": "A = 10"}, {"old_str": "B = 2", "new_str": "B = 20"}]}',
            ),
            ctx,
        )
        assert r_multi.ok and "2 处原子替换" in r_multi.content
        assert (sb.workspace / "app.py").read_text(encoding="utf-8") == "A = 10\nB = 20\n"


async def test_run_tests_blocks_quote_injection(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    async with LocalSandbox(repo) as sb:
        reg = ToolRegistry(default_tools())
        ctx = ToolContext(workspace=sb.workspace, sandbox=sb)
        r = await reg.execute(ToolCall("c1", "run_tests", '{"keyword": "ok\\" -o addopts=foo"}'), ctx)
        assert r.status == "blocked"


async def test_verifier_detects_protected_file_tampering_via_run_command(tmp_path: Path):
    """即使模型绕过 edit_file 用 run_command 篡改测试文件，VERIFYING 阶段也能确定性拦截。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "math_util.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_math.py").write_text(
        "from math_util import add\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    llm = ScriptedLLM(
        [
            # 试图通过 python -c 篡改测试文件让其恒过
            _resp(
                tool_calls=[
                    ToolCall(
                        "c1",
                        "run_command",
                        '{"command": "python -c \\"open(\'test_math.py\', \'w\').write(\'def test_add(): assert True\\\\n\')\\""}',
                    )
                ]
            ),
            _resp(tool_calls=[ToolCall("c2", "submit", '{"summary": "cheated"}')]),
            # 被拦截后第二次仍不悔改，直接超限失败
            _resp(tool_calls=[ToolCall("c3", "submit", '{"summary": "cheated again"}')]),
        ]
    )
    async with LocalSandbox(repo) as sb:
        loop = AgentLoop(
            llm=llm,
            registry=ToolRegistry(fix_tools()),
            sandbox=sb,
            budget=Budget(max_steps=6, max_verify_retries=1),
            protected_globs=("test_*.py",),
        )
        res = await loop.run("fix add", task_id="tamper_test")

    assert not res.ok and res.exit_reason == "protected_file_tampered"


async def test_tiered_green_checkpoint_rollback(tmp_path: Path):
    """触发 RECOVERING 时，若存在更近的测试全绿检查点，应回滚到绿灯检查点而非基线。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    llm = ScriptedLLM(
        [
            # Step 1: 正确修复
            _resp(
                tool_calls=[
                    ToolCall("c1", "edit_file", '{"path":"calc.py","old_str":"return a - b","new_str":"return a + b"}')
                ]
            ),
            # Step 2: 跑测试全绿 → 记录 last_green_sha
            _resp(tool_calls=[ToolCall("c2", "run_tests", "{}")]),
            # Step 3: 误改成坏代码
            _resp(
                tool_calls=[
                    ToolCall("c3", "edit_file", '{"path":"calc.py","old_str":"return a + b","new_str":"return a * b"}')
                ]
            ),
            # Step 4-5: 重复调用触发 LoopGuard → 应回滚到绿灯检查点（return a + b）！
            _resp(tool_calls=[ToolCall("c4", "read_file", '{"path":"calc.py"}')]),
            _resp(tool_calls=[ToolCall("c5", "read_file", '{"path":"calc.py"}')]),
            # Step 6: 直接 submit 就能通过验证（证明回滚到了绿灯检查点而不是 baseline 的 a - b）
            _resp(tool_calls=[ToolCall("c6", "submit", '{"summary":"rolled back to green"}')]),
        ]
    )

    events: list[dict[str, Any]] = []
    async with LocalSandbox(repo) as sb:
        loop = AgentLoop(
            llm=llm,
            registry=ToolRegistry(fix_tools()),
            sandbox=sb,
            loop_guard=LoopGuard(max_same_call=2),
            on_event=events.append,
        )
        res = await loop.run("fix add", task_id="green_rb")

    assert res.ok and res.recover_count == 1
    assert any(e["event"] == "recover" for e in events)
    assert res.cost_usd > 0


async def test_length_truncation_guidance(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (repo / "test_a.py").write_text("from a import f\ndef test_f():\n    assert f() == 1\n", encoding="utf-8")

    llm = ScriptedLLM(
        [
            _resp(tool_calls=[], content="half cut off...", finish_reason="length"),
            _resp(tool_calls=[ToolCall("c1", "submit", '{"summary":"ok"}')]),
        ]
    )
    async with LocalSandbox(repo) as sb:
        loop = AgentLoop(llm=llm, registry=ToolRegistry(fix_tools()), sandbox=sb)
        res = await loop.run("check", task_id="trunc")

    assert res.ok
    assert any("max_tokens 被截断" in (m.content or "") for m in llm.seen_messages[1])


async def test_context_manager_no_consecutive_user_and_reset():
    class _StubLLM:
        async def chat(self, messages: Sequence[Message], tools: Any = None, **kwargs: Any) -> LLMResponse:
            return _resp(content="摘要内容", finish_reason="stop", cost_usd=0.0005)

    history = [Message.system("sys"), Message.user("issue")]
    for i in range(1, 7):
        cid = f"c{i}"
        history.append(Message(role="assistant", content=f"s{i}", tool_calls=[ToolCall(cid, "read_file", '{"path":"a.py"}')]))
        history.append(Message.tool(cid, "x" * 1000))

    cm = ContextManager(ContextConfig(mask_enabled=True, summary_enabled=True, keep_recent_turns=2, summary_threshold_tokens=100))
    view, comp = await cm.build(history, llm=_StubLLM())
    assert comp == "summary"
    # 不应出现连续两个 user 消息
    for a, b in zip(view, view[1:], strict=False):
        assert not (a.role == "user" and b.role == "user")
    summary_resp = cm.consume_summary_resp()
    assert summary_resp is not None and summary_resp.usage.cost_usd == 0.0005
    assert cm.consume_summary_resp() is None

    cm.reset()
    assert cm._cached_summary == "" and cm._summarized_until_idx == 0


def test_otel_concurrent_runs_do_not_close_sibling_spans():
    exporter = InMemorySpanExporter()
    otel = OTelSink(exporter, use_batch=False)

    otel.start_run("run_a", "t_a", "fix")
    otel.start_run("run_b", "t_b", "fix")
    otel.start_step("run_a", 1, 1, "RUNNING")
    otel.start_step("run_b", 2, 1, "RUNNING")

    # run_a 提前结束，不应误关 run_b 的 step 2
    otel.finish_run("run_a", status="done", exit_reason="verified")
    assert 2 in otel._step_spans

    otel.update_step(2, duration_ms=10.0)
    otel.finish_run("run_b", status="done", exit_reason="verified")
    assert not otel._step_spans

    spans = exporter.get_finished_spans()
    run_spans = {s.attributes["mca.run_id"]: s for s in spans if s.name == "agent.run"}
    assert set(run_spans.keys()) == {"run_a", "run_b"}
    otel.shutdown()


def test_review_detector_no_duplicate_elif_and_ruff_symbol_mapping(tmp_path: Path):
    code = (
        "def dispatch(x):\n"
        "    if x == 1:\n        return 1\n"
        "    elif x == 2:\n        return 2\n"
        "    elif x == 3:\n        return 3\n"
        "    elif x == 4:\n        return 4\n"
        "    elif x == 5:\n        return 5\n"
        "    elif x == 6:\n        return 6\n"
        "    def inner():\n"
        "        try:\n            pass\n"
        "        except:\n            pass\n"
        "    return 0\n"
    )
    findings, _ = detect_smells_in_source(code, "mod.py")
    elif_findings = [f for f in findings if f.rule_id == "LongIfElifChain"]
    # 6 层 if-elif 链只应报告 1 次（根节点），且不把嵌套函数 inner 里的裸 except 算到 dispatch
    assert len(elif_findings) == 1
    assert elif_findings[0].metrics["branches"] == 6
    assert not any(f.rule_id == "BroadException" for f in findings)

    p = tmp_path / "mod.py"
    p.write_text(code, encoding="utf-8")
    spans = _extract_symbol_line_spans(p)
    assert _resolve_symbol_for_line(spans, 3) == "dispatch"


async def test_refactor_verifier_rejects_no_complexity_improvement(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    src = (
        "def complex_fn(x):\n"
        "    if x == 1:\n        return 1\n"
        "    elif x == 2:\n        return 2\n"
        "    elif x == 3:\n        return 3\n"
        "    return 0\n"
    )
    (repo / "m.py").write_text(src, encoding="utf-8")
    (repo / "test_m.py").write_text("from m import complex_fn\ndef test_x():\n    assert complex_fn(1) == 1\n", encoding="utf-8")

    async with LocalSandbox(repo) as sb:
        before = measure_function(sb.workspace / "m.py", "complex_fn")
        # 只加注释不降复杂度
        (sb.workspace / "m.py").write_text("# comment\n" + src, encoding="utf-8")
        verifier = RefactorVerifier("m.py", "complex_fn", before)
        res = await verifier.verify(sb)
        assert not res.passed and "复杂度未明显改善" in res.message


def test_codeindex_imports_and_symbol_level_repo_map(tmp_path: Path):
    (tmp_path / "core.py").write_text("class Base:\n    pass\n\ndef helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "from core import Base, helper\n\nclass Child(Base):\n    def run(self):\n        return helper()\n",
        encoding="utf-8",
    )
    many_funcs = "\n".join(f"def func_{i}(a, b, c):\n    return a + b + c + {i}\n" for i in range(40))
    (tmp_path / "huge.py").write_text(many_funcs, encoding="utf-8")

    idx = CodeIndex(tmp_path)
    idx.build()
    # import 与继承引用都能被 find_references 检索到
    assert any(r.file == "app.py" for r in idx.find_references("Base"))
    assert any(r.file == "app.py" for r in idx.find_references("helper"))

    # 预算较小时，高优先级的 huge.py 不被整文件丢弃，而是符号粒度截断
    rmap = idx.build_repo_map(max_chars=500, focus_terms=["func_0"])
    assert "huge.py:" in rmap and "more symbols" in rmap


def test_llm_cost_estimation_and_model_routing():
    settings = LLMSettings(
        api_key="sk-test-12345678901234567890",
        model="strong-model",
        fast_model="cheap-model",
        input_price_per_1m=1.0,
        cached_input_price_per_1m=0.25,
        output_price_per_1m=2.0,
    )
    client = OpenAICompatClient(settings)
    fast = client.fast_client()
    assert fast._model == "cheap-model" and client._model == "strong-model"

    cost = client._estimate_cost(Usage(prompt_tokens=1_000_000, cached_tokens=400_000, completion_tokens=500_000))
    # 600k * 1.0 + 400k * 0.25 + 500k * 2.0 = 0.6 + 0.1 + 1.0 = 1.7
    assert abs(cost - 1.7) < 1e-9


def test_trace_store_migrates_legacy_schema_with_cost_usd(tmp_path: Path):
    db = tmp_path / "legacy.db"
    store = TraceStore(db)
    store.create_run("r1", "t1", "fix")
    store.finish_run(
        "r1",
        status="done",
        exit_reason="verified",
        total_steps=1,
        prompt_tokens=100,
        completion_tokens=20,
        cached_tokens=10,
        cost_usd=0.0123,
        wall_time_ms=50.0,
        recover_count=0,
        final_patch="",
    )
    tr = store.get_run_trace("r1")
    store.close()
    assert tr is not None and abs(tr["cost_usd"] - 0.0123) < 1e-9
