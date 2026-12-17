"""LLM 客户端：协议（接口）+ OpenAI 兼容实现。"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Protocol

from openai import AsyncOpenAI

from mca.config import LLMSettings
from mca.llm.retry import LLMError, RetryPolicy, call_with_retry
from mca.llm.types import LLMResponse, Message, ToolCall, Usage

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    """Agent Core 只依赖这个接口。测试时可以用一个返回固定响应的 FakeClient 替代。"""

    async def chat(
        self,
        messages: Sequence[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


class OpenAICompatClient:
    """适用于任何 OpenAI 兼容接口（DeepSeek / Qwen / GLM / OpenAI ...）。"""

    def __init__(
        self,
        settings: LLMSettings,
        policy: RetryPolicy | None = None,
        *,
        model_override: str | None = None,
    ) -> None:
        self._settings = settings
        self._model = model_override or settings.model
        self._policy = policy or RetryPolicy(
            max_attempts=settings.max_attempts,
            base_delay_s=settings.retry_base_delay_s,
            max_delay_s=settings.retry_max_delay_s,
        )
        # max_retries=0：关闭 SDK 内置重试，统一由我们的 call_with_retry 负责。
        # 否则两层重试叠加，实际请求次数 = 5 x 3，既难以预估成本也难以在 Trace 中观察。
        self._client = AsyncOpenAI(
            api_key=settings.api_key.get_secret_value(),
            base_url=settings.base_url,
            timeout=settings.timeout_s,
            max_retries=0,
        )

    def with_model(self, model_name: str) -> OpenAICompatClient:
        """派生使用另一模型名的客户端（用于 Model Routing，如摘要/静态研判走轻量模型）。"""
        return OpenAICompatClient(self._settings, policy=self._policy, model_override=model_name)

    def fast_client(self) -> OpenAICompatClient:
        """若配置了 fast_model 则返回轻量模型客户端，否则返回自身。"""
        if self._settings.fast_model and self._settings.fast_model != self._model:
            return self.with_model(self._settings.fast_model)
        return self

    async def aclose(self) -> None:
        """释放底层 httpx 连接池。"""
        await self._client.close()

    async def __aenter__(self) -> OpenAICompatClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def chat(
        self,
        messages: Sequence[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        s = self._settings
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [m.to_openai(include_reasoning=s.send_reasoning_content) for m in messages],
            "temperature": s.temperature,
            "max_tokens": s.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format

        start = time.perf_counter()
        resp, attempts = await call_with_retry(
            lambda: self._client.chat.completions.create(**payload),
            self._policy,
            on_retry=self._log_retry,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        parsed = self._parse(resp, latency_ms=latency_ms, attempts=attempts)
        parsed.usage.cost_usd = self._estimate_cost(parsed.usage)
        return parsed

    def _estimate_cost(self, usage: Usage) -> float:
        s = self._settings
        if not (s.input_price_per_1m or s.cached_input_price_per_1m or s.output_price_per_1m):
            return 0.0
        cached = min(usage.cached_tokens, usage.prompt_tokens)
        uncached = max(0, usage.prompt_tokens - cached)
        cached_rate = s.cached_input_price_per_1m or s.input_price_per_1m
        return (
            uncached * s.input_price_per_1m
            + cached * cached_rate
            + usage.completion_tokens * s.output_price_per_1m
        ) / 1_000_000.0

    @staticmethod
    def _log_retry(attempt: int, exc: BaseException, delay: float) -> None:
        logger.warning(
            "LLM call failed (attempt %d): %s: %s; retrying in %.2fs",
            attempt, type(exc).__name__, exc, delay,
        )

    @staticmethod
    def _parse(resp: Any, *, latency_ms: float, attempts: int) -> LLMResponse:
        """把 SDK 响应对象转换成内部类型。只依赖鸭子类型，便于用假对象做单测。"""
        if not getattr(resp, "choices", None):
            raise LLMError(f"LLM returned no choices: {resp!r}")
        choice = resp.choices[0]
        msg = choice.message

        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
            for tc in (msg.tool_calls or [])
        ]

        usage = Usage()
        if resp.usage is not None:
            usage.prompt_tokens = resp.usage.prompt_tokens or 0
            usage.completion_tokens = resp.usage.completion_tokens or 0
            # DeepSeek 用 prompt_cache_hit_tokens；OpenAI 用 prompt_tokens_details.cached_tokens
            cached = getattr(resp.usage, "prompt_cache_hit_tokens", None)
            if cached is None:
                details = getattr(resp.usage, "prompt_tokens_details", None)
                cached = getattr(details, "cached_tokens", None)
            usage.cached_tokens = cached or 0

        return LLMResponse(
            message=Message(
                role="assistant",
                content=msg.content,
                tool_calls=tool_calls,
                reasoning_content=getattr(msg, "reasoning_content", None),
            ),
            finish_reason=choice.finish_reason,
            usage=usage,
            model=getattr(resp, "model", "") or "",
            latency_ms=latency_ms,
            attempts=attempts,
        )
