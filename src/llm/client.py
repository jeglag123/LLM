"""
模块 A: LLM 抽象层 — 多供应商可插拔 LLM 调用接口

支持协议：
  - Anthropic 协议：华为云 MaaS Token Plan
  - OpenAI 兼容协议：智谱 / 硅基流动 / DeepSeek / Ollama

设计原则：
  1. 统一 chat() 接口，内部按 protocol 分发
  2. 自动记录调用日志到 SQLite
  3. 指数退避重试 + 超时保护
  4. 配置驱动，改 YAML 即切换供应商
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import logging
import sqlite3
import ssl
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

import httpx
import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class _InvalidResponse(Exception):
    """An upstream response violated the expected completion protocol."""


class LLMCallError(RuntimeError):
    """A failed LLM call with a diagnostic safe to show to callers."""

    def __init__(self, operation: str, reason: str) -> None:
        """Store the safe diagnostic independently of the upstream exception."""
        self.reason = reason
        super().__init__(f"{operation}: {reason}")


@dataclass
class ChatResponse:
    """LLM 调用响应"""
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    provider: str = ""
    model: str = ""
    raw: dict = field(default_factory=dict)
    reasoning_content: str = ""


@dataclass
class ConnectionTestResult:
    """连通性测试结果"""
    success: bool = False
    provider: str = ""
    model: str = ""
    response: str = ""
    latency_ms: float = 0.0
    error: str = ""


class LLMClient:
    """
    多供应商 LLM 客户端 — 统一调用入口

    用法:
        client = LLMClient("config/llm.yaml")
        resp = await client.chat([{"role": "user", "content": "你好"}])
        print(resp.text)
    """

    def __init__(self, config_path: str = "", *, db_path: str | Path | None = None) -> None:
        """Load project credentials and initialize an instance session and call log."""
        project_root = Path(__file__).parent.parent.parent
        load_dotenv(project_root / ".env", override=False)
        path = project_root / (config_path or "config/llm.yaml")
        self.config_path = str(path)
        with path.open(encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.active_provider = self.cfg.get("active", "huawei")
        self.providers = self.cfg.get("providers", {})
        self.defaults = self.cfg.get("defaults", {})
        self._default_session_id = f"ses_{uuid4().hex[:12]}"
        self._db_path = str(db_path if db_path is not None else project_root / "data" / "call_logs.db")
        self._init_db()

    def _init_db(self) -> None:
        """初始化调用日志 SQLite 数据库"""
        os.makedirs(os.path.dirname(self._db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS call_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                provider TEXT,
                model TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                latency_ms REAL,
                experiment_tag TEXT,
                raw_response TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _get_active_config(self) -> dict:
        """获取当前活跃供应商配置"""
        return self._get_provider_config(self.active_provider)

    def _get_provider_config(self, provider_name: str) -> dict[str, Any]:
        """Resolve request settings locally for one provider."""
        cfg = self.providers.get(provider_name, {})
        api_key_env = cfg.get("api_key_env", "")
        settings = {**self.defaults, **cfg}
        return {
            **cfg,
            "api_key": os.environ.get(api_key_env, ""),
            "temperature": settings.get("temperature", 0.0),
            "max_tokens": settings.get("max_tokens", 2048),
            "timeout": settings.get("timeout_seconds", 60),
            "max_retries": settings.get("max_retries", 3),
            "retry_delay_base": settings.get("retry_delay_base", 2),
        }

    def _session_headers(self, cfg: dict[str, Any], session_id: Optional[str]) -> dict[str, str]:
        """Supply a stable OpenCode session header when the provider requires it."""
        if cfg.get("require_session_header") or "opencode.ai" in cfg.get("base_url", "").lower():
            value = session_id or self._default_session_id
            return {"x-opencode-session": value if value.startswith("ses_") else f"ses_{value}"}
        return {}

    @staticmethod
    def _failure_reason(error: Exception) -> str:
        """Describe a failure without retaining URLs, headers or response bodies."""
        if isinstance(error, httpx.HTTPStatusError):
            return f"HTTP {error.response.status_code}"
        if isinstance(error, _InvalidResponse):
            return str(error)
        cause: BaseException | None = error
        while cause is not None:
            if isinstance(cause, ssl.SSLCertVerificationError):
                return "TLS certificate verification failed"
            cause = cause.__cause__
        return type(error).__name__

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        experiment_tag: str = "",
        fallback_providers: Optional[list[str]] = None,
        session_id: Optional[str] = None,
    ) -> ChatResponse:
        """
        统一聊天接口（异步），支持供应商自动 fallback

        Args:
            messages: 消息列表 [{"role": "user/assistant/system", "content": "..."}]
            model: 覆盖默认模型名
            temperature: 覆盖默认温度
            max_tokens: 覆盖默认最大 token 数
            experiment_tag: 实验标签（用于日志分组）
            fallback_providers: fallback 供应商列表，不传则仅使用当前活跃供应商
            session_id: OpenCode 会话标识，默认使用实例标识

        Returns:
            ChatResponse 包含文本、token 统计、延迟等
        """
        providers_to_try = list(dict.fromkeys([self.active_provider, *(fallback_providers or [])]))
        failure = "no configured provider"

        for provider_name in providers_to_try:
            if provider_name not in self.providers:
                continue
            cfg = self._get_provider_config(provider_name)
            protocol = cfg.get("protocol", "openai_compatible")
            use_model = model or cfg.get("model", "")
            use_temperature = temperature if temperature is not None else cfg["temperature"]
            use_max_tokens = max_tokens if max_tokens is not None else cfg["max_tokens"]
            session_headers = self._session_headers(cfg, session_id)
            call = self._call_anthropic if protocol == "anthropic" else self._call_openai_compat

            start_time = time.monotonic()

            for attempt in range(cfg["max_retries"]):
                try:
                    result = await call(messages, cfg, use_model, use_temperature, use_max_tokens,
                                        session_headers)

                    latency_ms = (time.monotonic() - start_time) * 1000
                    response = ChatResponse(
                        text=result["text"],
                        input_tokens=result.get("input_tokens", 0),
                        output_tokens=result.get("output_tokens", 0),
                        total_tokens=result.get("total_tokens", 0),
                        latency_ms=latency_ms,
                        provider=provider_name,
                        model=use_model,
                        raw=result.get("raw", {}),
                        reasoning_content=result.get("reasoning_content", ""),
                    )

                    self._log_call(response, experiment_tag)
                    return response

                except (httpx.TimeoutException, httpx.HTTPStatusError) as e:
                    failure = self._failure_reason(e)
                    logger.warning(
                        "LLM 调用失败 [%s] (尝试 %d/%d): %s",
                        provider_name, attempt + 1, cfg["max_retries"], failure,
                    )
                    if attempt + 1 < cfg["max_retries"]:
                        await asyncio.sleep(cfg["retry_delay_base"] ** attempt)
                except Exception as e:
                    failure = self._failure_reason(e)
                    logger.error("LLM 调用异常 [%s]: %s", provider_name, failure)
                    break

        raise LLMCallError("LLM 调用最终失败", failure)

    async def _call_anthropic(
        self,
        messages: list[dict],
        cfg: dict[str, Any],
        model: str,
        temperature: float,
        max_tokens: int,
        session_headers: dict[str, str],
    ) -> dict:
        """Anthropic 协议调用（华为云 MaaS Token Plan）

        华为云 MaaS Token Plan 兼容 Anthropic Messages API 格式：
        - 请求：POST {base_url}/v1/messages
        - 认证：x-api-key header
        - 响应：{content: [{type: "text", text: "..."}], usage: {...}}
        """
        # 分离 system 消息和对话消息
        system_content = ""
        anthropic_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content += msg["content"] + "\n"
            else:
                anthropic_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })

        # 华为云 MaaS 使用 Anthropic Messages API 格式，需要 /v1/messages 路径
        api_url = cfg.get("base_url", "").rstrip("/")
        if not api_url.endswith("/v1/messages"):
            api_url += "/v1/messages"

        payload = {
            "model": model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_content.strip():
            payload["system"] = system_content.strip()

        headers = {
            "x-api-key": cfg["api_key"],
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            **session_headers,
        }

        async with httpx.AsyncClient(timeout=cfg["timeout"]) as client:
            resp = await client.post(
                api_url,
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        text = ""
        input_tokens = 0
        output_tokens = 0

        # 解析响应内容
        if "content" in data and isinstance(data["content"], list):
            for block in data["content"]:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        break
                    if "text" in block and not text:
                        text = block["text"]
            if not text:
                text = "".join(
                    b if isinstance(b, str) else b.get("text", "")
                    for b in data["content"]
                )
        elif isinstance(data.get("content"), str):
            text = data["content"]

        if "usage" in data:
            input_tokens = data["usage"].get("input_tokens", 0)
            output_tokens = data["usage"].get("output_tokens", 0)
        if not input_tokens and not output_tokens:
            input_tokens = data.get("input_tokens", 0)
            output_tokens = data.get("output_tokens", 0)

        logger.debug(
            f"Anthropic 调用成功: model={model}, "
            f"input_tokens={input_tokens}, output_tokens={output_tokens}, "
            f"text_len={len(text)}"
        )

        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "raw": {key: data[key] for key in ("id", "type", "model", "stop_reason", "usage") if key in data},
        }

    @staticmethod
    def _openai_request(
        cfg: dict[str, Any],
        messages: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
        session_headers: dict[str, str],
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        """Build the common OpenAI-compatible request for both delivery modes."""
        api_url = cfg.get("base_url", "").rstrip("/")
        if not api_url.endswith("/chat/completions"):
            api_url += "/chat/completions"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
            "User-Agent": "LongMem-Agent/1.0",
            **session_headers,
        }
        return api_url, payload, headers

    @staticmethod
    def _openai_usage(usage: dict[str, Any]) -> tuple[int, int, int]:
        """Read token counts across OpenAI-compatible usage formats."""
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
        total_tokens = usage.get("total_tokens")
        return input_tokens, output_tokens, input_tokens + output_tokens if total_tokens is None else total_tokens

    async def _call_openai_compat(
        self,
        messages: list[dict],
        cfg: dict[str, Any],
        model: str,
        temperature: float,
        max_tokens: int,
        session_headers: dict[str, str],
    ) -> dict:
        """Read a non-streaming OpenAI-compatible completion."""
        api_url, payload, headers = self._openai_request(
            cfg, messages, model, temperature, max_tokens, session_headers,
        )
        async with httpx.AsyncClient(timeout=cfg["timeout"]) as client:
            resp = await client.post(api_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        if not isinstance(data, dict) or data.get("error") or not data.get("choices"):
            raise _InvalidResponse("invalid chat completion")
        choice = data["choices"][0]
        if choice.get("finish_reason") == "error":
            raise _InvalidResponse("upstream chat completion error")
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        input_tokens, output_tokens, total_tokens = self._openai_usage(usage)
        raw = {key: data[key] for key in ("id", "object", "created", "model") if key in data}
        raw.update(finish_reason=choice.get("finish_reason"), usage=usage)
        return {
            "text": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or "",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "raw": raw,
        }

    @staticmethod
    async def _sse_events(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str, str]]:
        """Assemble SSE data fields at blank lines, and flush the last event at EOF."""
        event_type = ""
        data_lines: list[str] = []
        event_size = 0
        max_event_chars = 1024 * 1024
        async for line in lines:
            if not line:
                if data_lines or event_type == "error":
                    yield event_type, "\n".join(data_lines)
                event_type = ""
                data_lines.clear()
                event_size = 0
                continue
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event_type = value
            elif field == "data":
                event_size += len(value) + 1
                if event_size > max_event_chars:
                    raise _InvalidResponse("SSE event exceeded the size limit")
                data_lines.append(value)
        if data_lines or event_type == "error":
            yield event_type, "\n".join(data_lines)

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        experiment_tag: str = "",
        session_id: Optional[str] = None,
    ) -> AsyncIterator[dict]:
        """Stream reasoning and text deltas, then log and emit the completed response."""
        provider_name = self.active_provider
        cfg = self._get_provider_config(provider_name)
        if cfg.get("protocol", "openai_compatible") != "openai_compatible":
            raise ValueError("chat_stream requires an openai_compatible provider")

        use_model = model or cfg.get("model", "")
        api_url, payload, headers = self._openai_request(
            cfg, messages, use_model,
            temperature if temperature is not None else cfg["temperature"],
            max_tokens if max_tokens is not None else cfg["max_tokens"],
            self._session_headers(cfg, session_id),
        )
        payload.update(stream=True, stream_options={"include_usage": True})
        headers["Accept"] = "text/event-stream"
        text_parts: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason = None
        saw_done = False
        start_time = time.monotonic()

        try:
            async with httpx.AsyncClient(timeout=cfg["timeout"]) as client:
                async with client.stream("POST", api_url, headers=headers, json=payload) as response:
                    response.raise_for_status()
                    async for event_type, data in self._sse_events(response.aiter_lines()):
                        if event_type == "error":
                            raise _InvalidResponse("upstream stream error")
                        data = data.strip()
                        if not data:
                            continue
                        if data == "[DONE]":
                            saw_done = True
                            break

                        chunk = json.loads(data)
                        if not isinstance(chunk, dict) or chunk.get("error") is not None or chunk.get("type") == "error":
                            raise _InvalidResponse("upstream stream error")
                        if chunk.get("usage"):
                            usage.update(chunk["usage"])
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        finish_reason = choice.get("finish_reason") or finish_reason
                        if finish_reason not in (None, "stop"):
                            reason = {
                                "length": "stream exceeded the output token limit",
                                "content_filter": "stream content was filtered",
                                "tool_calls": "stream requested unsupported tool calls",
                                "function_call": "stream requested unsupported tool calls",
                                "error": "upstream stream error",
                            }.get(finish_reason, "stream reported an unsupported finish reason")
                            raise _InvalidResponse(reason)
                        delta = choice.get("delta") or {}
                        reasoning = delta.get("reasoning_content")
                        content = delta.get("content")
                        if reasoning:
                            yield {"type": "reasoning", "content": reasoning}
                        if content:
                            text_parts.append(content)
                            yield {"type": "token", "content": content}

            if finish_reason != "stop" and not saw_done:
                raise _InvalidResponse("stream ended before completion")
            text = "".join(text_parts)
            if not text.strip():
                raise _InvalidResponse("stream completed without text")
            input_tokens, output_tokens, total_tokens = self._openai_usage(usage)
        except Exception as e:
            failure = self._failure_reason(e)
            logger.warning("LLM 流式调用失败 [%s]: %s", provider_name, failure)
            raise LLMCallError("LLM 流式调用失败", failure) from None

        latency_ms = (time.monotonic() - start_time) * 1000
        self._log_call(ChatResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            provider=provider_name,
            model=use_model,
            raw={"finish_reason": finish_reason, "usage": usage},
        ), experiment_tag)
        yield {"type": "done", "text": text, "usage": usage, "latency_ms": latency_ms}

    def chat_sync(
        self, messages: list[dict], session_id: Optional[str] = None, **kwargs: Any,
    ) -> ChatResponse:
        """同步包装（兼容非异步场景）"""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.chat(messages, session_id=session_id, **kwargs))

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, self.chat(messages, session_id=session_id, **kwargs)).result()

    def test_connection(self) -> ConnectionTestResult:
        """连通性测试——发送最简消息验证 API 可达性"""
        try:
            resp = self.chat_sync(
                [{"role": "user", "content": "请回复'连接成功'四个字"}],
                temperature=0,
                max_tokens=20,
            )
            return ConnectionTestResult(
                success=True,
                provider=self.active_provider,
                model=self._get_active_config().get("model", ""),
                response=resp.text[:100],
                latency_ms=resp.latency_ms,
            )
        except Exception as e:
            return ConnectionTestResult(
                success=False,
                provider=self.active_provider,
                model=self._get_active_config().get("model", ""),
                error=e.reason if isinstance(e, LLMCallError) else self._failure_reason(e),
            )

    def switch_provider(self, provider_name: str) -> None:
        """切换活跃供应商"""
        if provider_name not in self.providers:
            raise ValueError(f"未知供应商: {provider_name}，可选: {list(self.providers.keys())}")
        self.active_provider = provider_name
        logger.info(f"已切换至供应商: {provider_name}")

    def _log_call(self, response: ChatResponse, tag: str = "") -> None:
        """记录调用日志到 SQLite"""
        try:
            conn = sqlite3.connect(self._db_path)
            conn.execute(
                """INSERT INTO call_logs
                   (timestamp, provider, model, input_tokens, output_tokens,
                    total_tokens, latency_ms, experiment_tag, raw_response)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    response.provider,
                    response.model,
                    response.input_tokens,
                    response.output_tokens,
                    response.total_tokens,
                    response.latency_ms,
                    tag,
                    json.dumps(response.raw, ensure_ascii=False)[:2000],
                ),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error("记录调用日志失败: %s", type(e).__name__)
