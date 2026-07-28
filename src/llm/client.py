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
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import httpx
import yaml

logger = logging.getLogger(__name__)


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
        client = LLMClient("configs/llm.yaml")
        resp = await client.chat([{"role": "user", "content": "你好"}])
        print(resp.text)
    """

    def __init__(self, config_path: str = ""):
        # 解析配置文件路径
        from pathlib import Path
        if not config_path:
            project_root = Path(__file__).parent.parent.parent  # src/llm/ → 项目根
            config_path = str(project_root / "configs" / "llm.yaml")
        elif not Path(config_path).is_absolute():
            project_root = Path(__file__).parent.parent.parent
            config_path = str(project_root / config_path)

        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.active_provider = self.cfg.get("active", "huawei")
        self.providers = self.cfg.get("providers", {})
        self.defaults = self.cfg.get("defaults", {})

        # 初始化日志数据库
        from pathlib import Path; self._db_path = str(Path(__file__).parent.parent.parent / "data" / "call_logs.db")
        self._init_db()

    def _init_db(self):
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
        cfg = self.providers.get(self.active_provider, {})
        api_key_env = cfg.get("api_key_env", "")
        return {
            **cfg,
            "api_key": os.environ.get(api_key_env, ""),
            "temperature": self.defaults.get("temperature", 0.0),
            "max_tokens": self.defaults.get("max_tokens", 2048),
            "timeout": self.defaults.get("timeout_seconds", 60),
            "max_retries": self.defaults.get("max_retries", 3),
            "retry_delay_base": self.defaults.get("retry_delay_base", 2),
        }

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        experiment_tag: str = "",
        fallback_providers: Optional[list[str]] = None,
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

        Returns:
            ChatResponse 包含文本、token 统计、延迟等
        """
        providers_to_try = [self.active_provider]
        if fallback_providers:
            providers_to_try.extend(fallback_providers)

        last_error = None

        for provider_name in providers_to_try:
            if provider_name != self.active_provider:
                try:
                    self.switch_provider(provider_name)
                    logger.info(f"已自动 fallback 到供应商: {provider_name}")
                except ValueError:
                    continue

            cfg = self._get_active_config()
            protocol = cfg.get("protocol", "openai_compatible")
            use_model = model or cfg.get("model", "")
            temperature = temperature if temperature is not None else cfg["temperature"]
            max_tokens = max_tokens if max_tokens is not None else cfg["max_tokens"]
            base_url = cfg.get("base_url", "")
            api_key = cfg.get("api_key", "")

            start_time = time.monotonic()

            for attempt in range(cfg["max_retries"]):
                try:
                    if protocol == "anthropic":
                        result = await self._call_anthropic(
                            messages, base_url, api_key, use_model, temperature, max_tokens
                        )
                    else:
                        result = await self._call_openai_compat(
                            messages, base_url, api_key, use_model, temperature, max_tokens
                        )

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
                    )

                    self._log_call(response, experiment_tag)
                    return response

                except (httpx.TimeoutException, httpx.HTTPStatusError) as e:
                    delay = cfg["retry_delay_base"] ** attempt
                    logger.warning(
                        f"LLM 调用失败 [{provider_name}] "
                        f"(尝试 {attempt+1}/{cfg['max_retries']}): {e}，"
                        f"{delay:.1f}s 后重试..."
                    )
                    last_error = e
                    await asyncio.sleep(delay)
                except Exception as e:
                    logger.error(f"LLM 调用异常 [{provider_name}]: {e}")
                    last_error = e
                    break

        if provider_name != self.active_provider:
            try:
                self.switch_provider(self.active_provider)
            except ValueError:
                pass

        error_msg = f"LLM 调用最终失败: providers={providers_to_try}, error={last_error}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    async def _call_anthropic(
        self,
        messages: list[dict],
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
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
        api_url = base_url.rstrip("/")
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
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        # 调试日志
        import json as _json
        logger.info(
            f"Anthropic 请求: url={api_url}, "
            f"messages={len(anthropic_messages)}条, "
            f"system_len={len(system_content)}, "
            f"model={model}"
        )

        timeout = httpx.Timeout(self._get_active_config()["timeout"])
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                api_url,
                headers=headers,
                json=payload,
            )
            if resp.status_code != 200:
                logger.error(
                    f"Anthropic 响应 {resp.status_code}: "
                    f"{resp.text[:1000]}"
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
            "raw": data,
        }

    async def _call_openai_compat(
        self,
        messages: list[dict],
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict:
        """OpenAI 兼容协议调用（智谱/硅基流动/DeepSeek/Ollama/华为云）"""
        # 确保 base_url 格式正确
        api_url = base_url.rstrip("/")
        if not api_url.endswith("/chat/completions"):
            api_url += "/chat/completions"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        timeout = httpx.Timeout(self._get_active_config()["timeout"])
        async with httpx.AsyncClient(timeout=timeout) as client:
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

        # 解析 OpenAI 兼容响应
        if "choices" in data and len(data["choices"]) > 0:
            choice = data["choices"][0]
            msg = choice.get("message", {})
            # 支持 content 为 None 的情况（如 function call）
            text = msg.get("content") or ""
            # 支持 deepseek 的 reasoning_content 字段（思考过程）
            if msg.get("reasoning_content"):
                text = text or ""

        if "usage" in data:
            input_tokens = data["usage"].get("prompt_tokens", 0)
            output_tokens = data["usage"].get("completion_tokens", 0)
            # 兼容不同的 token 字段名
            if not input_tokens:
                input_tokens = data["usage"].get("input_tokens", 0)
            if not output_tokens:
                output_tokens = data["usage"].get("output_tokens", 0)

        logger.debug(
            f"OpenAI 调用成功: model={model}, "
            f"input_tokens={input_tokens}, output_tokens={output_tokens}, "
            f"text_len={len(text)}"
        )

        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "raw": data,
        }

    def chat_sync(self, messages: list[dict], **kwargs) -> ChatResponse:
        """同步包装（兼容非异步场景）"""
        try:
            loop = asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, self.chat(messages, **kwargs)).result()
        except RuntimeError:
            return asyncio.run(self.chat(messages, **kwargs))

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
                error=str(e),
            )

    def switch_provider(self, provider_name: str):
        """切换活跃供应商"""
        if provider_name not in self.providers:
            raise ValueError(f"未知供应商: {provider_name}，可选: {list(self.providers.keys())}")
        self.active_provider = provider_name
        logger.info(f"已切换至供应商: {provider_name}")

    def _log_call(self, response: ChatResponse, tag: str = ""):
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
            logger.error(f"记录调用日志失败: {e}")
