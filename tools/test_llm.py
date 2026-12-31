#!/usr/bin/env python
"""Check the active LLM provider. Add --integration for isolated memory checks."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import py_compile
import sqlite3
import sys
from contextlib import closing, nullcontext
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.client import LLMCallError, LLMClient

if TYPE_CHECKING:
    from src.agent.conversation import ConversationAgent
    from src.embedding.model import EmbeddingModel

logger = logging.getLogger(__name__)
EXPECTED_REPLY = "连接成功"


def check_sync(client: LLMClient, messages: list[dict[str, str]], model: str) -> bool:
    """Check that the configured model returns the requested reply."""
    provider = client.active_provider
    try:
        response = client.chat_sync(messages, temperature=0, max_tokens=256, experiment_tag="smoke_sync")
    except LLMCallError as error:
        logger.error("sync provider=%s model=%s success=False error=%s", provider, model, error.reason)
        return False

    success = (response.provider, response.model) == (provider, model) and EXPECTED_REPLY in response.text
    logger.info(
        "sync provider=%s model=%s success=%s chars=%d reasoning_chars=%d total_tokens=%d latency_ms=%.0f",
        response.provider, response.model, success, len(response.text), len(response.reasoning_content),
        response.total_tokens, response.latency_ms,
    )
    return success


async def check_stream(client: LLMClient, messages: list[dict[str, str]], model: str) -> bool:
    """Check streamed text against the terminal event without logging content."""
    provider = client.active_provider
    text_parts = []
    reasoning_count = 0
    done = None
    try:
        async for event in client.chat_stream(messages, temperature=0, max_tokens=256, experiment_tag="smoke_stream"):
            if event["type"] == "token":
                text_parts.append(event["content"])
            elif event["type"] == "reasoning":
                reasoning_count += 1
            elif event["type"] == "done":
                done = event
    except LLMCallError as error:
        logger.error("stream provider=%s model=%s success=False error=%s", provider, model, error.reason)
        return False

    text = "".join(text_parts)
    success = bool(done and done["text"] == text and EXPECTED_REPLY in text)
    usage = done["usage"] if done else {}
    logger.info(
        "stream provider=%s model=%s success=%s chars=%d token_events=%d reasoning_events=%d "
        "total_tokens=%d latency_ms=%.0f",
        provider, model, success, len(text), len(text_parts), reasoning_count,
        usage.get("total_tokens") or 0, done["latency_ms"] if done else 0,
    )
    return success


def check_connectivity(client: LLMClient, db_path: Path) -> bool:
    """Use the active provider and credentials already resolved by LLMClient."""
    provider = client.active_provider
    config = client.providers.get(provider, {})
    model = config.get("model")
    protocol = config.get("protocol", "openai_compatible")
    key_variable = config.get("api_key_env")
    if not model or protocol not in {"openai_compatible", "anthropic"}:
        logger.error("当前供应商配置不完整或协议不受支持")
        return False
    if key_variable and not os.environ.get(key_variable):
        logger.error("当前供应商的凭据未配置")
        return False

    messages = [{"role": "user", "content": f"请只回复这四个字，不加引号或标点：{EXPECTED_REPLY}"}]
    sync_ok = check_sync(client, messages, model)
    tags = ["smoke_sync"]
    stream_ok = True
    if protocol == "openai_compatible":
        stream_ok = asyncio.run(check_stream(client, messages, model))
        tags.append("smoke_stream")
    else:
        logger.info("stream provider=%s model=%s skipped=True protocol=%s", provider, model, protocol)

    with closing(sqlite3.connect(db_path)) as db:
        rows = db.execute("SELECT experiment_tag, total_tokens FROM call_logs ORDER BY id").fetchall()
    logger.info("sqlite successful_rows=%d token_counts=%s", len(rows), [tokens for _, tokens in rows])
    logs_ok = [tag for tag, _ in rows] == tags
    return sync_ok and stream_ok and logs_ok


@dataclass
class IntegrationChecks:
    """Count optional integration checks and report their outcomes."""

    passed: int = 0
    failed: int = 0

    def record(self, name: str, condition: bool) -> None:
        """Record one assertion without including model output or credentials."""
        if condition:
            self.passed += 1
            logger.info("[OK] %s", name)
        else:
            self.failed += 1
            logger.error("[FAIL] %s", name)


def check_dependencies(checks: IntegrationChecks) -> bool:
    """Check the optional workflow's dependencies before importing them."""
    required = (
        "chromadb", "networkx", "httpx", "yaml", "dotenv", "streamlit", "sentence_transformers", "numpy",
    )
    for module in required:
        try:
            import_module(module)
        except ImportError:
            checks.record(f"{module} 已安装", False)
        else:
            checks.record(f"{module} 已安装", True)
    return checks.failed == 0


def check_embedding(embedder: EmbeddingModel, checks: IntegrationChecks) -> None:
    """Retain single, batch, similarity and cache checks for the embedding model."""
    vec = embedder.encode("我想考上211大学的研究生")
    checks.record("单条编码成功", vec.ndim == 1 and vec.size > 0)

    texts = ["考研目标", "编程偏好", "学习计划", "今天天气不错"]
    vecs = embedder.encode(texts)
    checks.record("批量编码成功", vecs.shape[0] == len(texts))

    vec_a = embedder.encode("我想考上211大学的研究生")
    vec_b = embedder.encode("考研目标院校是什么")
    vec_c = embedder.encode("今天天气真好")
    checks.record("相似度计算正常", embedder.similarity(vec_a, vec_b) > embedder.similarity(vec_a, vec_c))
    checks.record("缓存功能正常", embedder.cache_stats["size"] > 0)


async def check_memory(agent: ConversationAgent, checks: IntegrationChecks) -> None:
    """Retain memory write, recall, response and persistence assertions."""
    first = await agent.turn("我叫小明，在准备2027年考研，目标是211大学", use_react=False)
    checks.record("第一轮对话无错误", not first.error)
    checks.record("记忆已写入", len(first.written_memory_ids) > 0)
    checks.record("LLM 有回复", len(first.response) > 10)
    checks.record("Token 用量正常", first.tokens_used > 0)

    second = await agent.turn("我叫什么名字？我的目标是什么？", use_react=False)
    checks.record("第二轮对话无错误", not second.error)
    checks.record("记忆被成功召回", len(second.retrieved_memories) > 0)
    checks.record("回复包含名字", "小明" in second.response)
    checks.record("记忆统计正常", agent.get_memory_stats()["store_counts"].get("episodic", 0) >= 2)


async def check_hybrid(agent: ConversationAgent, checks: IntegrationChecks) -> None:
    """Retain retrieval and score assertions using the temporary store."""
    first_turn = await agent.turn("我想考计算机专业的研究生", use_react=False)
    second_turn = await agent.turn("我英语基础不太好，需要重点复习", use_react=False)
    checks.record("混合检索测试记忆写入成功", all(
        not turn.error and turn.written_memory_ids for turn in (first_turn, second_turn)
    ))
    retriever = agent._get_retriever()
    results = retriever.retrieve("考研目标", final_k=5)
    checks.record("检索返回结果", len(results) > 0)
    if results:
        first = results[0]
        checks.record("综合得分在 [0,1]", 0 <= first.final_score <= 1)
        checks.record("语义相似度 >= 0", first.score_sim >= 0)
    weight_sum = retriever.alpha + retriever.beta + retriever.gamma + retriever.delta + retriever.epsilon
    checks.record("五信号权重和 ≈ 1.0", abs(weight_sum - 1.0) < 0.01)


def check_code_integrity(directory: Path, checks: IntegrationChecks) -> None:
    """Retain the file and compilation checks, emitting bytecode under the temporary directory."""
    python_files = [
        "frontend/app.py", "src/llm/client.py", "src/agent/conversation.py", "src/memory/storage.py",
        "src/memory/graph.py", "src/memory/importance.py", "src/memory/forgetting.py", "src/retrieval/hybrid.py",
        "src/retrieval/bm25.py", "src/embedding/model.py", "src/evaluation/benchmark.py", "src/evaluation/judge.py",
    ]
    other_files = [
        "frontend/neural_graph.html", "config/llm.yaml", "config/memory.yaml", "config/evaluation.yaml",
        "tools/test_llm.py", "tools/run_evaluation.py", "tests/test_all.py",
    ]
    for name in python_files + other_files:
        checks.record(f"文件存在 {name}", (PROJECT_ROOT / name).is_file())
    for name in python_files:
        try:
            py_compile.compile(
                str(PROJECT_ROOT / name), cfile=str(directory / (name.replace("/", "-") + ".pyc")), doraise=True,
            )
        except (OSError, py_compile.PyCompileError):
            checks.record(f"语法正确 {name}", False)
        else:
            checks.record(f"语法正确 {name}", True)


def run_integration(client: LLMClient, directory: Path) -> bool:
    """Run the original integration assertions against an isolated agent."""
    checks = IntegrationChecks()
    if check_dependencies(checks):
        from src.agent.conversation import ConversationAgent
        from src.embedding.model import EmbeddingModel
        from src.memory.storage import MemoryStore

        class IsolatedAgent(ConversationAgent):
            """Keep persisted graph and working memory in the temporary directory."""

            def _get_data_dir(self) -> Path:
                """Return the root for this integration run."""
                return directory

        try:
            store = MemoryStore(persist_dir=str(directory / "chroma"))
            client_scope = closing(store.client) if hasattr(store.client, "close") else nullcontext()
            with client_scope:
                agent = IsolatedAgent(llm_config_path=client.config_path)
                agent._llm_client = client
                agent._store = store
                embedder = EmbeddingModel()
                agent._embedder = embedder
                checks.record("EmbeddingModel 实例创建成功", True)
                check_embedding(embedder, checks)
                asyncio.run(check_memory(agent, checks))
                asyncio.run(check_hybrid(agent, checks))
        except Exception as error:
            checks.record(f"集成检查发生异常 ({type(error).__name__})", False)
    check_code_integrity(directory, checks)
    logger.info("integration passed=%d failed=%d", checks.passed, checks.failed)
    return checks.failed == 0


def main(argv: list[str] | None = None) -> int:
    """Run connectivity by default, with an explicit opt-in for model and memory tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integration", action="store_true", help="追加本地嵌入和隔离记忆集成检查")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with TemporaryDirectory(prefix="longmem-llm-check-") as temporary:
        directory = Path(temporary)
        db_path = directory / "call_logs.db"
        client = LLMClient(db_path=db_path)
        if not check_connectivity(client, db_path):
            return 1
        if args.integration:
            logging.getLogger("src").setLevel(logging.CRITICAL)
            if not run_integration(client, directory):
                return 1
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
