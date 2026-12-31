"""
模块 G: 对话 Agent 主控 — 单轮闭环编排 + ReAct 工具推理

核心流程（每轮对话）：
  用户消息 → 混合检索 → ReAct 推理循环（工具调用） → 回复
  → 异步写入管线

新增功能：
  - ReAct 推理：Agent 可自主调用工具（计算器、搜索、天气、记忆查询等）
  - 工具系统：可扩展的工具注册中心
  - 推理追踪：每步推理过程可记录和展示

设计原则：
  - 单轮闭环：每次调用独立处理一轮对话
  - 异步写入：回复先返回给用户，记忆写入在后台执行
  - 提示词模板化：记忆区段有独立的 token 预算控制
  - 可降级：没有工具时行为与之前完全一致
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from threading import RLock
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .session_store import DEFAULT_DATA_DIR, atomic_json, utc_now
from ..memory.storage import MemoryEntry, MemoryStore
from ..retrieval.hybrid import RetrievalResult

logger = logging.getLogger(__name__)


# ============================================================
# 提示词模板
# ============================================================

SYSTEM_PROMPT = """你是一个具有长期记忆和工具调用能力的 AI 助手——LongMem Agent。你能够记住用户在之前的对话中分享过的信息、偏好和目标，并能够使用工具来获取信息、执行计算。

你的回答应该：
1. 基于用户提供的上下文信息和你的长期记忆来回答问题
2. 如果记忆中有相关信息，自然地融入回答中，不要刻意提及"根据我的记忆"
3. 如果记忆中没有相关信息，就基于你的知识正常回答
4. 保持友好、专业、有帮助的态度
5. 当用户需要计算、搜索、查天气等时，使用相应的工具"""


MEMORY_CONTEXT_TEMPLATE = """【用户的长期记忆】（以下是你从之前的对话中积累的记忆，请参考这些信息来回答用户的问题）

{memory_context}

【以上是记忆信息结束】"""


USER_TURN_TEMPLATE = """{user_message}"""


@dataclass
class AgentTurnResult:
    """单轮对话结果"""
    response: str = ""
    retrieved_memories: list = field(default_factory=list)   # RetrievalResult 列表
    written_memory_ids: list = field(default_factory=list)   # 本次写入的记忆 ID
    tokens_used: int = 0
    latency_ms: float = 0.0
    error: str = ""
    tool_calls: list = field(default_factory=list)           # 工具调用记录
    reasoning_trace: str = ""                                 # ReAct 推理过程
    contradictions: list[str] = field(default_factory=list)
    deduplicated: bool = False
    write_pending: bool = False


@dataclass
class MemoryWrite:
    """Result of a completed memory write."""
    written_ids: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    deduplicated: bool = False


class ConversationAgent:
    """
    对话 Agent — 记忆系统的主入口

    用法:
        agent = ConversationAgent()
        result = await agent.turn("我叫小明，在准备2027年考研")
        print(result.response)
        
        result2 = await agent.turn("我的目标院校是什么？")
        print(result2.response)  # 应该能回忆起"211大学"
    """

    def __init__(
        self,
        llm_config_path: str = "",
        memory_config_path: str = "",
        *,
        data_dir: str | Path | None = None,
        store: MemoryStore | None = None,
        embedder: Any = None,
        llm_client: Any = None,
    ) -> None:
        # 延迟加载所有组件
        self._llm_client = llm_client
        self._store = store
        self._embedder = embedder
        self._data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.memory_lock = RLock()
        self._session_history: dict[str, list[dict[str, str]]] = {}
        self._pending_tasks: dict[asyncio.Task[MemoryWrite], str] = {}
        self._write_failures = 0
        self._retriever = None
        self._graph = None
        self._scorer = None
        self._forgetter = None

        # 解析配置文件路径（支持相对路径 → 基于项目根目录的绝对路径）
        project_root = Path(__file__).parent.parent.parent  # src/agent/ → 项目根
        if not llm_config_path:
            llm_config_path = str(project_root / "config" / "llm.yaml")
        elif not Path(llm_config_path).is_absolute():
            llm_config_path = str(project_root / llm_config_path)
        if not memory_config_path:
            memory_config_path = str(project_root / "config" / "memory.yaml")
        elif not Path(memory_config_path).is_absolute():
            memory_config_path = str(project_root / memory_config_path)

        self.llm_config_path = llm_config_path
        self.memory_config_path = memory_config_path

        # 工作记忆（内存中的最近 N 轮对话）
        self._working_memory: list[dict] = []
        self._working_max_turns = 10

        # ReAct 引擎（延迟初始化）
        self._react_engine = None
        self._tools = None

        # 配置
        import yaml
        with open(memory_config_path, "r", encoding="utf-8") as f:
            mcfg = yaml.safe_load(f)
        self._memory_config = mcfg
        self.memory_token_budget = mcfg.get("storage", {}).get(
            "working_memory_token_budget", 4000
        )
        self.working_max_turns = mcfg.get("storage", {}).get(
            "working_memory_max_turns", 10
        )

    # ----------------------------------------------------------
    # 组件懒加载与绑定
    # ----------------------------------------------------------

    def _get_llm(self):
        if self._llm_client is None:
            from ..llm.client import LLMClient
            self._llm_client = LLMClient(self.llm_config_path, db_path=self._get_data_dir() / "call_logs.db")
        return self._llm_client

    def _get_store(self):
        if self._store is None:
            from ..memory.storage import MemoryStore
            self._store = MemoryStore(str(self._get_data_dir() / "chroma"))
        return self._store

    def _get_embedder(self):
        if self._embedder is None:
            from ..embedding.model import EmbeddingModel
            self._embedder = EmbeddingModel()
        return self._embedder

    def _get_retriever(self):
        if self._retriever is None:
            from ..retrieval.hybrid import HybridRetriever
            self._retriever = HybridRetriever(self.memory_config_path)
            # 注入依赖
            self._retriever.bind_components(
                store=self._get_store(),
                embedder=self._get_embedder(),
                graph=self._get_graph(),
                forgetting=self._get_forgetter(),
            )
        return self._retriever

    def _get_graph(self):
        if self._graph is None:
            from ..memory.graph import MemoryGraph
            self._graph = MemoryGraph()
            # 尝试从持久化文件加载
            self._load_graph()
        return self._graph

    def _get_scorer(self):
        if self._scorer is None:
            from ..memory.importance import ImportanceScorer
            self._scorer = ImportanceScorer()
        return self._scorer

    def _get_forgetter(self):
        if self._forgetter is None:
            from ..memory.forgetting import ForgettingMechanism
            config = self._memory_config.get("forgetting", {})
            self._forgetter = ForgettingMechanism(**{
                key: config[key] for key in ("tau_days", "recall_boost_factor", "archive_threshold") if key in config
            })
        return self._forgetter

    def _get_react_engine(self, conversation_id: str = "") -> Any:
        """Bind the tool registry to the current conversation's visible memories."""
        from .react import ReActEngine
        from .tools import create_default_registry

        if conversation_id:
            agent = self

            class ScopedRetriever:
                def retrieve(self, query: str, **kwargs: Any) -> list[RetrievalResult]:
                    with agent.memory_lock:
                        return agent._visible_results(query, conversation_id, **kwargs)

            retriever = ScopedRetriever()
        else:
            if self._react_engine is not None:
                return self._react_engine
            retriever = self._get_retriever()
        registry = create_default_registry(retriever, reminder_path=self._get_data_dir() / "reminders.json")
        engine = ReActEngine(llm_client=self._get_llm(), tool_registry=registry, max_steps=6)
        if not conversation_id:
            self._tools, self._react_engine = registry, engine
        return engine

    def _visible_results(
        self, query: str, conversation_id: str, *, final_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Exclude memories owned by a different named conversation."""
        retriever = self._get_retriever()
        count = final_k or retriever.final_k
        hits = retriever.retrieve(query, final_k=max(count, retriever.top_k * 3) if conversation_id else count)
        if not conversation_id:
            return hits
        visible = []
        for hit in hits:
            entry = self._get_store().get(hit.memory_id)
            if entry is not None and self._visible_entry(entry, conversation_id):
                visible.append(hit)
        return visible[:count]

    @staticmethod
    def _visible_entry(entry: MemoryEntry, conversation_id: str) -> bool:
        """Recognize entries available to this conversation and shared entries."""
        owners = {tag for tag in entry.tags if tag.startswith("conv:")}
        return not conversation_id or not owners or f"conv:{conversation_id}" in owners

    def _reinforce(self, entry: MemoryEntry) -> MemoryEntry | None:
        """Persist a single recall and stability update."""
        count = entry.recall_count + 1
        return self._get_store().update_metadata(
            entry.id, recall_count=count, stability=self._get_forgetter().apply_recall_boost(entry.stability, count),
            last_recalled=utc_now(), retrievability=1.0,
        )

    def _retrieve_and_reinforce(self, message: str, conversation_id: str) -> tuple[list, list[dict]]:
        """Make retrieval and unique recall updates consistent with concurrent mutations."""
        with self.memory_lock:
            store = self._get_store()
            hits = list({hit.memory_id: hit for hit in self._visible_results(message, conversation_id)}.values())
            payload = []
            for hit in hits:
                entry = store.get(hit.memory_id)
                if entry is not None and entry.status == "active":
                    self._reinforce(entry)
                # Values describe the evidence used during ranking, before the recall update.
                payload.append({
                    "id": hit.memory_id, "content": hit.content, "layer": hit.layer,
                    "score": hit.final_score, "sim": hit.score_sim, "recency": hit.score_recency,
                    "imp": hit.score_importance, "act": hit.score_graph_act, "bm25": hit.score_bm25,
                    "graph_hops": hit.graph_hops, "days_since_recall": hit.days_since_recall,
                    "retrievability": hit.retrievability,
                })
            return hits, payload

    def _read_history(self, conversation_id: str, history: list[dict] | None) -> list[dict]:
        """Use an injected persisted history, or the caller's isolated legacy history."""
        if history is None:
            history = self._session_history.get(conversation_id, []) if conversation_id else self._working_memory
        return list(history[-self.working_max_turns * 2:])

    def _remember_turn(
        self, message: str, answer: str, conversation_id: str, injected_history: list[dict] | None,
    ) -> None:
        """Update local history only when the caller does not own session persistence."""
        if injected_history is not None:
            return
        history = self._session_history.setdefault(conversation_id, []) if conversation_id else self._working_memory
        history.extend([
            {"role": "user", "content": message, "timestamp": utc_now()},
            {"role": "assistant", "content": answer, "timestamp": utc_now()},
        ])
        del history[:-self.working_max_turns * 2]

    async def _react_answer(
        self, message: str, hits: list[RetrievalResult], history: list[dict], conversation_id: str,
    ) -> tuple[str, int, list[dict], str]:
        """Run tools with scoped memory and the active conversation session."""
        def bind_engine() -> Any:
            with self.memory_lock:
                return self._get_react_engine(conversation_id)

        engine = await asyncio.to_thread(bind_engine)
        context = self._memory_context(hits)
        result = await engine.run(message, memory_context=context, conversation_history=history,
                                  session_id=conversation_id or None)
        if not result.success or not result.final_answer.strip():
            raise RuntimeError("react_request_failed")
        calls = [{
            "step": i, "action": step.action, "input": step.action_input, "result": step.observation[:100],
        } for i, step in enumerate(result.steps) if step.action]
        return result.final_answer, result.tokens_used, calls, engine.format_trace(result)

    def _schedule_write(
        self, message: str, answer: str, conversation_id: str, recalled_ids: set[str],
    ) -> asyncio.Task[MemoryWrite]:
        """Give a write Agent ownership independently of the request lifetime."""
        task = asyncio.create_task(asyncio.to_thread(self._persist_turn, message, answer, conversation_id, recalled_ids))
        self._pending_tasks[task] = conversation_id

        def finish(completed: asyncio.Task[MemoryWrite]) -> None:
            self._pending_tasks.pop(completed, None)
            if completed.cancelled() or completed.exception() is not None:
                self._write_failures += 1
                logger.warning("记忆写入任务未完成")

        task.add_done_callback(finish)
        return task

    async def flush_pending_writes(self, conversation_id: str | None = None) -> dict[str, int]:
        """Wait for owned writes, optionally limited to one conversation."""
        while tasks := [task for task, owner in self._pending_tasks.items()
                        if conversation_id is None or owner == conversation_id]:
            await asyncio.gather(*(asyncio.shield(task) for task in tasks), return_exceptions=True)
        return {"failures": self._write_failures}

    async def turn(
        self, user_message: str, conversation_id: str = "", use_react: bool | None = None,
        async_write: bool = False, history: list[dict] | None = None, **kwargs: Any,
    ) -> AgentTurnResult:
        """Complete a turn, reporting a scheduled write separately from persisted IDs."""
        start = time.monotonic()
        try:
            saved_history = self._read_history(conversation_id, history)
            hits, retrieval = await asyncio.to_thread(self._retrieve_and_reinforce, user_message, conversation_id)
            tool_calls, trace = [], ""
            should_use_tools = self._needs_tool_call(user_message) if use_react is None else use_react
            if should_use_tools:
                answer, tokens, tool_calls, trace = await self._react_answer(
                    user_message, hits, saved_history, conversation_id,
                )
            else:
                llm = await asyncio.to_thread(self._get_llm)
                if conversation_id:
                    kwargs["session_id"] = conversation_id
                response = await llm.chat(self._build_prompt(user_message, hits, saved_history), **kwargs)
                answer, tokens = response.text, response.total_tokens
            if not answer.strip():
                raise RuntimeError("empty_model_response")
            task = self._schedule_write(user_message, answer, conversation_id, {hit.memory_id for hit in hits})
            written = MemoryWrite() if async_write else await asyncio.shield(task)
            self._remember_turn(user_message, answer, conversation_id, history)
            return AgentTurnResult(
                response=answer, retrieved_memories=retrieval, written_memory_ids=written.written_ids,
                tokens_used=tokens, latency_ms=(time.monotonic() - start) * 1000,
                tool_calls=tool_calls, reasoning_trace=trace, contradictions=written.contradictions,
                deduplicated=written.deduplicated, write_pending=async_write,
            )
        except Exception as error:
            logger.warning("对话处理失败 (%s)", type(error).__name__)
            return AgentTurnResult(error="chat_failed", response="对话处理失败")

    async def turn_stream(
        self, user_message: str, conversation_id: str = "", use_react: bool | None = None,
        async_write: bool = False, history: list[dict] | None = None, **kwargs: Any,
    ) -> AsyncIterator[dict]:
        """Emit retrieval, response events, confirmed memory writes and terminal metadata."""
        start = time.monotonic()
        saved_history = self._read_history(conversation_id, history)
        hits, retrieval = await asyncio.to_thread(self._retrieve_and_reinforce, user_message, conversation_id)
        yield {"type": "retrieval", "memories": retrieval}
        tool_calls, trace = [], ""
        should_use_tools = self._needs_tool_call(user_message) if use_react is None else use_react
        if should_use_tools:
            answer, tokens, tool_calls, trace = await self._react_answer(
                user_message, hits, saved_history, conversation_id,
            )
            yield {"type": "trace", "reasoning_trace": trace, "tool_calls": tool_calls}
            yield {"type": "token", "content": answer}
        else:
            llm = await asyncio.to_thread(self._get_llm)
            if conversation_id:
                kwargs["session_id"] = conversation_id
            terminal = None
            async with aclosing(llm.chat_stream(self._build_prompt(user_message, hits, saved_history), **kwargs)) as events:
                async for event in events:
                    if event["type"] == "done":
                        terminal = event
                    elif event["type"] in {"token", "reasoning"}:
                        yield event
            if terminal is None or not terminal["text"].strip():
                raise RuntimeError("incomplete_model_stream")
            answer = terminal["text"]
            usage = terminal.get("usage") or {}
            tokens = usage.get("total_tokens")
            if tokens is None:
                tokens = ((usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                          + (usage.get("completion_tokens") or usage.get("output_tokens") or 0))

        # Both modes wait here because this event certifies that the write finished.
        written = await asyncio.shield(self._schedule_write(
            user_message, answer, conversation_id, {hit.memory_id for hit in hits},
        ))
        yield {"type": "memory_written", "written_ids": written.written_ids,
               "contradictions": written.contradictions, "deduplicated": written.deduplicated}
        self._remember_turn(user_message, answer, conversation_id, history)
        yield {"type": "done", "response": answer, "tokens_used": tokens,
               "latency_ms": (time.monotonic() - start) * 1000, "tool_calls": tool_calls, "reasoning_trace": trace}

    def turn_sync(self, user_message: str, **kwargs) -> AgentTurnResult:
        """同步包装（兼容非异步场景，如 Streamlit）

        使用独立事件循环，避免与 Streamlit 的 Tornado 事件循环冲突。
        每次调用创建新的事件循环，确保线程安全。
        """
        import concurrent.futures

        def _run():
            """在独立线程中创建新事件循环并运行异步任务"""
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                result = new_loop.run_until_complete(self.turn(user_message, **kwargs))
                new_loop.run_until_complete(self.flush_pending_writes())
                return result
            finally:
                new_loop.close()

        # 总是在独立线程中运行，避免事件循环嵌套冲突
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_run)
            return future.result()

    # ----------------------------------------------------------
    # 内部方法
    # ----------------------------------------------------------

    def _needs_tool_call(self, message: str) -> bool:
        """Recognize explicit tool intent rather than generic long messages."""
        if re.search(r"\d\s*[+\-*/×÷^=]\s*\d", message):
            return True
        return bool(re.search(
            r"(?:搜索|搜一下|联网查|查天气|天气怎么样|天气预报|气温多少|提醒我|设置提醒|"
            r"查询记忆|搜索记忆|你还记得|我(?:之前|以前)?说过|(?:请|帮我)计算|^计算|^求(?:和|值))",
            message.strip(),
        ))

    def _memory_context(self, retrieved: list[RetrievalResult]) -> str:
        """Build one bounded context for both direct chat and ReAct."""
        lines = []
        estimate = 0
        for item in retrieved:
            estimate += len(item.content) * 0.5 + 20
            if estimate > self.memory_token_budget:
                break
            lines.append(f"- [{item.layer}] {item.content} (相关性:{item.final_score:.2f})")
        return "\n".join(lines)

    def _build_prompt(self, user_message: str, retrieved: list[RetrievalResult], history: list[dict]) -> list[dict]:
        """Combine system prompt, scoped memory, history, and the new message."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if context := self._memory_context(retrieved):
            messages.append({"role": "system", "content": MEMORY_CONTEXT_TEMPLATE.format(memory_context=context)})
        messages.extend({"role": turn["role"], "content": turn["content"]} for turn in history)
        messages.append({"role": "user", "content": user_message})
        return messages

    def _encode(self, content: str) -> list[float]:
        """Normalize the embedder output to a flat vector for persistence."""
        return np.asarray(self._get_embedder().encode(content), dtype=float).reshape(-1).tolist()

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        """Compare only valid vectors of the same dimension."""
        if not left or len(left) != len(right):
            return 0.0
        a, b = np.asarray(left), np.asarray(right)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / norm) if np.isfinite(norm) and norm > 0 else 0.0

    @staticmethod
    def _graph_metadata(entry: MemoryEntry) -> dict[str, Any]:
        """Describe an actual persisted memory for a graph node."""
        return {
            "content": entry.content, "layer": entry.layer, "importance": entry.importance,
            "status": entry.status, "tags": list(entry.tags),
            "conversation_id": next((tag[5:] for tag in entry.tags if tag.startswith("conv:")), ""),
        }
    def _checkpoints(self, entry: MemoryEntry) -> None:
        """Apply the current stored metadata to the in-memory index and graph."""
        self._get_graph().G.add_node(entry.id, **self._graph_metadata(entry))
        index = self._get_retriever()._bm25
        if entry.status == "active":
            index.add_document(entry.id, entry.content)
        else:
            index.remove_document(entry.id)

    def _related(self, entry: MemoryEntry, candidates: list[MemoryEntry], *, graph: Any = None) -> None:
        """Link to the most similar active memories up to the configured limit."""
        graph = self._get_graph() if graph is None else graph
        config = self._memory_config.get("graph", {})
        if not config.get("auto_link_on_store", True):
            return
        limit = config.get("max_links_per_node", 8)
        threshold = config.get("link_similarity_threshold", 0.75)
        scores = sorted(((self._cosine(entry.embedding, e.embedding), e.id) for e in candidates
                         if e.id != entry.id), key=lambda pair: (-pair[0], pair[1]))
        for score, memory_id in scores[:limit]:
            if score >= threshold:
                relation = graph.G.get_edge_data(entry.id, memory_id, {}).get("relation")
                if relation in (None, graph.EDGE_RELATED):
                    graph.add_link(entry.id, memory_id, graph.EDGE_RELATED, weight=min(score, 1.0))

    def _persist_turn(
        self, user_message: str, answer: str, conversation_id: str, recalled_ids: set[str],
    ) -> MemoryWrite:
        """Perform blocking embedding and storage operations in the write worker."""
        with self.memory_lock:
            store, graph, forgetter = self._get_store(), self._get_graph(), self._get_forgetter()
            embedding = self._encode(user_message)
            candidates = [entry for entry in store.get_all_active() if self._visible_entry(entry, conversation_id)]
            similar = [entry for entry in candidates if self._cosine(embedding, entry.embedding) >= 0.55]
            # An opposite statement can share a vector with its positive version.
            contradictions = forgetter.detect_contradiction(user_message, [e for e in similar if e.content != user_message])
            duplicates = forgetter.compute_redundancy(
                embedding, [e for e in similar if e.layer == "episodic" and "assistant_response" not in e.tags
                            and e.id not in contradictions], threshold=0.92,
            )
            tags = [f"conv:{conversation_id}"] if conversation_id else []
            duplicate = next((entry for entry in similar if entry.id in duplicates), None)
            if duplicate:
                saved = duplicate if duplicate.id in recalled_ids else self._reinforce(duplicate)
                if saved is None:
                    raise RuntimeError("memory_disappeared")
                self._checkpoints(saved)
                entry = saved
            else:
                entry = MemoryEntry(content=user_message, embedding=embedding, tags=["user_input", *tags],
                                    importance=self._get_scorer().score(user_message))
                store.add(entry)
                self._checkpoints(entry)
                self._related(entry, similar)
            for target in contradictions:
                if target != entry.id:
                    graph.add_link(entry.id, target, graph.EDGE_CONTRADICTS)
            written = [entry.id]
            if len(answer) > 20:
                content = answer[:500]
                reply = MemoryEntry(content=content, embedding=self._encode(content),
                                    importance=min(self._get_scorer().score(content), 6),
                                    tags=["assistant_response", *tags])
                store.add(reply)
                self._checkpoints(reply)
                graph.add_link(entry.id, reply.id, graph.EDGE_ELABORATES)
                written.append(reply.id)
            self._save_graph()
            return MemoryWrite(written, contradictions, duplicate is not None)

    def create_memory(
        self, content: str, *, importance: float | None = None, tags: list[str] | None = None,
        layer: str = "episodic", conversation_id: str = "",
    ) -> MemoryEntry:
        """Encode, persist, index and link a manually created memory."""
        with self.memory_lock:
            owned_tags = list(tags or [])
            if conversation_id:
                owned_tags.append(f"conv:{conversation_id}")
            entry = MemoryEntry(content=content, embedding=self._encode(content), layer=layer,
                                tags=list(dict.fromkeys(owned_tags)), importance=(
                                    importance if importance is not None else self._get_scorer().score(content)
                                ))
            store = self._get_store()
            candidates = [item for item in store.get_all_active() if self._visible_entry(item, conversation_id)]
            store.add(entry)
            self._checkpoints(entry)
            self._related(entry, candidates)
            self._save_graph()
            return entry

    def update_memory(self, memory_id: str, **changes: Any) -> MemoryEntry | None:
        """Update editable metadata or regenerate an edited document's vector."""
        with self.memory_lock:
            store = self._get_store()
            current = store.get(memory_id)
            if current is None:
                return None
            if "content" in changes and changes["content"] != current.content:
                changes["embedding"] = self._encode(changes["content"])
            if "tags" in changes:
                owners = [tag for tag in current.tags if tag.startswith("conv:")]
                changes["tags"] = list(dict.fromkeys([*changes["tags"], *owners]))
            updated = store.update_metadata(memory_id, **changes)
            self._checkpoints(updated)
            self._save_graph()
            return updated

    def delete_memory(self, memory_id: str, hard: bool = False) -> bool:
        """Archive or remove a memory and reconcile graph and BM25 state."""
        with self.memory_lock:
            store = self._get_store()
            if hard:
                if not store.delete(memory_id):
                    return False
                self._get_graph().remove_node(memory_id)
                self._get_retriever()._bm25.remove_document(memory_id)
            else:
                entry = store.archive(memory_id)
                if entry is None:
                    return False
                self._checkpoints(entry)
            self._save_graph()
            return True

    def restore_memory(self, memory_id: str) -> MemoryEntry | None:
        """Restore an archived memory and publish its live signals."""
        with self.memory_lock:
            entry = self._get_store().restore_from_archive(memory_id)
            if entry is not None:
                self._checkpoints(entry)
                self._save_graph()
            return entry

    def run_archive_scan(self, threshold: float | None = None) -> dict:
        """Archive active episodic entries below the current forgetting threshold."""
        with self.memory_lock:
            forgetter, store = self._get_forgetter(), self._get_store()
            value = forgetter.archive_threshold if threshold is None else threshold
            entries = store.get_all_active(layer="episodic")
            ids = []
            for entry in entries:
                retain = forgetter.compute_retrievability(forgetter.days_since(entry.last_recalled), entry.stability)
                if forgetter.should_archive(retain, value):
                    archived = store.update_metadata(entry.id, status="archived", retrievability=retain)
                    if archived is not None:
                        self._checkpoints(archived)
                        ids.append(entry.id)
            if ids:
                self._save_graph()
            return {"scanned": len(entries), "archived": len(ids), "archived_ids": ids, "threshold": value}

    def _distillation_clusters(self, min_age_days: float) -> list[list[MemoryEntry]]:
        """Group active aged source entries by conversation and topic similarity."""
        with self.memory_lock:
            groups: list[list[MemoryEntry]] = []
            store = self._get_store()
            used = {link["target_id"] for entry in store.get_all_active("semantic") if "distilled" in entry.tags
                    for link in entry.links if "target_id" in link}
            entries = sorted(store.get_all_active("episodic"), key=lambda entry: (entry.timestamp, entry.id))
            for entry in entries:
                if entry.id in used or self._get_forgetter().days_since(entry.timestamp) < min_age_days:
                    continue
                owners = {tag for tag in entry.tags if tag.startswith("conv:")}
                cluster = next((group for group in groups
                                if owners == {tag for tag in group[0].tags if tag.startswith("conv:")}
                                and self._cosine(entry.embedding, group[0].embedding) >= 0.55), None)
                if cluster is None:
                    groups.append([entry])
                else:
                    cluster.append(entry)
            return groups

    def _save_distillation(self, sources: list[MemoryEntry], memories: list[MemoryEntry]) -> list[dict]:
        """Persist searchable summaries and their source edges."""
        with self.memory_lock:
            store, graph = self._get_store(), self._get_graph()
            source_ids = {source.id for source in sources}
            used = {link.get("target_id") for entry in store.get_all_active("semantic") if "distilled" in entry.tags
                    for link in entry.links}
            if source_ids & used or any(
                (item := store.get(source.id)) is None or item.status != "active" or item.content != source.content
                for source in sources
            ):
                return []
            owners = [tag for tag in sources[0].tags if tag.startswith("conv:")]
            saved = []
            for entry in memories:
                entry.embedding = self._encode(entry.content)
                entry.tags = list(dict.fromkeys([*entry.tags, *owners]))
                entry.links = [{"target_id": source.id, "relation": graph.EDGE_ELABORATES} for source in sources]
                store.add(entry)
                self._checkpoints(entry)
                for source in sources:
                    graph.add_link(entry.id, source.id, graph.EDGE_ELABORATES)
                saved.append({"id": entry.id, "content": entry.content, "tags": entry.tags,
                              "source_ids": [source.id for source in sources]})
            if saved:
                self._save_graph()
            return saved

    async def run_distillation(self, min_age_days: float = 30.0, min_cluster_size: int = 5) -> dict:
        """Run LLM summarization for eligible clusters and return successfully persisted entries."""
        clusters = await asyncio.to_thread(self._distillation_clusters, min_age_days)
        eligible = [group for group in clusters if len(group) >= min_cluster_size]
        memories = []
        for group in eligible:
            owner = next((tag[5:] for tag in group[0].tags if tag.startswith("conv:")), None)
            llm = await asyncio.to_thread(self._get_llm)
            summaries = await self._get_forgetter().distill_memories(
                group, llm, min_age_days, min_cluster_size, session_id=owner,
            )
            memories.extend(await asyncio.to_thread(self._save_distillation, group, summaries))
        return {"candidates": sum(map(len, clusters)), "clusters": len(eligible),
                "written": len(memories), "memories": memories}

    def get_memory_stats(self) -> dict:
        """获取记忆系统统计信息"""
        store = self._get_store()
        graph = self._get_graph()
        return {
            "store_counts": store.count_by_layer(),
            "graph_stats": graph.get_graph_stats(),
            "working_memory_turns": len(self._working_memory) // 2,
        }

    def clear_conversation(self):
        """清空当前对话历史（不清除持久化记忆）"""
        self._working_memory = []
        logger.info("对话历史已清空")

    def clear_all_memories(self):
        """清空所有持久化记忆（谨慎使用）"""
        try:
            store = self._get_store()
            # 清空所有集合
            for coll_name, coll in store.collections.items():
                try:
                    all_ids = coll.get()["ids"]
                    if all_ids:
                        coll.delete(ids=all_ids)
                except Exception:
                    pass
            # 清空图谱
            graph = self._get_graph()
            graph.G.clear()
            self._save_graph()
            # 清空工作记忆
            self._working_memory = []
            # 清空 BM25 索引
            retriever = self._get_retriever()
            from ..retrieval.bm25 import BM25Scorer
            retriever._bm25 = BM25Scorer()
            logger.info("所有记忆已清空")
        except Exception as e:
            logger.error(f"清空记忆失败: {e}")

    def delete_conversation_memories(self, conv_id: str) -> int:
        """Delete only entries owned by this conversation, including archived entries."""
        if not conv_id:
            return 0
        with self.memory_lock:
            store = self._get_store()
            tag = f"conv:{conv_id}"
            entries = [entry for entry in [*store.get_all_active(), *store.get_archived()]
                       if {value for value in entry.tags if value.startswith("conv:")} == {tag}]
            for entry in entries:
                store.delete(entry.id)
                self._get_graph().remove_node(entry.id)
                self._get_retriever()._bm25.remove_document(entry.id)
            if entries:
                self._save_graph()
            self._session_history.pop(conv_id, None)
            return len(entries)

    # ----------------------------------------------------------
    # 持久化方法
    # ----------------------------------------------------------

    def export_memories(self, filepath: str = "", layer=None) -> str:
        """导出记忆为 JSON 文件"""
        store = self._get_store()
        if not filepath:
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = str(self._get_data_dir() / f"memories_export_{ts}.json")
        store.export_to_json(filepath, layer=layer)
        logger.info(f"已导出到 {filepath}")
        return filepath

    def import_memories(self, filepath: str) -> int:
        """从 JSON 文件导入记忆"""
        store = self._get_store()
        count = store.import_from_json(filepath)
        graph = self._get_graph()
        all_entries = store.get_all_active()
        for entry in all_entries[-count:]:
            graph.add_node(entry.id, {"content": entry.content[:40]})
        self._save_graph()
        logger.info(f"已导入 {count} 条记忆")
        return count

    def _get_data_dir(self) -> Path:
        """Return this Agent's injectable persistence root."""
        self._data_dir.mkdir(parents=True, exist_ok=True)
        return self._data_dir

    def _save_graph(self) -> None:
        """Write the graph without exposing a partially written JSON file."""
        atomic_json(self._get_data_dir() / "memory_graph.json", self._get_graph().export_to_json())

    def _load_graph(self) -> None:
        """从JSON文件加载记忆图谱"""
        try:
            from ..memory.graph import MemoryGraph
            data_dir = self._get_data_dir()
            filepath = data_dir / "memory_graph.json"
            if filepath.exists():
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._graph = MemoryGraph.from_json(data)
                logger.info(f"图谱已加载: {self._graph.G.number_of_nodes()} 节点, {self._graph.G.number_of_edges()} 边")
        except Exception as e:
            logger.warning(f"图谱加载失败，使用空图谱: {e}")

    def _save_working_memory(self) -> None:
        """将工作记忆持久化到JSON文件"""
        try:
            data_dir = self._get_data_dir()
            filepath = data_dir / "working_memory.json"
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(self._working_memory, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"工作记忆保存失败: {e}")

    def _load_working_memory(self) -> None:
        """从JSON文件加载工作记忆"""
        try:
            data_dir = self._get_data_dir()
            filepath = data_dir / "working_memory.json"
            if filepath.exists():
                with open(filepath, "r", encoding="utf-8") as f:
                    self._working_memory = json.load(f)
                logger.info(f"工作记忆已加载: {len(self._working_memory)} 条")
        except Exception as e:
            logger.warning(f"工作记忆加载失败: {e}")

    def rebuild_graph_from_store(self) -> int:
        """Rebuild similarity edges and preserve explicit relations between existing IDs."""
        from ..memory.graph import MemoryGraph

        with self.memory_lock:
            store, graph = self._get_store(), self._get_graph()
            active = store.get_all_active()
            entries = {entry.id: entry for entry in [*store.get_archived(), *active]}
            rebuilt = MemoryGraph()
            for entry in entries.values():
                rebuilt.add_node(entry.id, self._graph_metadata(entry))
            for source, target, edge in graph.G.edges(data=True):
                if source in entries and target in entries and edge.get("relation") != graph.EDGE_RELATED:
                    rebuilt.add_link(source, target, edge.get("relation"), edge.get("weight", 1.0))
            for entry in entries.values():
                for link in entry.links:
                    target = link.get("target_id")
                    relation = link.get("relation")
                    if target in entries and relation in graph.VALID_EDGE_TYPES:
                        rebuilt.add_link(entry.id, target, relation)
            for entry in active:
                self._related(entry, [item for item in active if self._visible_entry(
                    item, next((tag[5:] for tag in entry.tags if tag.startswith("conv:")), ""),
                )], graph=rebuilt)
            atomic_json(self._get_data_dir() / "memory_graph.json", rebuilt.export_to_json())
            graph.G = rebuilt.G
            return len(entries)
