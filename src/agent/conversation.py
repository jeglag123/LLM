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
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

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
    ):
        # 延迟加载所有组件
        self._llm_client = None
        self._store = None
        self._embedder = None
        self._retriever = None
        self._graph = None
        self._scorer = None
        self._forgetter = None

        # 解析配置文件路径（支持相对路径 → 基于项目根目录的绝对路径）
        from pathlib import Path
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
            self._llm_client = LLMClient(self.llm_config_path)
        return self._llm_client

    def _get_store(self):
        if self._store is None:
            from ..memory.storage import MemoryStore
            self._store = MemoryStore()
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
            self._forgetter = ForgettingMechanism()
        return self._forgetter

    def _get_react_engine(self):
        """延迟初始化 ReAct 引擎"""
        if self._react_engine is None:
            from .react import ReActEngine
            from .tools import create_default_registry, MemoryQueryTool, ReminderTool

            # 创建工具注册中心（绑定记忆检索器）
            retriever = self._get_retriever()
            registry = create_default_registry(retriever=retriever)

            # 绑定记忆检索工具到 retriever
            memory_tool = registry.get("query_memory")
            if memory_tool:
                memory_tool.bind_retriever(retriever)

            self._tools = registry

            # 创建 ReAct 引擎
            self._react_engine = ReActEngine(
                llm_client=self._get_llm(),
                tool_registry=registry,
                max_steps=6,
            )

        return self._react_engine

    # ----------------------------------------------------------
    # 核心方法：单轮对话
    # ----------------------------------------------------------

    async def turn(self, user_message: str, conversation_id: str = "", use_react: bool = True, **kwargs) -> AgentTurnResult:
        """
        处理一轮用户对话（完整闭环）

        流程：
        1. 更新工作记忆
        2. 混合检索相关记忆
        3. ReAct 推理循环（带工具调用）或直接 LLM 回复
        4. 异步写入新记忆

        Args:
            user_message: 用户输入的消息
            conversation_id: 对话 ID（用于记忆隔离）
            use_react: 是否使用 ReAct 推理（默认 True）

        Returns:
            AgentTurnResult 包含回复、检索到的记忆、工具调用等信息
        """
        import time
        start = time.monotonic()

        try:
            # Step 1: 更新工作记忆
            self._working_memory.append({
                "role": "user",
                "content": user_message,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

            # Step 2: 混合检索
            retriever = self._get_retriever()
            retrieved = retriever.retrieve(user_message)

            # Step 3: 判断是否使用 ReAct 推理
            needs_tool = use_react and self._needs_tool_call(user_message)

            if needs_tool:
                # --- ReAct 推理路径 ---
                react_engine = self._get_react_engine()

                # 构建记忆上下文（带 token 预算控制）
                memory_context = ""
                if retrieved:
                    lines = []
                    token_est = 0
                    for r in retrieved:
                        line = f"- [{r.layer}] {r.content} (相关度:{r.final_score:.2f})"
                        est_tokens = len(r.content) * 0.5 + 20
                        if token_est + est_tokens > self.memory_token_budget:
                            break
                        lines.append(line)
                        token_est += est_tokens
                    memory_context = "\n".join(lines)

                # 构建对话历史
                conv_history = []
                for turn in self._working_memory[:-1]:
                    conv_history.append({"role": turn["role"], "content": turn["content"]})

                # 运行 ReAct 循环
                react_result = await react_engine.run(
                    user_message=user_message,
                    memory_context=memory_context,
                    conversation_history=conv_history[-6:],
                )

                response = react_result.final_answer
                tokens_used = react_result.tokens_used
                tool_calls = [
                    {"step": i, "action": s.action, "input": s.action_input, "result": s.observation[:100]}
                    for i, s in enumerate(react_result.steps) if s.action
                ]
                reasoning_trace = react_engine.format_trace(react_result)
            else:
                # --- 直接 LLM 回复路径（原始行为） ---
                messages = self._build_prompt(user_message, retrieved)
                llm = self._get_llm()
                resp = await llm.chat(messages, **kwargs)
                response = resp.text
                tokens_used = resp.total_tokens
                tool_calls = []
                reasoning_trace = ""

            # Step 4: 更新工作记忆（助手回复）
            self._working_memory.append({
                "role": "assistant",
                "content": response,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            # 截断工作记忆
            if len(self._working_memory) > self.working_max_turns * 2:
                self._working_memory = self._working_memory[-self.working_max_turns * 2:]

            # Step 5: 记忆写入管线
            written_ids = await self._write_pipeline(user_message, response, conversation_id=conversation_id)

            latency_ms = (time.monotonic() - start) * 1000

            return AgentTurnResult(
                response=response,
                retrieved_memories=[{
                    "id": r.memory_id,
                    "content": r.content[:100],
                    "score": round(r.final_score, 3),
                    "sim": round(r.score_sim, 3),
                    "recency": round(r.score_recency, 3),
                    "imp": round(r.score_importance, 3),
                    "act": round(r.score_graph_act, 3),
                } for r in retrieved],
                written_memory_ids=written_ids,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                tool_calls=tool_calls,
                reasoning_trace=reasoning_trace,
            )

        except Exception as e:
            logger.error(f"对话处理异常: {e}", exc_info=True)
            return AgentTurnResult(
                response=f"抱歉，处理您的请求时出现了错误：{str(e)}",
                error=str(e),
            )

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
                return new_loop.run_until_complete(self.turn(user_message, **kwargs))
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
        """启发式判断用户消息是否需要工具调用

        通过关键词匹配快速判断，避免不必要的 ReAct 循环开销。
        """
        msg_lower = message.lower().strip()

        # 不需要工具的场景（纯聊天）
        no_tool_patterns = [
            "你好", "hi", "hello", "在吗", "早上好", "下午好", "晚上好",
            "谢谢", "感谢", "再见", "拜拜", "好的", "ok", "嗯",
            "你是谁", "你能做什么", "你的名字",
            "哈哈", "呵呵", "不错", "厉害",
        ]
        for pattern in no_tool_patterns:
            if msg_lower == pattern or msg_lower.startswith(pattern):
                return False

        # 需要工具的场景
        tool_patterns = [
            "计算", "多少", "等于", "求和", "加减乘除",
            "搜索", "查一下", "查找", "搜一下", "查询",
            "天气", "多少度", "温度",
            "记忆", "记得", "之前", "我说过", "我的目标", "我的计划",
            "提醒", "记得提醒", "设置提醒",
            "对比", "比较", "分析",
        ]
        for pattern in tool_patterns:
            if pattern in msg_lower:
                return True

        # 包含数字运算
        if any(op in msg_lower for op in ["+", "-", "×", "×", "÷", "="]):
            if any(c.isdigit() for c in msg_lower):
                return True

        # 默认：长消息用 ReAct（可能有复杂需求），短消息直接回复
        return len(msg_lower) > 20

    def _build_prompt(self, user_message: str, retrieved) -> list[dict]:
        """构建完整的 LLM 提示词（系统 + 记忆 + 历史 + 当前消息）"""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 注入检索到的记忆（按分数排序，取最高分的）
        if retrieved:
            memory_lines = []
            token_est = 0
            for i, r in enumerate(retrieved, 1):
                line = f"{i}. [{r.layer}] {r.content} (相关性:{r.final_score:.2f}, 重要度:{r.importance_raw})"
                # 估算 token 数（中文字符 ≈ 1.5 token，英文字符 ≈ 0.25 token）
                est_tokens = len(r.content) * 0.5 + 20
                if token_est + est_tokens > self.memory_token_budget:
                    break
                memory_lines.append(line)
                token_est += est_tokens
            memory_context = "\n".join(memory_lines)
            messages.append({
                "role": "system",
                "content": MEMORY_CONTEXT_TEMPLATE.format(memory_context=memory_context),
            })

        # 注入工作记忆（最近的对话历史）
        for turn in self._working_memory[:-1]:  # 排除刚加入的用户消息
            messages.append({"role": turn["role"], "content": turn["content"]})

        # 当前用户消息
        messages.append({"role": "user", "content": user_message})

        return messages

    async def _write_pipeline(self, user_msg: str, response: str, conversation_id: str = "") -> list[str]:
        """
        写入管线 —— 在回复返回后同步处理记忆写入

        流程：
        1. 重要性打分
        2. 向量化
        3. 创建 MemoryEntry 并存储（标记 conversation_id）
        4. 自动建链（图谱）
        5. 更新被召回记忆的统计信息

        注意：当前为同步等待实现，如需真正异步后台执行，应使用 asyncio.create_task() 包装。
        """
        written_ids = []
        try:
            store = self._get_store()
            embedder = self._get_embedder()
            scorer = self._get_scorer()
            graph = self._get_graph()

            # 构建标签（含对话隔离标记）
            user_tags = ["user_input"]
            resp_tags = ["assistant_response"]
            if conversation_id:
                user_tags.append(f"conv:{conversation_id}")
                resp_tags.append(f"conv:{conversation_id}")

            # --- 写入用户消息作为情景记忆 ---
            importance = scorer.score(user_msg)
            embedding = embedder.encode(user_msg)
            if hasattr(embedding, 'tolist'):
                embedding = embedding.tolist()
            elif isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()

            from ..memory.storage import MemoryEntry
            entry = MemoryEntry(
                content=user_msg,
                layer="episodic",
                importance=importance,
                embedding=embedding,
                keywords=[],
                tags=user_tags,
            )
            mem_id = store.add(entry)
            written_ids.append(mem_id)
            graph.add_node(mem_id, {"content": user_msg[:50], "conversation_id": conversation_id})

            # 同步BM25索引
            retriever = self._get_retriever()
            if retriever._bm25 is not None:
                retriever._bm25.add_document(mem_id, user_msg)

            # --- 写入助手回复摘要 ---
            if len(response) > 20:  # 太短的回复不值得记录
                resp_importance = scorer.score(response)
                resp_embedding = embedder.encode(response)
                if hasattr(resp_embedding, 'tolist'):
                    resp_embedding = resp_embedding.tolist()
                elif isinstance(resp_embedding, np.ndarray):
                    resp_embedding = resp_embedding.tolist()

                resp_entry = MemoryEntry(
                    content=response[:500],  # 截断过长回复
                    layer="episodic",
                    importance=min(resp_importance, 6),  # 回复默认不太重要
                    embedding=resp_embedding,
                    tags=resp_tags,
                )
                resp_id = store.add(resp_entry)
                written_ids.append(resp_id)
                graph.add_node(resp_id, {"content": response[:50], "conversation_id": conversation_id})
                
                # 同步BM25索引
                if retriever._bm25 is not None:
                    retriever._bm25.add_document(resp_id, response[:500])

                # 用户消息与回复之间建边
                graph.add_link(mem_id, resp_id, graph.EDGE_ELABORATES)

            # --- 自动建链：与新记忆语义相似的旧记忆 ---
            old_memories = store.search(
                query_embedding=embedding,
                n_results=5,
                where_filter={"status": "active"},
            )
            link_count = 0
            for old in old_memories:
                if old.id != mem_id and link_count < 8:
                    old_emb = np.array(old.embedding) if old.embedding else np.zeros(1024)
                    similarity = embedder.similarity(np.array(embedding), old_emb)
                    if similarity > 0.75:
                        graph.add_link(mem_id, old.id, graph.EDGE_RELATED, weight=float(similarity))
                        link_count += 1

            # --- 持久化图谱 ---
            self._save_graph()

            logger.info(f"异步写入完成: {len(written_ids)} 条记忆, {link_count} 条关联边")

        except Exception as e:
            logger.error(f"异步写入管线失败: {e}", exc_info=True)

        return written_ids

    # ----------------------------------------------------------
    # 辅助方法
    # ----------------------------------------------------------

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
        """删除指定对话的所有持久化记忆和图谱节点"""
        if not conv_id:
            return 0
        tag = f"conv:{conv_id}"
        store = self._get_store()
        # 删除 ChromaDB 中的记忆
        count = store.delete_by_tag(tag)
        # 删除图谱中的对应节点
        graph = self._get_graph()
        all_entries = store.get_all_active()
        remaining_ids = {e.id for e in all_entries}
        # 移除不在任何记忆中的图谱节点
        removed = 0
        for node_id in list(graph.G.nodes()):
            if node_id not in remaining_ids:
                graph.remove_node(node_id)
                removed += 1
        self._save_graph()
        logger.info(f"已删除对话 {conv_id} 的 {count} 条记忆和 {removed} 个图谱节点")
        return count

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
        """获取数据持久化目录"""
        project_root = Path(__file__).parent.parent.parent
        data_dir = project_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir

    def _save_graph(self) -> None:
        """将记忆图谱持久化到JSON文件"""
        try:
            graph = self._get_graph()
            data_dir = self._get_data_dir()
            filepath = data_dir / "memory_graph.json"
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(graph.export_to_json(), f, ensure_ascii=False, indent=2)
            logger.debug(f"图谱已保存: {filepath}")
        except Exception as e:
            logger.warning(f"图谱保存失败: {e}")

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
        """从 ChromaDB 中已有的记忆重建图谱

        遍历所有记忆，为每条记忆创建图谱节点，
        并基于时间顺序和关键词相似度建立关联边。

        Returns:
            int: 重建的节点数
        """
        try:
            store = self._get_store()
            graph = self._get_graph()
            all_memories = store.get_all_active()

            if not all_memories:
                logger.info("无记忆可重建图谱")
                return 0

            # 按时间排序
            sorted_memories = sorted(all_memories, key=lambda m: m.timestamp)

            for entry in sorted_memories:
                graph.add_node(entry.id, {
                    "content": entry.content[:40],
                    "conversation_id": next((t for t in entry.tags if t.startswith("conv:")), "unknown"),
                })

            # 基于时间相邻和关键词重叠建边
            from difflib import SequenceMatcher
            for i in range(len(sorted_memories)):
                for j in range(i + 1, len(sorted_memories)):
                    m1, m2 = sorted_memories[i], sorted_memories[j]
                    # 检查关键词重叠
                    kw_overlap = set(m1.keywords or []) & set(m2.keywords or [])
                    if kw_overlap:
                        similarity = len(kw_overlap) / max(len(set(m1.keywords or []) | set(m2.keywords or [])), 1)
                        graph.add_link(m1.id, m2.id, graph.EDGE_RELATED, weight=float(similarity))
                    # 检查内容相似度（较短文本）
                    elif len(m1.content) > 10 and len(m2.content) > 10:
                        ratio = SequenceMatcher(None, m1.content[:100], m2.content[:100]).ratio()
                        if ratio > 0.3:
                            graph.add_link(m1.id, m2.id, graph.EDGE_RELATED, weight=float(ratio))

            self._save_graph()
            node_count = graph.G.number_of_nodes()
            edge_count = graph.G.number_of_edges()
            logger.info(f"图谱重建完成: {node_count} 节点, {edge_count} 边")
            return node_count
        except Exception as e:
            logger.warning(f"图谱重建失败: {e}")
            return 0
