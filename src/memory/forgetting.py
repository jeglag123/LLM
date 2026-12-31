"""
模块 E: 遗忘与蒸馏 — 基于艾宾浩斯遗忘曲线的记忆衰减机制

核心公式：
  R = exp(-Δt / S)     可提取度（Retrievability）
  S_n = S_0 * (1 + α*n)   召回强化后的稳定性增长

设计原则：
  - 归档而非物理删除（保留完整历史轨迹）
  - 定期扫描低 R 值记忆并归档
  - 支持从情景记忆蒸馏出语义记忆
"""

from __future__ import annotations

import math
import logging
import json
import re
from datetime import datetime, timezone, timedelta
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .storage import MemoryEntry
    from ..llm.client import LLMClient

logger = logging.getLogger(__name__)


class ForgettingMechanism:
    """
    遗忘机制引擎

    用法:
        fm = ForgettingMechanism(tau_days=14)
        
        # 计算 R 值
        r = fm.compute_retrievability(days_since_last_recall=30, stability=1.5)
        # r ≈ exp(-30/(14*1.5)) ≈ exp(-1.43) ≈ 0.24
        
        # 召回强化
        new_s = fm.apply_recall_boost(stability=1.5, recall_count=3)
        # new_s = 1.5 * (1 + 0.3*3) = 2.85
        
        # 判断是否应归档
        should_archive = fm.should_archive(retrievability=r, threshold=0.1)
    """

    def __init__(
        self,
        tau_days: float = 14.0,              # 半衰期天数（来自 MemoryBank 论文）
        recall_boost_factor: float = 0.3,     # 召回强化系数 α
        archive_threshold: float = 0.1,        # R < 此值时归档
    ):
        self.tau_days = tau_days
        self.recall_boost_factor = recall_boost_factor
        self.archive_threshold = archive_threshold

    def compute_retrievability(
        self,
        days_since_last_recall: float,
        stability: float = 1.0,
    ) -> float:
        """
        计算可提取度 R = exp(-Δt / (τ * S))

        艾宾浩斯遗忘曲线核心公式：
          R = e^(-Δt / (τ × S))

        其中：
          - R: 可提取度 (Retrievability)，值域 [0, 1]
            R=1 表示记忆完全可提取（刚回忆过）
            R=0 表示记忆完全遗忘
          - Δt: 距离上次回忆的天数 (days_since_last_recall)
          - τ: 半衰期天数 (tau_days)，控制整体遗忘速度
            τ=14 表示约14天后R降至e^(-1)≈0.37
          - S: 记忆稳定性 (stability)，初始值1.0
            S越大，遗忘越慢（每次召回会增加S值）

        认知科学依据：
          - Ebbinghaus (1885) 遗忘曲线：记忆强度随时间指数衰减
          - MemoryBank (Zhong et al., 2023) 引入S参数建模个体差异
          - 每次成功召回记忆 → S增大 → 遗忘变慢（间隔效应）

        Args:
            days_since_last_recall: 距离上次回忆的天数 Δt
            stability: 记忆稳定性 S（初始值通常为 1.0）

        Returns:
            R 值 (0~1)，越高越容易被检索到
        """
        if stability <= 0:
            stability = 0.01  # 防止除零

        r = math.exp(-max(days_since_last_recall, 0.0) / (self.tau_days * stability))
        r = max(0.0, min(1.0, r))  # 截断到 [0, 1]
        return r

    def apply_recall_boost(
        self,
        stability: float,
        recall_count: int,
        initial_stability: float = 1.0,
    ) -> float:
        """
        应用召回强化：S_n = S_0 * (1 + α * n)

        召回强化机制（间隔效应的数学建模）：
          S_n = S_0 × (1 + α × n)

        其中：
          - S_n: 强化后的稳定性
          - S_0: 初始稳定性（通常为1.0）
          - α: 召回强化系数 (recall_boost_factor，默认0.3)
          - n: 被成功召回的次数 (recall_count)

        示例：
          n=0: S = 1.0 × (1 + 0.3×0) = 1.0  （未召回，稳定性不变）
          n=1: S = 1.0 × (1 + 0.3×1) = 1.3  （召回1次，稳定性+30%）
          n=3: S = 1.0 × (1 + 0.3×3) = 1.9  （召回3次，稳定性+90%）
          n=5: S = 1.0 × (1 + 0.3×5) = 2.5  （召回5次，稳定性+150%）

        设计原则：稳定性只增不减（max(stability, boosted)），防止衰减

        Args:
            stability: 当前稳定性 S
            recall_count: 已被召回次数 n
            initial_stability: 初始稳定性 S_0

        Returns:
            强化后的稳定性
        """
        boosted = initial_stability * (1 + self.recall_boost_factor * recall_count)
        # 不低于当前值（稳定性只增不减）
        return max(stability, boosted)

    def should_archive(self, retrievability: float, threshold: Optional[float] = None) -> bool:
        """
        判断是否应该归档

        Args:
            retrievability: 当前 R 值
            threshold: 归档阈值（默认使用实例配置）

        Returns:
            True 表示应该归档
        """
        thresh = self.archive_threshold if threshold is None else threshold
        return retrievability < thresh

    def compute_all_for_entry(
        self,
        timestamp: str,
        last_recalled: str,
        current_stability: float,
        recall_count: int,
        initial_stability: float = 1.0,
    ) -> dict:
        """
        为一条记忆条目一次性计算所有遗忘相关指标

        Args:
            timestamp: 记忆创建时间（ISO 格式），用于计算创建距今时间
            last_recalled: 最后回忆时间（ISO 格式），用于计算 delta_days
            current_stability: 当前稳定性 S 值
            recall_count: 回忆次数
            initial_stability: 初始稳定性（默认 1.0）

        Returns:
            包含 R 值、新 S 值、是否应归档等信息的字典
        """
        age_days = self.days_since(timestamp)
        delta_days = self.days_since(last_recalled)
        r = self.compute_retrievability(delta_days, current_stability)
        new_s = self.apply_recall_boost(current_stability, recall_count, initial_stability)
        archive = self.should_archive(r)

        return {
            "retrievability": round(r, 6),
            "new_stability": round(new_s, 4),
            "delta_days": round(delta_days, 1),
            "should_archive": archive,
        }

    @staticmethod
    def days_since(value: str, now: datetime | None = None) -> float:
        """Measure UTC age, interpreting legacy naive dates as UTC."""
        now = now or datetime.now(timezone.utc)
        try:
            date = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return 0.0
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return max(0.0, (now - date).total_seconds() / 86400.0)

    async def distill_memories(
        self,
        old_entries: list[MemoryEntry],
        llm_client: LLMClient | None = None,
        min_age_days: float = 30.0,
        min_cluster_size: int = 5,
        session_id: str | None = None,
    ) -> list[MemoryEntry]:
        """Summarize a group into searchable semantic memories or report invalid output."""
        from .storage import MemoryEntry

        now = datetime.now(timezone.utc)
        candidates = [entry for entry in old_entries if entry.layer == "episodic"
                      and entry.status == "active" and self.days_since(entry.timestamp, now) >= min_age_days]
        if len(candidates) < min_cluster_size:
            return []
        if llm_client is None:
            raise ValueError("distillation requires an LLM")

        batch_text = "\n---\n".join(entry.content for entry in candidates)
        prompt = (
            "请将以下情景记忆提炼为简洁事实。只输出 JSON 数组，元素包含 content 字符串和 tags 字符串列表。\n"
            + batch_text
        )
        options = {"session_id": session_id} if session_id else {}
        response = await llm_client.chat([{"role": "user", "content": prompt}], temperature=0, **options)
        content = response.text.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL | re.IGNORECASE)
        try:
            items = json.loads(fenced.group(1) if fenced else content)
            if isinstance(items, dict):
                items = [items]
            if not isinstance(items, list) or not items:
                raise ValueError
            results = []
            for item in items:
                if not isinstance(item, dict) or not isinstance(item.get("content"), str) or not item["content"].strip():
                    raise ValueError
                tags = item.get("tags", [])
                if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
                    raise ValueError
                results.append(MemoryEntry(
                    content=item["content"].strip(), layer="semantic", importance=7.0, status="active",
                    tags=list(dict.fromkeys([*tags, "distilled"])),
                ))
        except ValueError:
            raise ValueError("invalid distillation response") from None
        return results

    async def reflect_on_retrieval(
        self,
        query: str,
        retrieved_memories: list,
        llm_client=None,
        session_id: str | None = None,
    ) -> dict:
        """
        记忆反思（Reflexion模式）：评估检索质量，生成改进建议

        参考：Reflexion (Shinn et al., 2023) — Agent通过自我反思改进决策
        """
        if not llm_client or not retrieved_memories:
            return {"quality_score": 0.5, "suggestions": [], "missing_aspects": []}

        memory_texts = "\n".join([f"- {m.content[:100]}" for m in retrieved_memories[:5]])

        prompt = f"""你是一个记忆检索质量评估员。请评估以下检索结果对用户查询的覆盖程度。

用户查询: {query}
检索到的记忆:
{memory_texts}

请以JSON格式输出:
{{"quality_score": 0-1的浮点数, "suggestions": ["改进建议1", "改进建议2"], "missing_aspects": ["查询中未被覆盖的方面1"]}}

只输出JSON。"""

        try:
            resp = await llm_client.chat([{"role": "user", "content": prompt}], temperature=0,
                                         **({"session_id": session_id} if session_id else {}))
            result = json.loads(resp.text.strip())
            return {
                "quality_score": max(0.0, min(1.0, float(result.get("quality_score", 0.5)))),
                "suggestions": result.get("suggestions", []),
                "missing_aspects": result.get("missing_aspects", []),
            }
        except Exception as e:
            logger.warning(f"反思评估失败: {e}")
            return {"quality_score": 0.5, "suggestions": [], "missing_aspects": []}

    def detect_contradiction(
        self,
        new_content: str,
        existing_entries: list,
    ) -> list:
        """
        矛盾检测：检查新记忆是否与已有记忆矛盾（零成本，基于否定词模式）

        参考：Graphiti (Zep, 2025) — 自动事实失效机制
        """
        contradiction_patterns = [
            ("不是", "是"), ("不要", "要"), ("不喜欢", "喜欢"),
            ("不想", "想"), ("没有", "有"), ("不会", "会"),
            ("不能", "能"), ("不打算", "打算"),
        ]

        potential_contradictions = []
        for entry in existing_entries:
            for neg_word, pos_word in contradiction_patterns:
                if neg_word in new_content and pos_word in entry.content.replace(neg_word, ""):
                    potential_contradictions.append(entry.id)
                    break
                if neg_word in entry.content and pos_word in new_content.replace(neg_word, ""):
                    potential_contradictions.append(entry.id)
                    break

        return potential_contradictions

    def compute_redundancy(
        self,
        new_embedding: list,
        existing_entries: list,
        threshold: float = 0.92,
    ) -> list:
        """
        记忆去重：检测与已有记忆高度重复的新记忆

        参考：Mem0 ADD-only策略 — 写入时不去重，检索时评分区分
        """
        import numpy as np

        new_vec = np.array(new_embedding, dtype=np.float32)
        new_norm = np.linalg.norm(new_vec)
        if new_norm == 0:
            return []

        redundant = []
        for entry in existing_entries:
            if not entry.embedding:
                continue
            old_vec = np.array(entry.embedding, dtype=np.float32)
            old_norm = np.linalg.norm(old_vec)
            if old_vec.shape != new_vec.shape or not old_norm:
                continue
            sim = np.dot(new_vec, old_vec) / (new_norm * old_norm)
            if sim > threshold:
                redundant.append(entry.id)

        return redundant
