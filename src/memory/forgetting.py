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
from datetime import datetime, timezone, timedelta
from typing import Optional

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

        r = math.exp(-days_since_last_recall / (self.tau_days * stability))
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
        thresh = threshold or self.archive_threshold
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
        now = datetime.now(timezone.utc)

        try:
            t_created = datetime.fromisoformat(timestamp)
            t_last = datetime.fromisoformat(last_recalled)
        except (ValueError, TypeError):
            t_created = now
            t_last = now

        # 从创建至今的天数（用于长期统计分析）
        age_days = (now - t_created).total_seconds() / 86400.0
        # 从最后回忆至今的天数（用于遗忘曲线计算）
        delta_days = (now - t_last).total_seconds() / 86400.0

        r = self.compute_retrievability(delta_days, current_stability)
        new_s = self.apply_recall_boost(current_stability, recall_count, initial_stability)
        archive = self.should_archive(r)

        return {
            "retrievability": round(r, 6),
            "new_stability": round(new_s, 4),
            "delta_days": round(delta_days, 1),
            "should_archive": archive,
        }

    async def distill_memories(
        self,
        old_entries: list,
        llm_client=None,
        min_age_days: float = 30.0,
    ) -> list:
        """
        记忆蒸馏：将多条高龄情景记忆压缩为语义记忆

        Args:
            old_entries: 待蒸馏的记忆条目列表
            llm_client: LLMClient 实例（用于生成摘要）
            min_age_days: 最小年龄才考虑蒸馏

        Returns:
            新生成的语义记忆列表
        """
        now = datetime.now(timezone.utc)
        candidates = []

        for entry in old_entries:
            try:
                t = datetime.fromisoformat(entry.timestamp)
                age_days = (now - t).total_seconds() / 86400.0
                if age_days >= min_age_days:
                    candidates.append((age_days, entry))
            except (ValueError, TypeError):
                continue

        if len(candidates) < 5:
            logger.info(f"候选蒸馏记忆不足 5 条（实际 {len(candidates)} 条），跳过蒸馏")
            return []

        if llm_client is None:
            logger.warning("蒸馏需要 LLMClient，跳过")
            return []

        # 将候选记忆按主题聚类后批量蒸馏
        contents = [e.content for _, e in candidates]
        batch_text = "\n---\n".join(contents)

        prompt = f"""以下是一个 AI Agent 在长期交互中积累的多条记忆。请将这些记忆提炼为 2-3 条简洁的事实性总结（语义记忆），保留关键信息，去除冗余细节。

原始记忆：
{batch_text}

请以 JSON 数组格式输出，每条包含 "content" 和 "tags" 字段：
[{{"content": "提炼后的记忆内容", "tags": ["标签1", "标签2"]}}]"""

        resp = await llm_client.chat([{"role": "user", "content": prompt}], temperature=0)

        distilled = []
        try:
            import json
            items = json.loads(resp.text)
            for item in items:
                from .storage import MemoryEntry
                entry = MemoryEntry(
                    content=item.get("content", ""),
                    layer="semantic",
                    tags=item.get("tags", []),
                    importance=7.0,  # 蒸馏后的记忆默认较高重要性
                    status="distilled",
                )
                distilled.append(entry)
            logger.info(f"蒸馏完成: {len(candidates)} 条原始记忆 → {len(distilled)} 条语义记忆")
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"蒸馏结果解析失败: {e}")

        return distilled

    async def reflect_on_retrieval(
        self,
        query: str,
        retrieved_memories: list,
        llm_client=None,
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
            resp = await llm_client.chat([{"role": "user", "content": prompt}], temperature=0)
            import json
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
            ("不能", "能"), ("不打算", "打算"), ("不再", ""),
        ]

        potential_contradictions = []
        for entry in existing_entries:
            for neg_word, pos_word in contradiction_patterns:
                if neg_word in new_content and pos_word in entry.content:
                    potential_contradictions.append(entry.id)
                    break
                if neg_word in entry.content and pos_word in new_content:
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
            if old_norm == 0:
                continue
            sim = np.dot(new_vec, old_vec) / (new_norm * old_norm)
            if sim > threshold:
                redundant.append(entry.id)

        return redundant
