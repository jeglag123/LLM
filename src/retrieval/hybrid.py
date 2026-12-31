"""
模块 F: 混合检索 — 五信号加权检索 ★核心创新★

核心公式（含语义零截断校准与查询无关先验相关性门控）：
  sim(m, q) = max(0, min(1, cos(e_m, e_q)))
  g(m, q)   = max({sim(m,q), bm25(m,q), act(m,q)} 中已开启的信号)  # 若均关闭则退化为 1.0
  score(m)  = α·sim(m,q) + ε·bm25(m,q) + δ·act(m) + g(m,q)·(β·recency(m) + γ·imp(m))

五个信号：
  1. sim     — 语义相似度（BGE-M3 零截断非负余弦相似度）
  2. recency — 时间衰减（艾宾浩斯 R 值，受相关性门控调制）
  3. imp     — 重要性加权（1~10 归一化，受相关性门控调制）
  4. act     — 图关联激活（BFS 扩散值）
  5. bm25    — BM25关键词精确匹配（参考Mem0混合检索策略）

设计特点：
  - 每个信号可独立开关（消融实验用）
  - 返回每条命中记忆的原始未门控分项得分（可解释性）与门控后的最终排序分
  - 权重从 YAML 配置读取，支持运行时调整
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

import yaml
import numpy as np

from .bm25 import BM25Scorer

if TYPE_CHECKING:
    from ..embedding.model import EmbeddingModel
    from ..memory.forgetting import ForgettingMechanism
    from ..memory.graph import MemoryGraph
    from ..memory.storage import MemoryEntry, MemoryStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """单条检索结果（含分项得分）"""
    memory_id: str = ""
    content: str = ""
    layer: str = ""
    
    # 五个信号得分（归一化到 [0,1]）
    score_sim: float = 0.0       # 语义相似度
    score_recency: float = 0.0   # 时间衰减
    score_importance: float = 0.0 # 重要性
    score_graph_act: float = 0.0  # 图关联激活
    score_bm25: float = 0.0       # BM25关键词匹配
    
    # 综合得分
    final_score: float = 0.0
    
    # 元数据
    importance_raw: float = 5.0
    retrievability: float = 1.0
    days_since_recall: float = 0.0
    
    # 图扩散信息
    graph_hops: int = 0           # 距离起点的跳数


class HybridRetriever:
    """
    五信号混合检索器

    用法:
        retriever = HybridRetriever("config/memory.yaml")
        results = retriever.retrieve(query="我之前说过什么考研目标？")
        for r in results:
            print(f"[{r.final_score:.3f}] {r.content[:50]}")
            print(f"  sim={r.score_sim:.2f} rec={r.score_recency:.2f} "
                  f"imp={r.score_importance:.2f} act={r.score_graph_act:.2f} "
                  f"bm25={r.score_bm25:.2f}")
    """

    def __init__(self, config_path: str = ""):
        # 解析配置文件路径
        from pathlib import Path
        if not config_path:
            project_root = Path(__file__).parent.parent.parent  # src/retrieval/ → 项目根
            config_path = str(project_root / "config" / "memory.yaml")
        elif not Path(config_path).is_absolute():
            project_root = Path(__file__).parent.parent.parent
            config_path = str(project_root / config_path)

        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        # 从配置读取权重
        w = self.cfg.get("retrieval", {}).get("weights", {})
        self.alpha = w.get("alpha", 0.30)      # 语义
        self.beta = w.get("beta", 0.20)        # 时间
        self.gamma = w.get("gamma", 0.15)      # 重要性
        self.delta = w.get("delta", 0.15)      # 图激活
        self.epsilon = w.get("epsilon", 0.20)  # BM25
        
        # 检索参数
        rp = self.cfg.get("retrieval", {})
        self.top_k = rp.get("top_k", 10)
        self.final_k = rp.get("final_k", 5)
        
        # 消融开关
        self.enable_semantic = rp.get("enable_semantic", True)
        self.enable_recency = rp.get("enable_recency", True)
        self.enable_importance = rp.get("enable_importance", True)
        self.enable_graph_activation = rp.get("enable_graph_activation", True)
        self.enable_bm25 = rp.get("enable_bm25", True)  # BM25信号

        # 图参数（从 retrieval 节读取，与 memory.yaml 配置位置一致）
        self.graph_bfs_max_hops = rp.get("graph_bfs_max_hops", 3)
        self.graph_decay = rp.get("graph_activation_decay", 0.6)

        # 延迟初始化的组件（由 Agent 主控注入）
        self._store: MemoryStore | None = None
        self._embedder: EmbeddingModel | None = None
        self._graph: MemoryGraph | None = None
        self._forgetting: ForgettingMechanism | None = None
        self._bm25: BM25Scorer | None = None
        self._ablation_baseline: dict[str, tuple[bool, float]] | None = None

    def bind_components(
        self,
        store: MemoryStore | None = None,
        embedder: EmbeddingModel | None = None,
        graph: MemoryGraph | None = None,
        forgetting: ForgettingMechanism | None = None,
    ) -> None:
        """绑定依赖组件（延迟注入模式）"""
        if store is not None and store is not self._store:
            self._store = store
            self._bm25 = BM25Scorer()
        if embedder is not None:
            self._embedder = embedder
        if graph is not None:
            self._graph = graph
        if forgetting is not None:
            self._forgetting = forgetting

        # 初始化BM25索引
        if self._bm25 is None:
            self._bm25 = BM25Scorer()
        self._sync_bm25_index()

    def _sync_bm25_index(self) -> None:
        """Use the current active snapshot, including direct store writes."""
        get_all_active = getattr(self._store, "get_all_active", None)
        if self._bm25 is not None and callable(get_all_active):
            self._bm25.sync_from_entries(get_all_active())

    def _validate(self) -> None:
        """检查必要组件是否已绑定"""
        assert self._store is not None, "HybridRetriever 需要绑定 MemoryStore"
        assert self._embedder is not None, "HybridRetriever 需要绑定 EmbeddingModel"

    def retrieve(
        self,
        query: str,
        query_embedding: Optional[list] = None,
        top_k: Optional[int] = None,
        final_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        执行两阶段五信号混合检索

        Args:
            query: 查询文本
            query_embedding: 预计算的查询向量（可选，不传则自动计算）
            top_k: 向量和关键词初筛数量，以及可补入的图节点上限
            final_k: 最终返回数量

        Returns:
            按 final_score 降序排列的 RetrievalResult 列表
        """
        self._validate()
        top_k = top_k or self.top_k
        final_k = final_k or self.final_k

        # Step 1: 计算查询向量
        if query_embedding is None:
            q_vec = self._embedder.encode(query)
            if q_vec.ndim == 1:
                q_vec = q_vec.reshape(1, -1)
            query_embedding = q_vec[0].tolist()

        # Stage 1: merge lexical and vector candidates before selecting seeds.
        vector_candidates = self._store.search(
            query_embedding=query_embedding,
            n_results=top_k,
            where_filter={"status": "active"},
        )
        candidates = {entry.id: entry for entry in vector_candidates if entry.status == "active"}
        bm25_scores: dict[str, float] = {}
        if self.enable_bm25 and self._bm25 is not None:
            self._sync_bm25_index()
            # Keep the complete normalized scores for both seed selection and reranking.
            bm25_scores = self._bm25.score(query, top_k=None)
            lexical_count = 0
            for doc_id in bm25_scores:
                if doc_id not in candidates:
                    entry = self._store.get(doc_id)
                    if entry is None or entry.status != "active":
                        continue
                    candidates[doc_id] = entry
                lexical_count += 1
                if lexical_count >= top_k:
                    break

        if not candidates:
            logger.info(f"查询 '{query[:30]}...' 未匹配到任何记忆")
            return []

        # Stage 2: expand graph hits, then rank every candidate on the same signals.
        activations: dict[str, float] = {}
        min_hops: dict[str, int] = {}
        if self.enable_graph_activation and self._graph is not None:
            seeds = self._select_graph_seeds(candidates, query_embedding, bm25_scores)
            if seeds:
                activations, min_hops = self._graph.bfs_activate_multi(
                    seeds, max_hops=self.graph_bfs_max_hops, decay=self.graph_decay,
                )
                added = 0
                for doc_id in sorted(activations, key=lambda doc_id: (-activations[doc_id], doc_id)):
                    if added >= top_k or activations[doc_id] <= 0.05:
                        break
                    if doc_id not in candidates:
                        entry = self._store.get(doc_id)
                        if entry is not None and entry.status == "active":
                            candidates[doc_id] = entry
                            added += 1

        now = datetime.now(timezone.utc)
        scored = [
            self._compute_scores(entry, query_embedding, now, activations.get(doc_id, 0.0),
                                 min_hops.get(doc_id, 0), bm25_scores.get(doc_id, 0.0))
            for doc_id, entry in candidates.items()
        ]
        scored.sort(key=lambda result: (-result.final_score, result.memory_id))
        return scored[:final_k]

    def _select_graph_seeds(
        self,
        candidates: dict[str, MemoryEntry],
        query_vec: list[float],
        bm25_scores: dict[str, float],
    ) -> dict[str, float]:
        """Use up to five candidates with positive semantic or lexical evidence."""
        semantic_weight = self.alpha if self.enable_semantic else 0.0
        lexical_weight = self.epsilon if self.enable_bm25 else 0.0
        weight_sum = semantic_weight + lexical_weight
        if weight_sum <= 0:
            return {}
        # A reference BM25 match counts as full lexical evidence for seeding.
        lexical_scale = 1.0 + self._bm25.saturation_ratio if self._bm25 is not None else 1.0
        relevant = []
        for doc_id, entry in candidates.items():
            # _semantic_score already returns zero-clipped non-negative cosine in [0, 1].
            similarity = self._semantic_score(entry, query_vec) if semantic_weight > 0 else 0.0
            lexical = self._clamp_unit(bm25_scores.get(doc_id, 0.0) * lexical_scale)
            relevance = (semantic_weight * similarity + lexical_weight * lexical) / weight_sum
            if relevance > 0.35:
                relevant.append((doc_id, min(1.0, relevance)))
        return dict(sorted(relevant, key=lambda item: (-item[1], item[0]))[:5])

    @staticmethod
    def _clamp_unit(value: float) -> float:
        """Clamp finite scalar scores to [0, 1]; non-finite or invalid values become 0.0."""
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(scalar):
            return 0.0
        return max(0.0, min(1.0, scalar))

    @staticmethod
    def _semantic_score(entry: MemoryEntry, query_vec: list[float]) -> float:
        """Compute zero-clipped cosine similarity in [0, 1]. Unusable vectors receive zero."""
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                entry_vec = np.asarray(entry.embedding, dtype=np.float32)
                query_vec_array = np.asarray(query_vec, dtype=np.float32)
                if entry_vec.ndim != 1 or entry_vec.shape != query_vec_array.shape:
                    return 0.0
                norm = np.linalg.norm(query_vec_array) * np.linalg.norm(entry_vec)
                if not np.isfinite(norm) or norm <= 0:
                    return 0.0
                cosine = float(np.dot(query_vec_array, entry_vec) / norm)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(cosine):
            return 0.0
        return max(0.0, min(1.0, cosine))

    def _compute_scores(
        self,
        entry: MemoryEntry,
        query_vec: list[float],
        now: datetime,
        graph_activation: float,
        graph_hops: int,
        lexical_score: float,
    ) -> RetrievalResult:
        """
        为单条记忆计算五信号得分 + 相关性门控综合得分

        五信号校准检索公式（★核心创新★）：
          g(m,q) = max({sim, bm25, act} 中已开启信号)，全关时退化为 1.0
          score(m,q) = α·sim(m,q) + ε·bm25(m,q) + δ·act(m,q)
                       + g(m,q)·(β·recency(m) + γ·imp(m))

        五个信号详解：
          1. sim(m,q) — 语义相似度（查询相关证据）
             BGE-M3 零截断余弦相似度：max(0, min(1, cos_sim)) ∈ [0, 1]

          2. recency(m) — 时间衰减（查询无关先验，由 g(m,q) 门控调制）
             艾宾浩斯 R 值：R = exp(-Δt / (τ×S)) ∈ [0, 1]
             RetrievalResult.score_recency 保留原始未门控值供透明展示

          3. imp(m) — 重要性加权（查询无关先验，由 g(m,q) 门控调制）
             将 1~10 归一化到 [0, 1]：imp = (importance - 1) / 9
             RetrievalResult.score_importance 保留原始未门控值供透明展示

          4. act(m,q) — 图关联激活（查询相关证据）
             由查询相关种子出发的 BFS 激活扩散值 ∈ [0, 1]

          5. bm25(m,q) — BM25 关键词匹配（查询相关证据）
             以查询词的 IDF 总和 Q_ref 为参考，默认用 s / (s + 0.5 * Q_ref) 绝对饱和归一化到 [0, 1)

        每个信号可独立开关，关闭时该项贡献为零。
        """
        r = RetrievalResult(
            memory_id=entry.id,
            content=entry.content,
            layer=entry.layer,
            importance_raw=entry.importance,
            retrievability=entry.retrievability,
            score_graph_act=self._clamp_unit(graph_activation) if self.enable_graph_activation else 0.0,
            graph_hops=graph_hops if self.enable_graph_activation else 0,
            score_bm25=self._clamp_unit(lexical_score) if self.enable_bm25 else 0.0,
        )

        # ===== Signal 1: 语义相似度 sim =====
        if self.enable_semantic:
            r.score_sim = self._semantic_score(entry, query_vec)

        # ===== Signal 2: 时间衰减 recency =====
        try:
            t_last = datetime.fromisoformat(entry.last_recalled)
            delta_days = (now - t_last).total_seconds() / 86400.0
            r.days_since_recall = delta_days
            if self.enable_recency and self._forgetting:
                r.retrievability = self._forgetting.compute_retrievability(
                    delta_days, entry.stability or 1.0
                )
                r.score_recency = self._clamp_unit(r.retrievability)  # R 值本身就是 [0,1]
            elif self.enable_recency:
                r.score_recency = 0.5
        except (ValueError, TypeError):
            r.score_recency = 0.5 if self.enable_recency else 0.0

        # ===== Signal 3: 重要性 imp =====
        if self.enable_importance:
            r.score_importance = max(0.0, min(1.0, (entry.importance - 1.0) / 9.0))

        # ===== 相关性门控系数 g(m, q) =====
        relevance_signals: list[float] = []
        if self.enable_semantic:
            relevance_signals.append(r.score_sim)
        if self.enable_bm25:
            relevance_signals.append(r.score_bm25)
        if self.enable_graph_activation:
            relevance_signals.append(r.score_graph_act)
        relevance_gate = max(relevance_signals) if relevance_signals else 1.0

        # ===== 综合得分（查询相关证据 + 相关性门控先验） =====
        r.final_score = (
            self.alpha * r.score_sim +
            self.epsilon * r.score_bm25 +
            self.delta * r.score_graph_act +
            relevance_gate * (
                self.beta * r.score_recency +
                self.gamma * r.score_importance
            )
        )

        return r

    def set_ablation(self, disable_signals: list[str] | None = None) -> None:
        """
        设置消融配置（关闭指定信号）

        Args:
            disable_signals: 要关闭的信号列表，
                            可选值: ["semantic", "recency", "importance", "graph_activation", "bm25"]
        """
        signal_map = {
            "semantic": ("enable_semantic", "alpha"),
            "recency": ("enable_recency", "beta"),
            "importance": ("enable_importance", "gamma"),
            "graph_activation": ("enable_graph_activation", "delta"),
            "bm25": ("enable_bm25", "epsilon"),
        }

        disabled = set(disable_signals or []) & signal_map.keys()
        if not disabled:
            if self._ablation_baseline is not None:
                for signal, (enabled_attr, weight_attr) in signal_map.items():
                    enabled, weight = self._ablation_baseline[signal]
                    setattr(self, enabled_attr, enabled)
                    setattr(self, weight_attr, weight)
                self._ablation_baseline = None
            return

        # Capture the current baseline when an ablation cycle starts, including
        # settings adjusted by callers since the last cycle.
        baseline = self._ablation_baseline or {
            signal: (getattr(self, enabled_attr), getattr(self, weight_attr))
            for signal, (enabled_attr, weight_attr) in signal_map.items()
        }
        self._ablation_baseline = baseline

        active_weights = {}
        for signal, (enabled_attr, weight_attr) in signal_map.items():
            was_enabled, weight = baseline[signal]
            enabled = was_enabled and signal not in disabled
            setattr(self, enabled_attr, enabled)
            active_weights[weight_attr] = weight if enabled else 0.0
        total = math.fsum(active_weights.values())
        for weight_attr, weight in active_weights.items():
            setattr(self, weight_attr, weight / total if total > 0 else 0.0)

    def explain(self, query: str, n_results: int = 3) -> str:
        """
        生成检索结果的可解释文本（用于调试和演示）

        Returns:
            格式化的解释字符串
        """
        results = self.retrieve(query, final_k=n_results)
        lines = [f"🔍 查询: {query}", f"权重: α={self.alpha} β={self.beta} γ={self.gamma} δ={self.delta} ε={self.epsilon}", ""]

        for i, r in enumerate(results, 1):
            lines.append(f"--- 结果 #{i} (总分: {r.final_score:.3f}) ---")
            lines.append(f"内容: {r.content[:80]}...")
            lines.append(f"  📊 语义相似度: {r.score_sim:.3f}")
            lines.append(f"  ⏰  时间衰减(R): {r.score_recency:.3f} ({r.days_since_recall:.1f}天前)")
            lines.append(f"  ⭐  重要性: {r.score_importance:.3f} (原始={r.importance_raw})")
            lines.append(f"  🔗  图激活: {r.score_graph_act:.3f} (跳数={r.graph_hops})")
            lines.append(f"  🔑  BM25关键词: {r.score_bm25:.3f}")
            lines.append("")
        
        return "\n".join(lines)
