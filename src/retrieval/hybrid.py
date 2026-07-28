"""
模块 F: 混合检索 — 五信号加权检索 ★核心创新★

核心公式：
  score(m) = α·sim(m,q) + β·recency(m) + γ·imp(m) + δ·act(m) + ε·bm25(m,q)

五个信号：
  1. sim     — 语义相似度（BGE-M3 余弦距离）
  2. recency — 时间衰减（艾宾浩斯 R 值）
  3. imp     — 重要性加权（1~10 归一化）
  4. act     — 图关联激活（BFS 扩散值）
  5. bm25    — BM25关键词精确匹配（参考Mem0混合检索策略）

设计特点：
  - 每个信号可独立开关（消融实验用）
  - 返回每条命中记忆的分项得分（可解释性）
  - 权重从 YAML 配置读取，支持运行时调整
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import yaml
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """单条检索结果（含分项得分）"""
    memory_id: str = ""
    content: str = ""
    layer: str = ""
    
    # 四个信号得分（归一化到 [0,1]）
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
        retriever = HybridRetriever("configs/memory.yaml")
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
            config_path = str(project_root / "configs" / "memory.yaml")
        elif not Path(config_path).is_absolute():
            project_root = Path(__file__).parent.parent.parent
            config_path = str(project_root / config_path)

        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        # 从配置读取权重
        w = self.cfg.get("retrieval", {}).get("weights", {})
        self.alpha = w.get("alpha", 0.35)      # 语义
        self.beta = w.get("beta", 0.25)         # 时间
        self.gamma = w.get("gamma", 0.20)       # 重要性
        self.delta = w.get("delta", 0.20)       # 图激活
        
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

        # BM25权重（参考Mem0混合检索策略）
        self.epsilon = rp.get("weights", {}).get("epsilon", 0.20)  # BM25权重

        # 图参数（从 retrieval 节读取，与 memory.yaml 配置位置一致）
        self.graph_bfs_max_hops = rp.get("graph_bfs_max_hops", 3)
        self.graph_decay = rp.get("graph_activation_decay", 0.6)

        # 延迟初始化的组件（由 Agent 主控注入）
        self._store = None          # MemoryStore
        self._embedder = None       # EmbeddingModel
        self._graph = None          # MemoryGraph
        self._forgetting = None     # ForgettingMechanism
        self._bm25 = None           # BM25Scorer
        self._cached_bm25_scores = {}  # BM25 scores cache

    def bind_components(self, store=None, embedder=None, graph=None, forgetting=None):
        """绑定依赖组件（延迟注入模式）"""
        if store is not None:
            self._store = store
        if embedder is not None:
            self._embedder = embedder
        if graph is not None:
            self._graph = graph
        if forgetting is not None:
            self._forgetting = forgetting

        # 初始化BM25索引
        if self._bm25 is None:
            from .bm25 import BM25Scorer
            self._bm25 = BM25Scorer()

    def _validate(self):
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
        执行四信号混合检索

        Args:
            query: 查询文本
            query_embedding: 预计算的查询向量（可选，不传则自动计算）
            top_k: 向量初筛数量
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

        # Step 2: 向量初筛（语义信号）
        candidates = self._store.search(
            query_embedding=query_embedding,
            n_results=top_k,
            where_filter={"status": "active"},
        )

        if not candidates:
            logger.info(f"查询 '{query[:30]}...' 未匹配到任何记忆")
            return []

        # Step 2.5: BM25关键词预计算（参考Mem0混合检索）
        self._cached_bm25_scores = {}
        if self.enable_bm25 and self._bm25:
            self._cached_bm25_scores = self._bm25.score(query, top_k=top_k)

        # Step 3: 对每个候选计算五维得分
        scored = []
        now_ts = datetime.now(timezone.utc)

        for entry in candidates:
            result = self._compute_scores(entry, query_embedding, now_ts)
            scored.append(result)

        # Step 4: 按综合得分排序，取 Top-K
        scored.sort(key=lambda r: r.final_score, reverse=True)
        return scored[:final_k]

    def _compute_scores(self, entry, query_vec, now) -> RetrievalResult:
        """
        为单条记忆计算五信号得分 + 综合得分

        五信号加权检索公式（★核心创新★）：
          score(m) = α·sim(m,q) + β·recency(m) + γ·imp(m) + δ·act(m) + ε·bm25(m,q)

        五个信号详解：
          1. sim(m,q) — 语义相似度
             BGE-M3余弦距离，衡量记忆内容与查询的语义匹配度
             映射：cos_sim ∈ [-1,1] → (cos_sim+1)/2 ∈ [0,1]

          2. recency(m) — 时间衰减
             艾宾浩斯R值，衡量记忆的新鲜程度
             R = exp(-Δt / (τ×S))，R越高表示越近期使用过

          3. imp(m) — 重要性加权
             将1~10的重要性分归一化到[0,1]：imp = (importance-1)/9
             高重要性记忆（目标、偏好、身份）获得更高分

          4. act(m) — 图关联激活
             BFS激活扩散值，衡量该记忆在知识图谱中的关联强度
             被其他相关记忆激活的节点获得更高分

          5. bm25(m,q) — BM25关键词匹配
             经典信息检索BM25算法，弥补语义检索对专有名词的不足
             归一化到[0,1]（sigmoid归一化，参考Mem0策略）

        每个信号可独立开关（消融实验用），关闭时使用中性值0.5
        """
        from datetime import datetime, timezone

        r = RetrievalResult(
            memory_id=entry.id,
            content=entry.content,
            layer=entry.layer,
            importance_raw=entry.importance,
            retrievability=entry.retrievability,
        )

        # ===== Signal 1: 语义相似度 sim =====
        if self.enable_semantic and entry.embedding:
            entry_vec = np.array(entry.embedding, dtype=np.float32)
            q_vec = np.array(query_vec, dtype=np.float32)
            dot = np.dot(q_vec, entry_vec)
            norm_q = np.linalg.norm(q_vec)
            norm_e = np.linalg.norm(entry_vec)
            cos_sim = dot / (norm_q * norm_e) if norm_q > 0 and norm_e > 0 else 0.0
            r.score_sim = max(0.0, min(1.0, (cos_sim + 1) / 2))  # 映射到 [0,1]
        else:
            r.score_sim = 0.5  # 中性值

        # ===== Signal 2: 时间衰减 recency =====
        if self.enable_recency and self._forgetting:
            try:
                t_last = datetime.fromisoformat(entry.last_recalled)
                delta_days = (now - t_last).total_seconds() / 86400.0
                r.days_since_recall = delta_days
                r.retrievability = self._forgetting.compute_retrievability(
                    delta_days, entry.stability or 1.0
                )
                r.score_recency = r.retrievability  # R 值本身就是 [0,1]
            except (ValueError, TypeError):
                r.score_recency = 0.5
        else:
            r.score_recency = 0.5

        # ===== Signal 3: 重要性 imp =====
        if self.enable_importance:
            r.score_importance = (entry.importance - 1.0) / 9.0  # [1,10] → [0,1]
        else:
            r.score_importance = 0.5

        # ===== Signal 4: 图关联激活 act =====
        if self.enable_graph_activation and self._graph:
            activations = self._graph.bfs_activate(
                start_node=entry.id,
                max_hops=self.graph_bfs_max_hops,
                decay=self.graph_decay,
            )
            # 起始节点自身的激活值为 1.0（如果它在图中）
            r.score_graph_act = activations.get(entry.id, 0.0)
            
            # 如果起始节点不在图中但有邻居被激活，取邻居最大值的衰减
            if r.score_graph_act == 0.0 and len(activations) > 0:
                neighbors = self._graph.get_neighbors(entry.id)
                if neighbors:
                    max_neighbor_act = max(
                        activations.get(nid, 0.0) for nid, _, _ in neighbors
                    )
                    r.score_graph_act = max_neighbor_act * self.graph_decay * 0.5
            
            # 记录跳数（从激活值反推近似跳数）
            if entry.id in activations and r.score_graph_act > 0.001:
                try:
                    r.graph_hops = min(3, int(-math.log(max(0.001, r.score_graph_act)) / 
                                               math.log(max(0.001, self.graph_decay))) + 1)
                except (ValueError, ZeroDivisionError):
                    r.graph_hops = 0
        else:
            r.score_graph_act = 0.0

        # ===== Signal 5: BM25关键词匹配 =====
        # 参考：Mem0 (2025) — BM25 sigmoid归一化 + 加法融合
        r.score_bm25 = 0.0
        if self.enable_bm25 and self._bm25:
            bm25_scores = getattr(self, '_cached_bm25_scores', {})
            r.score_bm25 = bm25_scores.get(entry.id, 0.0)

        # ===== 综合得分 =====
        r.final_score = (
            self.alpha * r.score_sim +
            self.beta * r.score_recency +
            self.gamma * r.score_importance +
            self.delta * r.score_graph_act +
            self.epsilon * r.score_bm25
        )

        return r

    def set_ablation(self, disable_signals: list[str] = None):
        """
        设置消融配置（关闭指定信号）

        Args:
            disable_signals: 要关闭的信号列表，
                            可选值: ["semantic", "recency", "importance", "graph_activation", "bm25"]
        """
        disable_signals = disable_signals or []
        signal_map = {
            "semantic": ("enable_semantic", "alpha"),
            "recency": ("enable_recency", "beta"),
            "importance": ("enable_importance", "gamma"),
            "graph_activation": ("enable_graph_activation", "delta"),
            "bm25": ("enable_bm25", "epsilon"),
        }

        # 首次调用时保存原始权重
        if not hasattr(self, '_original_weights'):
            self._original_weights = {
                'alpha': self.alpha, 'beta': self.beta,
                'gamma': self.gamma, 'delta': self.delta,
                'epsilon': self.epsilon,
            }
            for sig, (attr_name, _) in signal_map.items():
                setattr(self, f'_original_{attr_name}', getattr(self, attr_name))

        # 全部恢复：还原原始权重和开关
        if not disable_signals:
            for attr in ['alpha', 'beta', 'gamma', 'delta', 'epsilon']:
                setattr(self, attr, self._original_weights[attr])
            for sig, (attr_name, _) in signal_map.items():
                setattr(self, attr_name, getattr(self, f'_original_{attr_name}', True))
            logger.info("消融：已恢复全部信号和原始权重")
            return

        disabled_weights_sum = 0.0

        for sig in disable_signals:
            if sig in signal_map:
                attr_name, weight_attr = signal_map[sig]
                setattr(self, attr_name, False)
                # 关闭时权重归零
                disabled_weights_sum += getattr(self, weight_attr)
                setattr(self, weight_attr, 0.0)
                logger.info(f"消融：已关闭信号 '{sig}'")

        # 将关闭信号的权重按比例分配给剩余开启的信号
        remaining_count = sum(1 for s in signal_map.values() if getattr(self, s[0], False))
        if remaining_count > 0 and disabled_weights_sum > 0:
            redistribution = disabled_weights_sum / remaining_count
            for sig, (attr_name, weight_attr) in signal_map.items():
                if getattr(self, attr_name, False):
                    current = getattr(self, weight_attr)
                    setattr(self, weight_attr, current + redistribution)
            logger.info(f"消融权重重分配完成，每个开启信号额外 +{redistribution:.3f}")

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
