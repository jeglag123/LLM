"""
模块 D3: 记忆图谱 — 基于 NetworkX 的记忆关联网络

功能：
  - 为新记忆自动建立关联边（基于语义相似度）
  - BFS 激活扩散（用于混合检索中的图信号）
  - 关联查询（找到与某条记忆相关的其他记忆）

图结构：
  - 节点 = 记忆条目（由 memory_id 标识）
  - 边 = 关联关系（related / elaborates / contradicts / causes）
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Optional

import networkx as nx

logger = logging.getLogger(__name__)


class MemoryGraph:
    """
    记忆图谱

    用法:
        graph = MemoryGraph()
        graph.add_link("mem001", "mem002", "related")
        graph.add_link("mem001", "mem003", "elaborates")
        
        # BFS 激活扩散
        activated = graph.bfs_activate("mem002", max_hops=2, decay=0.6)
        # → {"mem002": 1.0, "mem001": 0.6, "mem003": 0.36}
    """

    # 边类型定义
    EDGE_RELATED = "related"         # 语义相关
    EDGE_ELABORATES = "elaborates"   # 详细说明/展开
    EDGE_CONTRADICTS = "contradicts" # 矛盾
    EDGE_CAUSES = "causes"           # 因果关系

    VALID_EDGE_TYPES = {
        EDGE_RELATED, EDGE_ELABORATES,
        EDGE_CONTRADICTS, EDGE_CAUSES,
    }

    def __init__(self):
        self.G = nx.DiGraph()  # 有向图

    def add_node(self, memory_id: str, metadata: Optional[dict] = None):
        """添加节点（如果不存在）"""
        if not self.G.has_node(memory_id):
            self.G.add_node(memory_id, **(metadata or {}))

    def add_link(
        self,
        source_id: str,
        target_id: str,
        relation_type: str = EDGE_RELATED,
        weight: float = 1.0,
    ):
        """
        添加关联边

        Args:
            source_id: 源节点（记忆 ID）
            target_id: 目标节点（记忆 ID）
            relation_type: 关系类型
            weight: 边权重（默认 1.0）
        """
        if relation_type not in self.VALID_EDGE_TYPES:
            logger.warning(f"无效边类型: {relation_type}，使用默认 'related'")
            relation_type = self.EDGE_RELATED

        self.add_node(source_id)
        self.add_node(target_id)

        # 避免重复边（更新权重取较大值）
        if self.G.has_edge(source_id, target_id):
            existing_weight = self.G[source_id][target_id].get("weight", 0)
            weight = max(existing_weight, weight)

        self.G.add_edge(
            source_id, target_id,
            relation=relation_type,
            weight=weight,
        )
        logger.debug(f"建链: {source_id} --[{relation_type}]--> {target_id} (weight={weight})")

    def remove_link(self, source_id: str, target_id: str):
        """移除关联边"""
        if self.G.has_edge(source_id, target_id):
            self.G.remove_edge(source_id, target_id)

    def remove_node(self, memory_id: str):
        """移除节点及其所有边"""
        if self.G.has_node(memory_id):
            self.G.remove_node(memory_id)

    def get_neighbors(self, memory_id: str, relation_type: Optional[str] = None) -> list[tuple[str, str, float]]:
        """
        获取节点的邻居

        Returns:
            [(neighbor_id, relation_type, weight), ...]
        """
        if not self.G.has_node(memory_id):
            return []

        neighbors = []
        seen = set()
        for _, target, data in self.G.edges(memory_id, data=True):
            rel = data.get("relation", self.EDGE_RELATED)
            w = data.get("weight", 1.0)
            if relation_type is None or rel == relation_type:
                if target not in seen:
                    neighbors.append((target, rel, w))
                    seen.add(target)

        # 同时获取入边邻居
        for source, _, data in self.G.in_edges(memory_id, data=True):
            rel = data.get("relation", self.EDGE_RELATED)
            w = data.get("weight", 1.0)
            if relation_type is None or rel == relation_type:
                if source not in seen:
                    neighbors.append((source, f"in:{rel}", w))
                    seen.add(source)

        return neighbors

    def bfs_activate(
        self,
        start_node: str,
        max_hops: int = 3,
        decay: float = 0.6,
    ) -> dict[str, float]:
        """
        BFS 激活扩散 —— 混合检索中"图关联激活"信号的核心算法

        算法原理（模拟大脑神经元的激活扩散）：
          1. 从起始节点出发，初始激活值 = 1.0
          2. 按广度优先(BFS)逐层向外扩散
          3. 每经过一跳(hop)，激活值 = 上层激活值 × decay × edge_weight
          4. 扩散深度由 max_hops 限制（默认3跳）

        激活值计算示例（decay=0.6）：
          起始节点: act = 1.0
          1跳邻居:  act = 1.0 × 0.6 = 0.6
          2跳邻居:  act = 0.6 × 0.6 = 0.36
          3跳邻居:  act = 0.36 × 0.6 = 0.216

        认知科学依据：
          - Collins & Loftus (1975) 激活扩散理论
            语义记忆中，激活一个概念会自动扩散到相关概念
          - Anderson (1983) ACT-R 理论
            激活值随关联距离指数衰减
          - 本实现用BFS而非随机游走，确保确定性（可复现）

        Args:
            start_node: 起始节点 ID
            max_hops: 最大扩散深度（默认3跳）
            decay: 每跳衰减因子（0 < decay <= 1，默认0.6）

        Returns:
            {node_id: activation_value} 字典，值域 (0, 1]
        """
        if not self.G.has_node(start_node):
            return {}

        activations = {start_node: 1.0}
        visited = {start_node}
        queue = deque([(start_node, 1.0)])  # (node, activation)

        hop = 0
        while queue and hop < max_hops:
            level_size = len(queue)
            hop += 1

            for _ in range(level_size):
                current, current_act = queue.popleft()

                # 遍历出边
                for _, neighbor, edge_data in self.G.edges(current, data=True):
                    if neighbor in visited:
                        continue
                    visited.add(neighbor)
                    edge_weight = edge_data.get("weight", 1.0)
                    new_activation = current_act * decay * edge_weight
                    activations[neighbor] = round(new_activation, 6)
                    queue.append((neighbor, new_activation))

                # 遍历入边（双向传播）
                for neighbor, _, edge_data in self.G.in_edges(current, data=True):
                    if neighbor in visited:
                        continue
                    visited.add(neighbor)
                    edge_weight = edge_data.get("weight", 1.0)
                    new_activation = current_act * decay * edge_weight
                    activations[neighbor] = round(new_activation, 6)
                    queue.append((neighbor, new_activation))

        logger.debug(
            f"BFS 激活: 起点={start_node}, "
            f"深度={hop}/{max_hops}, "
            f"激活节点数={len(activations)}"
        )
        return activations

    def bfs_activate_multi(
        self,
        seed_weights: dict[str, float],
        max_hops: int = 3,
        decay: float = 0.6,
    ) -> tuple[dict[str, float], dict[str, int]]:
        """Spread each seed along its strongest shortest path to each other node.

        Both edge directions are traversable. Competing edges and equal-length
        paths keep the largest contribution. Later layers cannot revisit a node,
        so cycles never add activation from the same seed twice. Distances
        describe the graph topology even where a zero edge blocks activation.
        """
        seeds = {
            node: weight for node, weight in sorted(seed_weights.items())
            if self.G.has_node(node) and 0.0 < weight <= 1.0
        }
        activations: dict[str, float] = {}
        min_hops = dict.fromkeys(seeds, 0)
        decay = max(0.0, min(decay, 1.0))

        for seed, weight in seeds.items():
            frontier = {seed: weight}
            visited = {seed}
            for hop in range(1, max_hops + 1):
                next_frontier: dict[str, float] = {}
                for node, activation in frontier.items():
                    for neighbors in (self.G.succ[node], self.G.pred[node]):
                        for neighbor, edge in neighbors.items():
                            if neighbor in visited:
                                continue
                            edge_weight = max(0.0, min(edge.get("weight", 1.0), 1.0))
                            contribution = activation * decay * edge_weight
                            next_frontier[neighbor] = max(next_frontier.get(neighbor, 0.0), contribution)
                if not next_frontier:
                    break
                visited.update(next_frontier)
                frontier = dict(sorted(next_frontier.items()))
                for node, contribution in frontier.items():
                    min_hops[node] = min(min_hops.get(node, hop), hop)
                    if contribution > 0:
                        activations[node] = min(1.0, activations.get(node, 0.0) + contribution)

        return activations, min_hops

    def get_graph_stats(self) -> dict:
        """图谱统计信息"""
        return {
            "node_count": self.G.number_of_nodes(),
            "edge_count": self.G.number_of_edges(),
            "avg_degree": sum(dict(self.G.degree()).values()) / max(1, self.G.number_of_nodes()),
            "density": nx.density(self.G),
            "is_dag": nx.is_directed_acyclic_graph(self.G),
        }

    def export_to_json(self) -> dict:
        """导出为 JSON 序列化格式（用于持久化）"""
        return {
            "nodes": [
                {"id": n, **d} for n, d in self.G.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **d}
                for u, v, d in self.G.edges(data=True)
            ],
        }

    @classmethod
    def from_json(cls, data: dict) -> "MemoryGraph":
        """从 JSON 反序列化恢复图谱"""
        graph = cls()
        for node_data in data.get("nodes", []):
            node_id = node_data.pop("id")
            graph.G.add_node(node_id, **node_data)
        for edge_data in data.get("edges", []):
            source = edge_data.pop("source")
            target = edge_data.pop("target")
            relation = edge_data.pop("relation", cls.EDGE_RELATED)
            weight = edge_data.pop("weight", 1.0)
            graph.G.add_edge(source, target, relation=relation, weight=weight, **edge_data)
        return graph
