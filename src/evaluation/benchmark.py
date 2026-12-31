"""
模块 H2: BenchmarkRunner — 公开基准评测运行器

支持的基准数据集：
  - LoCoMo (Long Context Memory Operations)
  - LongMemEval-S (简化版)

评测指标：
  - Recall@K (召回率)
  - MRR (Mean Reciprocal Rank)
  - NDCG (归一化折损累积增益)
  - Token 效率 (token/正确回忆)

设计原则：
  - 基准加载与评测逻辑解耦
  - 支持自定义基准格式
  - 结果可导出为 JSON / CSV
"""

from __future__ import annotations

import json
import csv
import logging
import math
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkMetrics:
    """单次评测的指标集"""
    dataset_name: str = ""
    method_name: str = ""
    recall_at_1: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0          # Mean Reciprocal Rank
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    token_efficiency: float = 0.0   # token/正确回忆
    avg_latency_ms: float = 0.0     # 平均延迟
    total_queries: int = 0
    timestamp: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["recall_at_1"] = round(d["recall_at_1"], 4)
        d["recall_at_5"] = round(d["recall_at_5"], 4)
        d["recall_at_10"] = round(d["recall_at_10"], 4)
        d["mrr"] = round(d["mrr"], 4)
        d["ndcg_at_5"] = round(d["ndcg_at_5"], 4)
        d["ndcg_at_10"] = round(d["ndcg_at_10"], 4)
        d["token_efficiency"] = round(d["token_efficiency"], 2)
        d["avg_latency_ms"] = round(d["avg_latency_ms"], 2)
        return d


@dataclass
class QuerySample:
    """单个评测样本"""
    sample_id: str = ""
    query: str = ""
    ground_truth_ids: list[str] = field(default_factory=list)   # 正确答案的记忆 ID 列表
    context: str = ""           # 前文上下文（可选）
    difficulty: str = "medium"  # easy | medium | hard


class BenchmarkRunner:
    """
    基准评测运行器

    用法:
        runner = BenchmarkRunner("config/evaluation.yaml")
        metrics = runner.run_benchmark(retriever=my_retriever, dataset="locomo")
        print(metrics.to_dict())
    """

    def __init__(self, config_path: str = ""):
        # 解析配置文件路径
        from pathlib import Path as _Path
        if not config_path:
            project_root = _Path(__file__).parent.parent.parent  # src/evaluation/ → 项目根
            config_path = str(project_root / "config" / "evaluation.yaml")
        elif not _Path(config_path).is_absolute():
            project_root = _Path(__file__).parent.parent.parent
            config_path = str(project_root / config_path)

        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.datasets_dir = Path(self.cfg.get("datasets_dir", "data/benchmarks"))
        self.output_dir = Path(self.cfg.get("output_dir", "output/evaluations"))

    def load_dataset(self, name: str, retriever=None) -> list[QuerySample]:
        """
        加载基准数据集

        Args:
            name: 数据集名称 ("builtin" | "locomo" | "longmemeval_s" | "custom")
            retriever: HybridRetriever 实例（用于 builtin 数据集注入测试数据）

        Returns:
            QuerySample 列表
        """
        # "builtin" 数据集：注入测试数据到存储，返回基于真实 ID 的样本
        if name.lower() in ["builtin", "extended"] and retriever:
            logger.info(f"使用内置数据集 {name}：注入测试数据到存储...")
            samples = self._inject_benchmark_data(retriever, dataset=name.lower())
            logger.info(f"内置数据集就绪: {len(samples)} 条样本")
            return samples

        file_map = {
            "builtin": "builtin_samples.jsonl",
            "locomo": "locomo_samples.jsonl",
            "longmemeval_s": "longmemeval_s.jsonl",
            "custom": "custom_benchmark.jsonl",
        }

        filename = file_map.get(name.lower())
        if filename is None:
            filename = f"{name}.jsonl"
        filepath = self.datasets_dir / filename

        if not filepath or not filepath.exists():
            logger.warning(f"数据集文件不存在: {filepath}")
            if retriever and name.lower() == "builtin":
                logger.info("尝试使用内置数据集注入...")
                return self._inject_benchmark_data(retriever)
            return []

        samples = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    samples.append(QuerySample(
                        sample_id=obj.get("sample_id", f"s_{line_num}"),
                        query=obj.get("query", ""),
                        ground_truth_ids=obj.get("ground_truth_ids", []),
                        context=obj.get("context", ""),
                        difficulty=obj.get("difficulty", "medium"),
                    ))
                except json.JSONDecodeError as e:
                    logger.warning(f"第 {line_num} 行解析失败: {e}")

        logger.info(f"加载数据集 {name}: {len(samples)} 条样本")
        return samples

    def run_benchmark(
        self,
        retriever,
        dataset_name: str = "locomo",
        method_name: str = "hybrid_default",
        k_values: list[int] = None,
        samples: Optional[list[QuerySample]] = None,
    ) -> BenchmarkMetrics:
        """
        运行完整基准评测

        Args:
            retriever: HybridRetriever 实例（需已绑定组件）
            dataset_name: 数据集名称
            method_name: 方法标识名（用于记录）
            k_values: 计算 Recall@K 的 K 值列表
            samples: 预加载的样本列表（若提供则跳过 load_dataset）

        Returns:
            BenchmarkMetrics 完整指标
        """
        k_values = k_values or [1, 5, 10]
        if samples is None:
            samples = self.load_dataset(dataset_name, retriever=retriever)

        if not samples:
            logger.error("数据集为空，无法评测")
            return BenchmarkMetrics(dataset_name=dataset_name, method_name=method_name)

        # 逐样本评测
        recalls = {k: [] for k in k_values}
        reciprocal_ranks = []
        ndcg_scores = {k: [] for k in [5, 10]}
        latencies = []
        total_tokens = 0
        correct_recalls = 0

        for sample in samples:
            start_time = time.monotonic()

            try:
                results = retriever.retrieve(sample.query, top_k=50, final_k=max(k_values))
            except Exception as e:
                logger.warning(f"查询失败 ({sample.sample_id}): {e}")
                continue

            latency_ms = (time.monotonic() - start_time) * 1000
            latencies.append(latency_ms)

            # 提取命中 ID
            hit_ids = [r.memory_id for r in results]

            # Recall@K
            truth_set = set(sample.ground_truth_ids)
            for k in k_values:
                hits_k = len(truth_set & set(hit_ids[:k]))
                recalls[k].append(hits_k / len(truth_set) if truth_set else 0)

            # MRR
            rr = 0.0
            for rank, rid in enumerate(hit_ids, 1):
                if rid in truth_set:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)

            # NDCG@K
            for k in [5, 10]:
                ndcg = self._compute_ndcg(hit_ids[:k], truth_set, k)
                ndcg_scores[k].append(ndcg)

            # Token 效率（近似：用结果数量估算）
            total_tokens += len(results) * 50  # 每条约 50 token
            if any(rid in truth_set for rid in hit_ids):
                correct_recalls += 1

        # 汇总指标
        n = len(samples) if samples else 1
        metrics = BenchmarkMetrics(
            dataset_name=dataset_name,
            method_name=method_name,
            recall_at_1=sum(recalls.get(1, [])) / n,
            recall_at_5=sum(recalls.get(5, [])) / n,
            recall_at_10=sum(recalls.get(10, [])) / n,
            mrr=sum(reciprocal_ranks) / n if reciprocal_ranks else 0,
            ndcg_at_5=sum(ndcg_scores.get(5, [])) / n,
            ndcg_at_10=sum(ndcg_scores.get(10, [])) / n,
            token_efficiency=total_tokens / max(1, correct_recalls),
            avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0,
            total_queries=n,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        logger.info(
            f"评测完成 [{method_name}@{dataset_name}]: "
            f"R@1={metrics.recall_at_1:.3f} R@5={metrics.recall_at_5:.3f} "
            f"R@10={metrics.recall_at_10:.3f} MRR={metrics.mrr:.3f}"
        )

        # 自动保存结果
        self.save_metrics(metrics)

        return metrics

    def run_ablation_study(
        self,
        retriever,
        dataset_name: str = "builtin",
    ) -> list[BenchmarkMetrics]:
        """
        运行消融实验 —— 逐个关闭信号并对比性能

        Returns:
            各消融配置下的指标列表
        """
        ablation_configs = [
            ("full", []),                                    # 全部开启
            ("no_semantic", ["semantic"]),                   # 关闭语义
            ("no_recency", ["recency"]),                     # 关闭时间
            ("no_importance", ["importance"]),               # 关闭重要性
            ("no_graph", ["graph_activation"]),              # 关闭图激活
            ("no_bm25", ["bm25"]),                            # 关闭关键词
            ("only_semantic", ["recency", "importance", "graph_activation", "bm25"]),  # 仅语义
        ]

        results = []
        original_weights = None

        # 先注入一次基准数据，后续所有配置共用同一批样本（避免重复注入）
        samples = self.load_dataset(dataset_name, retriever=retriever)

        for config_name, disabled_signals in ablation_configs:
            logger.info(f"消融配置: {config_name} (关闭: {disabled_signals})")

            # 应用消融设置
            retriever.set_ablation(disable_signals=disabled_signals)

            # 运行评测（传入预加载的 samples，不再重复注入）
            metrics = self.run_benchmark(
                retriever=retriever,
                dataset_name=dataset_name,
                method_name=f"ablation_{config_name}",
                samples=samples,
            )
            results.append(metrics)

        # 恢复原始配置
        retriever.set_ablation(disable_signals=[])

        # 保存消融对比表
        self._save_ablation_table(results)

        return results

    def save_metrics(self, metrics: BenchmarkMetrics, filename: Optional[str] = None):
        """保存评测结果到 JSON 文件"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        fname = filename or f"benchmark_{metrics.method_name}_{ts}.json"
        filepath = self.output_dir / fname

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(metrics.to_dict(), f, ensure_ascii=False, indent=2)

        logger.info(f"评测结果已保存: {filepath}")

    def export_csv(self, metrics_list: list[BenchmarkMetrics], filename: str = "comparison.csv"):
        """导出多个评测结果为 CSV 对比表"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.output_dir / filename

        fieldnames = [
            "dataset_name", "method_name", "recall_at_1", "recall_at_5",
            "recall_at_10", "mrr", "ndcg_at_5", "ndcg_at_10",
            "token_efficiency", "avg_latency_ms", "total_queries", "timestamp",
        ]

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for m in metrics_list:
                writer.writerow(m.to_dict())

        logger.info(f"CSV 对比表已导出: {filepath}")
        return filepath

    # ----------------------------------------------------------
    # 内部方法
    # ----------------------------------------------------------

    @staticmethod
    def _compute_ndcg(hit_ids: list[str], truth_set: set[str], k: int) -> float:
        """计算 NDCG@K"""
        dcg = 0.0
        for i, rid in enumerate(hit_ids):
            rel = 1.0 if rid in truth_set else 0.0
            dcg += rel / math.log2(i + 2)  # i+2 因为从 1 开始

        # Ideal DCG
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(truth_set), k)))

        return dcg / idcg if idcg > 0 else 0.0

    def _inject_benchmark_data(self, retriever, dataset: str = "builtin") -> list[QuerySample]:
        """向存储中注入预设测试数据，返回基于真实 ID 的查询样本"""
        from ..memory.storage import MemoryEntry

        store = getattr(retriever, '_store', None)
        embedder = getattr(retriever, '_embedder', None)
        graph = getattr(retriever, '_graph', None)

        if not store or not embedder:
            logger.warning("内置基准需要绑定 store 和 embedder，回退到空样本")
            return []

        # 预设测试数据（按数据集分组）
        _all_test_data = {
            "builtin": [
                ("我想在2027年考上211大学的研究生", ["目标", "考研"], 9),
                ("我平时喜欢用Python写代码，也学过Rust", ["偏好", "编程"], 7),
                ("我每天早上6点起床背单词，晚上复习数学", ["习惯", "作息"], 6),
                ("我本科是计算机专业，想通过考研提升学历", ["身份", "教育"], 8),
                ("我喜欢看科幻电影和读技术博客", ["偏好", "兴趣"], 5),
                ("计划暑假完成这个记忆系统项目", ["计划", "项目"], 8),
                ("导师建议多读MemGPT和MemoryBank论文", ["建议", "学习"], 7),
                ("复试时需要展示项目的创新点", ["目标", "复试"], 8),
            ],
            "extended": [
                ("我每周打三次篮球，周末还去游泳", ["运动", "爱好"], 6),
                ("我觉得AI会在未来十年改变很多行业", ["AI", "观点"], 7),
                ("最近在读《人类简史》和技术类书籍", ["阅读", "学习"], 5),
                ("我在一家互联网公司做软件开发", ["工作", "职业"], 8),
                ("五年内想成为技术专家，带自己的团队", ["职业规划", "目标"], 9),
                ("我喜欢听古典音乐和轻音乐放松", ["音乐", "爱好"], 4),
                ("考研英语每天背100个单词，做两篇阅读", ["英语", "学习"], 7),
                ("参与过电商平台和推荐系统的开发", ["项目", "技术"], 8),
                ("早上7点起床，晚上11点睡觉，午休30分钟", ["作息", "习惯"], 5),
                ("深度学习主要用PyTorch，做过图像分类项目", ["深度学习", "技术"], 8),
            ],
        }
        test_data = _all_test_data.get(dataset, _all_test_data["builtin"])

        samples = []
        for content, tags, importance in test_data:
            # 计算向量
            vec = embedder.encode(content)
            embedding = vec.tolist() if hasattr(vec, 'tolist') else list(vec)

            # 创建记忆条目
            entry = MemoryEntry(
                content=content,
                layer="episodic",
                importance=float(importance),
                embedding=embedding,
                tags=tags + ["conv:benchmark"],
                keywords=tags,
            )
            mem_id = store.add(entry)

            # 添加到图谱并建链
            if graph:
                graph.add_node(mem_id, {"content": content[:40]})
                # 与上一个节点建链（形成链条）
                if samples:
                    graph.add_link(samples[-1], mem_id, graph.EDGE_RELATED, weight=0.8)

            samples.append(mem_id)

        # 构建查询样本（使用真实 ID）
        _builtin_queries = [
            ("builtin_001", "目标院校是什么？", "用户在讨论考研规划", "easy"),
            ("builtin_002", "喜欢的编程语言？", "用户提到技术栈", "easy"),
            ("builtin_003", "学习时间安排", "用户描述日常作息", "medium"),
            ("builtin_004", "考研动机", "深层原因询问", "hard"),
            ("builtin_005", "用户的本科专业是什么？", "用户提到教育背景", "easy"),
            ("builtin_006", "用户有什么兴趣爱好？", "用户提到个人兴趣", "medium"),
            ("builtin_007", "暑假有什么计划？", "用户提到近期安排", "medium"),
            ("builtin_008", "复试需要展示什么？", "用户讨论复试准备", "hard"),
        ]
        _extended_queries = [
            ("ext_001", "用户最喜欢的运动是什么？", "用户提到运动爱好", "easy"),
            ("ext_002", "用户对人工智能的看法", "用户讨论技术趋势", "medium"),
            ("ext_003", "用户最近在读什么书？", "用户提到阅读习惯", "easy"),
            ("ext_004", "用户的工作经验", "用户提到职业背景", "medium"),
            ("ext_005", "用户未来五年的职业规划", "用户讨论长期目标", "hard"),
            ("ext_006", "用户喜欢的音乐类型", "用户提到音乐品味", "easy"),
            ("ext_007", "用户对考研英语的准备情况", "用户讨论英语复习", "medium"),
            ("ext_008", "用户参加过哪些项目？", "用户提到项目经历", "hard"),
            ("ext_009", "用户的作息时间", "用户描述日常生活", "easy"),
            ("ext_010", "用户对深度学习的了解程度", "用户讨论技术能力", "hard"),
        ]
        _query_map = {"builtin": _builtin_queries, "extended": _extended_queries}
        queries = _query_map.get(dataset, _builtin_queries)
        return [
            QuerySample(
                sample_id=sid, query=q, ground_truth_ids=[samples[i]],
                context=ctx, difficulty=d,
            ) for i, (sid, q, ctx, d) in enumerate(queries)
        ]

    def _save_ablation_table(self, results: list[BenchmarkMetrics]):
        """保存消融实验对比 Markdown 表格"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.output_dir / "ablation_comparison.md"

        lines = [
            "# 消融实验对比\n",
            "| 配置 | R@1 | R@5 | R@10 | MRR | NDCG@5 | NDCG@10 |",
            "|------|-----|-----|------|-----|--------|---------|",
        ]
        for m in results:
            lines.append(
                f"| {m.method_name} | "
                f"{m.recall_at_1:.3f} | {m.recall_at_5:.3f} | "
                f"{m.recall_at_10:.3f} | {m.mrr:.3f} | "
                f"{m.ndcg_at_5:.3f} | {m.ndcg_at_10:.3f} |"
            )

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"消融对比表已保存: {filepath}")
