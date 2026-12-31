"""
模块 H2: BenchmarkRunner — 科研级基准评测与消融实验运行器

支持的基准数据集：
  - builtin / extended（轻量内置快速验证集）
  - chinese_longmem（90天中文长期记忆五信号高区分度评测集）
  - locomo_subset（LoCoMo 风格长程多会话评测子集）
  - locomo_official（官方 ACL 2024 Snap Research LoCoMo 公开多会话真实对话子集）
  - 自定义 JSON / JSONL 评测集

评测指标：
  - Recall@1 / Recall@5 / Recall@10
  - MRR (Mean Reciprocal Rank)
  - NDCG@5 / NDCG@10
  - Token 效率与平均检索延迟 (ms)
  - 按查询类别统计的 category_breakdown

设计原则：
  - 强制临时沙箱隔离（不污染生产 data/chroma 与 data/memory_graph.json）
  - 完整 8 组基线与单信号消融矩阵（含纯向量与纯 BM25 独立基线）
  - 保持对旧数据集与既有调用签名的完全向后兼容
"""

from __future__ import annotations

import copy
import csv
import gc
import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional

import yaml

from ..memory.forgetting import ForgettingMechanism
from ..memory.graph import MemoryGraph
from ..memory.storage import MemoryEntry, MemoryStore
from ..retrieval.hybrid import HybridRetriever, RetrievalResult

logger = logging.getLogger(__name__)

_SIGNAL_WEIGHT_ATTRS: dict[str, str] = {
    "semantic": "alpha",
    "recency": "beta",
    "importance": "gamma",
    "graph_activation": "delta",
    "bm25": "epsilon",
}

# 完整科研级 8 组消融与基线矩阵：(config_name, method_name, disabled_signals, mode)
FULL_ABLATION_MATRIX: list[tuple[str, str, list[str], str]] = [
    ("full", "ablation_full", [], "hybrid"),
    ("no_semantic", "ablation_no_semantic", ["semantic"], "hybrid"),
    ("no_recency", "ablation_no_recency", ["recency"], "hybrid"),
    ("no_importance", "ablation_no_importance", ["importance"], "hybrid"),
    ("no_graph", "ablation_no_graph", ["graph_activation"], "hybrid"),
    ("no_bm25", "ablation_no_bm25", ["bm25"], "hybrid"),
    (
        "baseline_vector_only",
        "baseline_vector_only",
        ["recency", "importance", "graph_activation", "bm25"],
        "hybrid",
    ),
    ("baseline_bm25_only", "baseline_bm25_only", [], "bm25_only"),
]

# 向后兼容的旧版 7 组消融矩阵（仅用于旧版 builtin 直接调用 run_ablation_study）
LEGACY_ABLATION_MATRIX: list[tuple[str, str, list[str], str]] = [
    ("full", "ablation_full", [], "hybrid"),
    ("no_semantic", "ablation_no_semantic", ["semantic"], "hybrid"),
    ("no_recency", "ablation_no_recency", ["recency"], "hybrid"),
    ("no_importance", "ablation_no_importance", ["importance"], "hybrid"),
    ("no_graph", "ablation_no_graph", ["graph_activation"], "hybrid"),
    ("no_bm25", "ablation_no_bm25", ["bm25"], "hybrid"),
    (
        "only_semantic",
        "ablation_only_semantic",
        ["recency", "importance", "graph_activation", "bm25"],
        "hybrid",
    ),
]


# 三阶段演进对比的固定数据集与阶段定义（与 API 契约及 Markdown 报告保持一致）
EVOLUTION_DATASETS: tuple[tuple[str, str], ...] = (
    ("chinese_longmem", "中文长期记忆基准"),
    ("locomo_official", "官方 ACL 2024 LoCoMo 子集"),
    ("locomo_subset", "LoCoMo 兼容结构化子集"),
)

EVOLUTION_STAGES: tuple[tuple[str, str, Optional[str]], ...] = (
    ("pre_calibration", "基线版（校准前）", "pre_calibration"),
    ("stage1_cosine_gate", "一阶段（零截断+门控）", "stage1_cosine_gate"),
    ("stage2_bm25_saturation", "二阶段（+BM25饱和）", None),
)


def _parse_evolution_stage(
    suite_path: Path,
    expected_parent: Path,
    stage_key: str,
    stage_label: str,
) -> Optional[tuple[dict[str, Any], int]]:
    """安全解析单个阶段消融套件 JSON，返回 (stage_metric_dict, num_queries) 或 None。"""
    if suite_path.is_symlink() or not suite_path.is_file():
        return None
    try:
        if suite_path.resolve().parent != expected_parent:
            return None
        if suite_path.stat().st_size > 8 * 1024 * 1024:
            logger.warning("演进快照文件过大，已跳过: %s", suite_path)
            return None

        def _reject_constant(value: str) -> None:
            raise ValueError(f"非法 JSON 常量: {value}")

        payload = json.loads(suite_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        logger.warning("解析演进快照失败 (%s): %s", suite_path, exc)
        return None

    if not isinstance(payload, dict):
        return None
    raw_ablations = payload.get("ablations")
    if not isinstance(raw_ablations, list):
        return None

    by_method: dict[str, dict[str, Any]] = {}
    for item in raw_ablations:
        if isinstance(item, dict) and isinstance(item.get("method_name"), str):
            by_method[item["method_name"]] = item

    full = by_method.get("ablation_full")
    no_bm25 = by_method.get("ablation_no_bm25")
    vec = by_method.get("baseline_vector_only") or by_method.get("ablation_only_semantic")
    bm25 = by_method.get("baseline_bm25_only")
    if not (full and no_bm25 and vec and bm25):
        logger.warning("演进快照缺少必要消融组，已跳过: %s", suite_path)
        return None

    try:
        stage_data: dict[str, Any] = {
            "stage": stage_key,
            "label": stage_label,
            "ablation_full_mrr": float(full["mrr"]),
            "ablation_full_r1": float(full["recall_at_1"]),
            "ablation_full_r5": float(full["recall_at_5"]),
            "ablation_full_ndcg5": float(full["ndcg_at_5"]),
            "ablation_no_bm25_mrr": float(no_bm25["mrr"]),
            "baseline_vector_mrr": float(vec["mrr"]),
            "baseline_bm25_mrr": float(bm25["mrr"]),
        }
        numeric_values = [
            stage_data["ablation_full_mrr"],
            stage_data["ablation_full_r1"],
            stage_data["ablation_full_r5"],
            stage_data["ablation_full_ndcg5"],
            stage_data["ablation_no_bm25_mrr"],
            stage_data["baseline_vector_mrr"],
            stage_data["baseline_bm25_mrr"],
        ]
        if not all(math.isfinite(v) for v in numeric_values):
            return None
        num_queries = int(full.get("num_queries", full.get("total_queries", 0)))
        if num_queries <= 0 and isinstance(payload.get("summary"), dict):
            num_queries = int(payload["summary"].get("num_queries", 0))
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("演进快照指标字段异常 (%s): %s", suite_path, exc)
        return None

    return stage_data, num_queries


def collect_evolution_snapshots(eval_dir: Path) -> list[dict[str, Any]]:
    """按固定数据集与三阶段顺序扫描只读快照目录，返回结构化演进对比列表。"""
    root = eval_dir.resolve()
    if not root.is_dir():
        return []

    datasets: list[dict[str, Any]] = []
    for dataset_key, dataset_label in EVOLUTION_DATASETS:
        stages: list[dict[str, Any]] = []
        num_queries = 0
        for stage_key, stage_label, subdir in EVOLUTION_STAGES:
            parent = (root / subdir).resolve() if subdir else root
            if subdir and (not parent.is_dir() or parent.parent != root):
                continue
            suite_path = parent / f"ablation_suite_{dataset_key}.json"
            parsed = _parse_evolution_stage(suite_path, parent, stage_key, stage_label)
            if parsed is None:
                continue
            stage_metric, stage_queries = parsed
            stages.append(stage_metric)
            if stage_queries > 0:
                num_queries = stage_queries

        if stages:
            datasets.append(
                {
                    "dataset": dataset_key,
                    "label": dataset_label,
                    "num_queries": num_queries,
                    "stages": stages,
                }
            )
    return datasets


@contextmanager
def isolated_temp_directory(prefix: str = "longmem-benchmark-") -> Iterator[Path]:
    """创建临时目录并在退出时重试清理（兼容 Windows 下 SQLite 句柄延迟释放）。"""
    temporary = TemporaryDirectory(prefix=prefix)
    try:
        yield Path(temporary.name)
    finally:
        gc.collect()
        for attempt in range(12):
            try:
                temporary.cleanup()
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {32, 33} or attempt == 11:
                    raise
                gc.collect()
                time.sleep(0.05 * (attempt + 1))


def _close_store_safely(store: Optional[MemoryStore]) -> None:
    """安全释放 ChromaDB 客户端及其底层 SQLite 句柄。"""
    if store is None:
        return
    try:
        client = getattr(store, "client", None)
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()
    except Exception as exc:
        logger.warning("关闭临时 ChromaDB 客户端失败: %s", exc)
    collections = getattr(store, "collections", None)
    if isinstance(collections, dict):
        collections.clear()


class _BM25OnlyRetriever:
    """纯 BM25 词法检索基线包装器：严格仅由 BM25 召回与排序，不混入向量候选。"""

    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        final_k: int = 10,
    ) -> list[RetrievalResult]:
        """仅基于活跃记忆的 BM25 索引执行召回与排序。"""
        sync_fn = getattr(self._retriever, "_sync_bm25_index", None)
        if callable(sync_fn):
            sync_fn()
        bm25 = getattr(self._retriever, "_bm25", None)
        store = getattr(self._retriever, "_store", None)
        if bm25 is None or store is None:
            return []

        limit = final_k if final_k and final_k > 0 else 10
        scores = bm25.score(query, top_k=limit)
        results: list[RetrievalResult] = []
        for doc_id, score in scores.items():
            entry = store.get(doc_id)
            if entry is None or entry.status != "active":
                continue
            results.append(
                RetrievalResult(
                    memory_id=entry.id,
                    content=entry.content,
                    layer=entry.layer,
                    score_bm25=float(score),
                    final_score=float(score),
                    importance_raw=entry.importance,
                    retrievability=entry.retrievability,
                )
            )
            if len(results) >= limit:
                break
        return results


@dataclass
class BenchmarkMetrics:
    """单次评测的完整指标集（含分维度 category_breakdown）。"""

    dataset_name: str = ""
    method_name: str = ""
    recall_at_1: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    token_efficiency: float = 0.0
    avg_latency_ms: float = 0.0
    total_queries: int = 0
    timestamp: str = ""
    category_breakdown: dict[str, dict[str, float | int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可导出 JSON 的字典（含 num_queries 与 category_breakdown）。"""
        d = asdict(self)
        d["recall_at_1"] = round(float(d["recall_at_1"]), 4)
        d["recall_at_5"] = round(float(d["recall_at_5"]), 4)
        d["recall_at_10"] = round(float(d["recall_at_10"]), 4)
        d["mrr"] = round(float(d["mrr"]), 4)
        d["ndcg_at_5"] = round(float(d["ndcg_at_5"]), 4)
        d["ndcg_at_10"] = round(float(d["ndcg_at_10"]), 4)
        d["token_efficiency"] = round(float(d["token_efficiency"]), 2)
        d["avg_latency_ms"] = round(float(d["avg_latency_ms"]), 2)
        d["num_queries"] = int(self.total_queries)

        rounded_breakdown: dict[str, dict[str, float | int]] = {}
        for category, stats in (self.category_breakdown or {}).items():
            rounded_breakdown[category] = {
                "num_queries": int(stats.get("num_queries", 0)),
                "recall_at_1": round(float(stats.get("recall_at_1", 0.0)), 4),
                "recall_at_5": round(float(stats.get("recall_at_5", 0.0)), 4),
                "recall_at_10": round(float(stats.get("recall_at_10", 0.0)), 4),
                "mrr": round(float(stats.get("mrr", 0.0)), 4),
                "ndcg_at_5": round(float(stats.get("ndcg_at_5", 0.0)), 4),
                "ndcg_at_10": round(float(stats.get("ndcg_at_10", 0.0)), 4),
                "avg_latency_ms": round(float(stats.get("avg_latency_ms", 0.0)), 2),
            }
        d["category_breakdown"] = rounded_breakdown
        return d


@dataclass
class QuerySample:
    """单个评测查询样本。"""

    sample_id: str = ""
    query: str = ""
    ground_truth_ids: list[str] = field(default_factory=list)
    context: str = ""
    difficulty: str = "medium"
    category: str = "general"


class BenchmarkRunner:
    """
    基准评测与消融实验运行器

    用法:
        runner = BenchmarkRunner("config/evaluation.yaml")
        results = runner.run_isolated_ablation(embedder=my_embedder, dataset_name="chinese_longmem")
    """

    def __init__(self, config_path: str = "") -> None:
        self._project_root = Path(__file__).parent.parent.parent
        if not config_path:
            resolved_cfg = self._project_root / "config" / "evaluation.yaml"
        elif not Path(config_path).is_absolute():
            resolved_cfg = self._project_root / config_path
        else:
            resolved_cfg = Path(config_path)

        with open(resolved_cfg, "r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f) or {}

        self.datasets_dir = Path(self.cfg.get("datasets_dir", "data/benchmarks"))
        self.output_dir = Path(self.cfg.get("output_dir", "output/evaluations"))

    # ----------------------------------------------------------
    # 数据集解析与加载
    # ----------------------------------------------------------

    def _resolve_dataset_path(self, name: str) -> Path:
        """根据配置和默认映射解析基准数据集文件路径。"""
        key = name.lower()
        datasets_cfg = self.cfg.get("datasets", {})
        if isinstance(datasets_cfg, dict) and key in datasets_cfg:
            configured = datasets_cfg[key].get("data_path")
            if configured:
                cfg_path = Path(configured)
                if cfg_path.is_absolute() or cfg_path.exists():
                    return cfg_path
                project_candidate = self._project_root / cfg_path
                if project_candidate.exists():
                    return project_candidate
                return cfg_path

        file_map = {
            "builtin": "builtin_samples.jsonl",
            "extended": "extended_samples.jsonl",
            "chinese_longmem": "chinese_longmem_eval.json",
            "locomo_subset": "locomo_subset.json",
            "locomo_official": "locomo_official_subset.json",
            "locomo": "locomo_samples.jsonl",
            "longmemeval_s": "longmemeval_s.jsonl",
            "custom": "custom_benchmark.jsonl",
        }
        filename = file_map.get(key, f"{name}.jsonl")
        candidate = self.datasets_dir / filename
        if candidate.exists() or self.datasets_dir.is_absolute():
            return candidate
        project_candidate = self._project_root / self.datasets_dir / filename
        return project_candidate if project_candidate.exists() else candidate

    def load_dataset(
        self,
        name: str,
        retriever: Any = None,
        reference_time: Optional[datetime] = None,
    ) -> list[QuerySample]:
        """
        加载基准数据集；若传入 retriever 则同步注入对应记忆库、图谱边与 BM25 索引。

        Args:
            name: 数据集名称 ("builtin" | "extended" | "chinese_longmem" | "locomo_subset" | ...)
            retriever: HybridRetriever 实例（传入时执行记忆注入）
            reference_time: 计算历史 days_ago 的基准 UTC 时间（默认当前 UTC 时间）

        Returns:
            QuerySample 列表
        """
        if name.lower() in {"builtin", "extended"} and retriever is not None:
            logger.info("使用内置数据集 %s：注入测试数据到存储...", name)
            samples = self._inject_benchmark_data(retriever, dataset=name.lower())
            logger.info("内置数据集就绪: %d 条样本", len(samples))
            return samples

        filepath = self._resolve_dataset_path(name)
        if not filepath.exists():
            logger.warning("数据集文件不存在: %s", filepath)
            if retriever is not None and name.lower() == "builtin":
                logger.info("尝试使用内置数据集注入...")
                return self._inject_benchmark_data(retriever)
            return []

        if filepath.suffix.lower() == ".json":
            return self._load_structured_json_dataset(
                filepath=filepath,
                retriever=retriever,
                reference_time=reference_time,
            )

        samples: list[QuerySample] = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    samples.append(
                        QuerySample(
                            sample_id=obj.get("sample_id", f"s_{line_num}"),
                            query=obj.get("query", ""),
                            ground_truth_ids=list(obj.get("ground_truth_ids", [])),
                            context=obj.get("context", ""),
                            difficulty=obj.get("difficulty", "medium"),
                            category=obj.get("category", "general"),
                        )
                    )
                except json.JSONDecodeError as exc:
                    logger.warning("第 %d 行解析失败: %s", line_num, exc)

        logger.info("加载数据集 %s: %d 条样本", name, len(samples))
        return samples

    def _encode_batch_safe(self, embedder: Any, contents: list[str]) -> list[list[float]]:
        """批量编码记忆文本；当自定义/桩嵌入器仅支持单条字符串时自动平滑回退。"""
        if not contents:
            return []
        try:
            batch_vecs = embedder.encode(contents)
            if hasattr(batch_vecs, "ndim") and batch_vecs.ndim == 2 and len(batch_vecs) == len(contents):
                return [vec.tolist() for vec in batch_vecs]
            if isinstance(batch_vecs, list) and len(batch_vecs) == len(contents) and isinstance(batch_vecs[0], (list, tuple)):
                return [list(vec) for vec in batch_vecs]
        except (TypeError, ValueError, AttributeError):
            pass

        embeddings: list[list[float]] = []
        for text in contents:
            vec = embedder.encode(text)
            embeddings.append(vec.tolist() if hasattr(vec, "tolist") else list(vec))
        return embeddings

    def _load_structured_json_dataset(
        self,
        filepath: Path,
        retriever: Any = None,
        reference_time: Optional[datetime] = None,
    ) -> list[QuerySample]:
        """加载新版结构化 JSON 评测集，并将带历史时间戳的记忆和图谱边写入隔离存储。"""
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        memories_raw: list[dict[str, Any]] = payload.get("memories", [])
        edges_raw: list[dict[str, Any]] = payload.get("edges", [])
        queries_raw: list[dict[str, Any]] = payload.get("queries", [])

        id_map: dict[str, str] = {}
        if retriever is not None:
            store = getattr(retriever, "_store", None)
            embedder = getattr(retriever, "_embedder", None)
            graph = getattr(retriever, "_graph", None)
            forgetting = getattr(retriever, "_forgetting", None)

            if store is None or embedder is None:
                logger.warning("结构化评测集注入需要绑定 store 和 embedder")
            else:
                ref_time = reference_time or datetime.now(timezone.utc)
                if ref_time.tzinfo is None:
                    ref_time = ref_time.replace(tzinfo=timezone.utc)

                contents = [str(item["content"]) for item in memories_raw]
                vectors = self._encode_batch_safe(embedder, contents)

                tau_days = getattr(forgetting, "tau_days", 14.0) if forgetting else 14.0
                boost_factor = getattr(forgetting, "recall_boost_factor", 0.3) if forgetting else 0.3

                for item, embedding in zip(memories_raw, vectors):
                    raw_id = str(item["id"])
                    days_ago = max(0.0, float(item.get("days_ago", 0.0)))
                    recall_count = max(0, int(item.get("recall_count", 0)))

                    if "last_recalled_days_ago" in item and item["last_recalled_days_ago"] is not None:
                        last_recalled_days = float(item["last_recalled_days_ago"])
                    elif recall_count == 0:
                        last_recalled_days = days_ago
                    else:
                        last_recalled_days = max(0.5, days_ago / (1.0 + recall_count))
                    last_recalled_days = min(days_ago, max(0.0, last_recalled_days))

                    created_at = ref_time - timedelta(days=days_ago)
                    recalled_at = ref_time - timedelta(days=last_recalled_days)

                    if "stability" in item and item["stability"] is not None:
                        stability = float(item["stability"])
                    else:
                        stability = round(1.0 * (1.0 + boost_factor * recall_count), 4)

                    if forgetting is not None:
                        retrievability = forgetting.compute_retrievability(last_recalled_days, stability)
                    else:
                        retrievability = math.exp(-last_recalled_days / max(0.01, tau_days * stability))

                    tags = list(item.get("tags", []))
                    if item.get("session_id"):
                        session_tag = f"session:{item['session_id']}"
                        if session_tag not in tags:
                            tags.append(session_tag)

                    entry = MemoryEntry(
                        id=raw_id,
                        content=str(item["content"]),
                        layer=str(item.get("layer", "episodic")),
                        timestamp=created_at.isoformat(),
                        last_recalled=recalled_at.isoformat(),
                        importance=float(item.get("importance", 5.0)),
                        recall_count=recall_count,
                        stability=stability,
                        retrievability=float(retrievability),
                        embedding=embedding,
                        keywords=list(item.get("keywords", item.get("tags", []))),
                        tags=tags,
                        status="active",
                    )
                    stored_id = store.add(entry)
                    id_map[raw_id] = stored_id

                    if graph is not None:
                        graph.add_node(
                            stored_id,
                            {
                                "content": entry.content[:40],
                                "layer": entry.layer,
                                "importance": entry.importance,
                            },
                        )

                if graph is not None:
                    for edge in edges_raw:
                        src = id_map.get(str(edge.get("source", "")))
                        dst = id_map.get(str(edge.get("target", "")))
                        if src and dst and src != dst:
                            graph.add_link(
                                src,
                                dst,
                                relation_type=str(edge.get("relation", graph.EDGE_RELATED)),
                                weight=float(edge.get("weight", 0.85)),
                            )

                sync_bm25 = getattr(retriever, "_sync_bm25_index", None)
                if callable(sync_bm25):
                    sync_bm25()

                logger.info(
                    "已注入结构化评测集 %s: %d 条记忆, %d 条图谱边",
                    filepath.name,
                    len(id_map),
                    len(edges_raw),
                )

        samples: list[QuerySample] = []
        for idx, q in enumerate(queries_raw, 1):
            raw_gt = [str(gid) for gid in q.get("ground_truth_ids", [])]
            mapped_gt = [id_map.get(gid, gid) for gid in raw_gt]
            samples.append(
                QuerySample(
                    sample_id=str(q.get("sample_id", f"q_{idx:03d}")),
                    query=str(q.get("query", "")),
                    ground_truth_ids=mapped_gt,
                    context=str(q.get("context", "")),
                    difficulty=str(q.get("difficulty", "medium")),
                    category=str(q.get("category", "general")),
                )
            )
        return samples

    # ----------------------------------------------------------
    # 隔离沙箱构建
    # ----------------------------------------------------------

    def _build_forgetting_from_config(self, memory_config_path: str = "") -> ForgettingMechanism:
        """从 memory.yaml 读取艾宾浩斯遗忘参数构造独立实例。"""
        if not memory_config_path:
            cfg_path = self._project_root / "config" / "memory.yaml"
        elif not Path(memory_config_path).is_absolute():
            cfg_path = self._project_root / memory_config_path
        else:
            cfg_path = Path(memory_config_path)

        fcfg: dict[str, Any] = {}
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                fcfg = data.get("forgetting", {}) or {}

        return ForgettingMechanism(
            tau_days=float(fcfg.get("tau_days", 14.0)),
            recall_boost_factor=float(fcfg.get("recall_boost_factor", 0.3)),
            archive_threshold=float(fcfg.get("archive_threshold", 0.1)),
        )

    @contextmanager
    def _isolated_retriever(
        self,
        embedder: Any,
        memory_config_path: str = "",
        forgetting: Optional[ForgettingMechanism] = None,
        retriever_template: Optional[HybridRetriever] = None,
    ) -> Iterator[HybridRetriever]:
        """在独立临时目录中构建完全隔离的 ChromaDB + Graph + HybridRetriever，退出时彻底释放资源。"""
        with isolated_temp_directory(prefix="longmem-eval-") as temp_root:
            store: Optional[MemoryStore] = None
            retriever: Optional[HybridRetriever] = None
            try:
                store = MemoryStore(str(temp_root / "chroma"))
                graph = MemoryGraph()
                forgetter = (
                    copy.copy(forgetting)
                    if forgetting is not None
                    else self._build_forgetting_from_config(memory_config_path)
                )
                retriever = HybridRetriever(memory_config_path)
                if retriever_template is not None:
                    for signal, weight_attr in _SIGNAL_WEIGHT_ATTRS.items():
                        setattr(retriever, weight_attr, getattr(retriever_template, weight_attr))
                        setattr(
                            retriever,
                            f"enable_{signal}",
                            getattr(retriever_template, f"enable_{signal}"),
                        )
                    for attr in ("top_k", "final_k", "graph_bfs_max_hops", "graph_decay"):
                        setattr(retriever, attr, getattr(retriever_template, attr))

                retriever.bind_components(
                    store=store,
                    embedder=embedder,
                    graph=graph,
                    forgetting=forgetter,
                )
                yield retriever
            finally:
                if retriever is not None:
                    try:
                        retriever.set_ablation(disable_signals=[])
                    except Exception as exc:
                        logger.warning("恢复检索器消融状态失败: %s", exc)
                    retriever._store = None
                _close_store_safely(store)
                store = None
                retriever = None
                gc.collect()

    # ----------------------------------------------------------
    # 基准评测与消融实验
    # ----------------------------------------------------------

    def run_benchmark(
        self,
        retriever: Any,
        dataset_name: str = "locomo",
        method_name: str = "hybrid_default",
        k_values: Optional[list[int]] = None,
        samples: Optional[list[QuerySample]] = None,
        top_k: int = 20,
        save_report: bool = True,
        reference_time: Optional[datetime] = None,
    ) -> BenchmarkMetrics:
        """
        运行单配置基准评测并汇总总体指标与 category_breakdown。

        Args:
            retriever: HybridRetriever 或兼容 retrieve() 的检索器
            dataset_name: 数据集名称
            method_name: 方法标识名
            k_values: Recall@K 的 K 值列表（默认 [1, 5, 10]）
            samples: 预加载样本（若提供则复用，不再重复注入）
            top_k: 第一阶段候选召回上限
            save_report: 是否自动保存 JSON 指标文件
            reference_time: 注入结构化数据集时的基准 UTC 时间

        Returns:
            BenchmarkMetrics 完整评测结果
        """
        k_values = k_values or [1, 5, 10]
        if samples is None:
            samples = self.load_dataset(
                dataset_name,
                retriever=retriever,
                reference_time=reference_time,
            )

        if not samples:
            logger.error("数据集为空，无法评测: %s", dataset_name)
            return BenchmarkMetrics(dataset_name=dataset_name, method_name=method_name)

        recalls: dict[int, list[float]] = {k: [] for k in k_values}
        reciprocal_ranks: list[float] = []
        ndcg_scores: dict[int, list[float]] = {k: [] for k in (5, 10)}
        latencies: list[float] = []
        total_tokens = 0
        correct_recalls = 0

        cat_buckets: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {
                "r1": [],
                "r5": [],
                "r10": [],
                "mrr": [],
                "ndcg5": [],
                "ndcg10": [],
                "latency": [],
            }
        )

        final_k = max(k_values)
        for sample in samples:
            start_time = time.monotonic()
            try:
                results = retriever.retrieve(sample.query, top_k=top_k, final_k=final_k)
            except Exception as exc:
                logger.warning("查询失败 (%s): %s", sample.sample_id, exc)
                continue

            latency_ms = (time.monotonic() - start_time) * 1000.0
            latencies.append(latency_ms)

            hit_ids = [r.memory_id for r in results]
            truth_set = set(sample.ground_truth_ids)

            sample_recalls: dict[int, float] = {}
            for k in k_values:
                hits_k = len(truth_set & set(hit_ids[:k]))
                val = hits_k / len(truth_set) if truth_set else 0.0
                recalls[k].append(val)
                sample_recalls[k] = val

            rr = 0.0
            for rank, rid in enumerate(hit_ids, 1):
                if rid in truth_set:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)

            ndcg5 = self._compute_ndcg(hit_ids[:5], truth_set, 5)
            ndcg10 = self._compute_ndcg(hit_ids[:10], truth_set, 10)
            ndcg_scores[5].append(ndcg5)
            ndcg_scores[10].append(ndcg10)

            total_tokens += len(results) * 50
            if any(rid in truth_set for rid in hit_ids):
                correct_recalls += 1

            bucket = cat_buckets[sample.category or "general"]
            bucket["r1"].append(sample_recalls.get(1, 0.0))
            bucket["r5"].append(sample_recalls.get(5, 0.0))
            bucket["r10"].append(sample_recalls.get(10, 0.0))
            bucket["mrr"].append(rr)
            bucket["ndcg5"].append(ndcg5)
            bucket["ndcg10"].append(ndcg10)
            bucket["latency"].append(latency_ms)

        n = len(samples)
        category_breakdown: dict[str, dict[str, float | int]] = {}
        for category, bucket in sorted(cat_buckets.items()):
            cnt = len(bucket["mrr"])
            if cnt == 0:
                continue
            category_breakdown[category] = {
                "num_queries": cnt,
                "recall_at_1": sum(bucket["r1"]) / cnt,
                "recall_at_5": sum(bucket["r5"]) / cnt,
                "recall_at_10": sum(bucket["r10"]) / cnt,
                "mrr": sum(bucket["mrr"]) / cnt,
                "ndcg_at_5": sum(bucket["ndcg5"]) / cnt,
                "ndcg_at_10": sum(bucket["ndcg10"]) / cnt,
                "avg_latency_ms": sum(bucket["latency"]) / cnt,
            }

        metrics = BenchmarkMetrics(
            dataset_name=dataset_name,
            method_name=method_name,
            recall_at_1=sum(recalls.get(1, [])) / n,
            recall_at_5=sum(recalls.get(5, [])) / n,
            recall_at_10=sum(recalls.get(10, [])) / n,
            mrr=sum(reciprocal_ranks) / n if reciprocal_ranks else 0.0,
            ndcg_at_5=sum(ndcg_scores.get(5, [])) / n,
            ndcg_at_10=sum(ndcg_scores.get(10, [])) / n,
            token_efficiency=total_tokens / max(1, correct_recalls),
            avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
            total_queries=n,
            timestamp=datetime.now(timezone.utc).isoformat(),
            category_breakdown=category_breakdown,
        )

        logger.info(
            "评测完成 [%s@%s]: R@1=%.3f R@5=%.3f R@10=%.3f MRR=%.3f NDCG@5=%.3f",
            method_name,
            dataset_name,
            metrics.recall_at_1,
            metrics.recall_at_5,
            metrics.recall_at_10,
            metrics.mrr,
            metrics.ndcg_at_5,
        )

        if save_report:
            self.save_metrics(metrics)

        return metrics

    def run_ablation_study(
        self,
        retriever: HybridRetriever,
        dataset_name: str = "builtin",
        k_values: Optional[list[int]] = None,
        samples: Optional[list[QuerySample]] = None,
        include_baselines: Optional[bool] = None,
        save_reports: bool = True,
        reference_time: Optional[datetime] = None,
    ) -> list[BenchmarkMetrics]:
        """
        运行消融实验 —— 逐个关闭信号并对比单信号基线性能。

        Args:
            retriever: 已绑定组件的 HybridRetriever 实例
            dataset_name: 数据集名称
            k_values: Recall@K 的 K 值列表
            samples: 预加载样本（传入后直接复用）
            include_baselines: True=完整 8 组矩阵；False=旧版 7 组矩阵；
                None=对非 builtin 数据集使用完整 8 组矩阵，对 builtin 保持旧版 7 组向后兼容。
            save_reports: 是否保存单次 JSON 与 Markdown 消融对比表
            reference_time: 注入结构化数据集时的基准 UTC 时间

        Returns:
            各配置下的 BenchmarkMetrics 列表
        """
        use_full_matrix = (
            include_baselines
            if include_baselines is not None
            else (dataset_name.lower() != "builtin")
        )
        matrix = FULL_ABLATION_MATRIX if use_full_matrix else LEGACY_ABLATION_MATRIX

        if samples is None:
            samples = self.load_dataset(
                dataset_name,
                retriever=retriever,
                reference_time=reference_time,
            )

        results: list[BenchmarkMetrics] = []
        try:
            for config_name, method_name, disabled_signals, mode in matrix:
                logger.info("消融配置: %s (mode=%s, 关闭=%s)", config_name, mode, disabled_signals)
                if mode == "bm25_only":
                    retriever.set_ablation(disable_signals=[])
                    bm25_retriever = _BM25OnlyRetriever(retriever)
                    metrics = self.run_benchmark(
                        retriever=bm25_retriever,
                        dataset_name=dataset_name,
                        method_name=method_name,
                        k_values=k_values,
                        samples=samples,
                        save_report=save_reports,
                    )
                else:
                    retriever.set_ablation(disable_signals=disabled_signals)
                    metrics = self.run_benchmark(
                        retriever=retriever,
                        dataset_name=dataset_name,
                        method_name=method_name,
                        k_values=k_values,
                        samples=samples,
                        save_report=save_reports,
                    )
                results.append(metrics)
        finally:
            retriever.set_ablation(disable_signals=[])

        if save_reports:
            self._save_ablation_table(results)

        return results

    def run_isolated_benchmark(
        self,
        embedder: Any,
        dataset_name: str = "chinese_longmem",
        method_name: str = "hybrid_full",
        k_values: Optional[list[int]] = None,
        memory_config_path: str = "",
        forgetting: Optional[ForgettingMechanism] = None,
        retriever_template: Optional[HybridRetriever] = None,
        reference_time: Optional[datetime] = None,
        save_report: bool = True,
    ) -> BenchmarkMetrics:
        """在独立临时沙箱中运行单配置评测，绝不写入生产 data/ 目录。"""
        with self._isolated_retriever(
            embedder=embedder,
            memory_config_path=memory_config_path,
            forgetting=forgetting,
            retriever_template=retriever_template,
        ) as retriever:
            return self.run_benchmark(
                retriever=retriever,
                dataset_name=dataset_name,
                method_name=method_name,
                k_values=k_values,
                save_report=save_report,
                reference_time=reference_time,
            )

    def run_isolated_ablation(
        self,
        embedder: Any,
        dataset_name: str = "chinese_longmem",
        k_values: Optional[list[int]] = None,
        memory_config_path: str = "",
        forgetting: Optional[ForgettingMechanism] = None,
        retriever_template: Optional[HybridRetriever] = None,
        reference_time: Optional[datetime] = None,
        include_baselines: bool = True,
        save_reports: bool = True,
    ) -> list[BenchmarkMetrics]:
        """在独立临时沙箱中运行完整消融与基线实验（默认 8 组配置），共享外部嵌入模型。"""
        with self._isolated_retriever(
            embedder=embedder,
            memory_config_path=memory_config_path,
            forgetting=forgetting,
            retriever_template=retriever_template,
        ) as retriever:
            return self.run_ablation_study(
                retriever=retriever,
                dataset_name=dataset_name,
                k_values=k_values,
                include_baselines=include_baselines,
                save_reports=save_reports,
                reference_time=reference_time,
            )

    # ----------------------------------------------------------
    # 汇总与导出
    # ----------------------------------------------------------

    @staticmethod
    def build_summary(
        dataset_name: str,
        primary_metrics: BenchmarkMetrics,
        ablation_results: Optional[list[BenchmarkMetrics]] = None,
    ) -> dict[str, Any]:
        """构造供 API 响应、报告列表与前端看板复用的评测汇总字段。"""
        groups = ablation_results or []
        by_method = {m.method_name: m for m in groups}

        full_metric = by_method.get("ablation_full", primary_metrics)
        vec_metric = by_method.get("baseline_vector_only") or by_method.get("ablation_only_semantic")
        bm25_metric = by_method.get("baseline_bm25_only")

        all_candidates = groups if groups else [primary_metrics]
        best = max(all_candidates, key=lambda m: (m.mrr, m.recall_at_1, m.ndcg_at_5))

        summary: dict[str, Any] = {
            "dataset": dataset_name,
            "num_queries": int(primary_metrics.total_queries),
            "ablation_count": len(groups),
            "best_method": best.method_name,
            "best_mrr": round(float(best.mrr), 4),
            "best_recall_at_1": round(float(best.recall_at_1), 4),
            "categories": sorted((primary_metrics.category_breakdown or {}).keys()),
        }
        if vec_metric is not None:
            summary["full_vs_vector_mrr_delta"] = round(float(full_metric.mrr - vec_metric.mrr), 4)
            summary["full_vs_vector_r1_delta"] = round(
                float(full_metric.recall_at_1 - vec_metric.recall_at_1), 4
            )
        if bm25_metric is not None:
            summary["full_vs_bm25_mrr_delta"] = round(float(full_metric.mrr - bm25_metric.mrr), 4)
            summary["full_vs_bm25_r1_delta"] = round(
                float(full_metric.recall_at_1 - bm25_metric.recall_at_1), 4
            )
        return summary

    def save_metrics(self, metrics: BenchmarkMetrics, filename: Optional[str] = None) -> Path:
        """保存单次评测结果到 JSON 文件。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        fname = filename or f"benchmark_{metrics.method_name}_{ts}.json"
        filepath = self.output_dir / fname

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(metrics.to_dict(), f, ensure_ascii=False, indent=2)

        logger.info("评测结果已保存: %s", filepath)
        return filepath

    def export_csv(
        self,
        metrics_list: list[BenchmarkMetrics],
        filename: str = "comparison.csv",
    ) -> Path:
        """导出多个评测结果为 CSV 对比表。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.output_dir / filename

        fieldnames = [
            "dataset_name",
            "method_name",
            "recall_at_1",
            "recall_at_5",
            "recall_at_10",
            "mrr",
            "ndcg_at_5",
            "ndcg_at_10",
            "token_efficiency",
            "avg_latency_ms",
            "total_queries",
            "timestamp",
        ]

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for m in metrics_list:
                writer.writerow(m.to_dict())

        logger.info("CSV 对比表已导出: %s", filepath)
        return filepath

    # ----------------------------------------------------------
    # 内部方法
    # ----------------------------------------------------------

    @staticmethod
    def _compute_ndcg(hit_ids: list[str], truth_set: set[str], k: int) -> float:
        """计算 NDCG@K。"""
        dcg = 0.0
        for i, rid in enumerate(hit_ids):
            rel = 1.0 if rid in truth_set else 0.0
            dcg += rel / math.log2(i + 2)

        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(truth_set), k)))
        return dcg / idcg if idcg > 0 else 0.0

    def _inject_benchmark_data(self, retriever: Any, dataset: str = "builtin") -> list[QuerySample]:
        """向存储中注入预设轻量测试数据，返回基于真实 ID 的查询样本（向后兼容旧版）。"""
        store = getattr(retriever, "_store", None)
        embedder = getattr(retriever, "_embedder", None)
        graph = getattr(retriever, "_graph", None)

        if not store or not embedder:
            logger.warning("内置基准需要绑定 store 和 embedder，回退到空样本")
            return []

        all_test_data = {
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
        test_data = all_test_data.get(dataset, all_test_data["builtin"])

        samples: list[str] = []
        for content, tags, importance in test_data:
            vec = embedder.encode(content)
            embedding = vec.tolist() if hasattr(vec, "tolist") else list(vec)

            entry = MemoryEntry(
                content=content,
                layer="episodic",
                importance=float(importance),
                embedding=embedding,
                tags=tags + ["conv:benchmark"],
                keywords=tags,
            )
            mem_id = store.add(entry)

            if graph:
                graph.add_node(mem_id, {"content": content[:40]})
                if samples:
                    graph.add_link(samples[-1], mem_id, graph.EDGE_RELATED, weight=0.8)

            samples.append(mem_id)

        builtin_queries = [
            ("builtin_001", "目标院校是什么？", "用户在讨论考研规划", "easy"),
            ("builtin_002", "喜欢的编程语言？", "用户提到技术栈", "easy"),
            ("builtin_003", "学习时间安排", "用户描述日常作息", "medium"),
            ("builtin_004", "考研动机", "深层原因询问", "hard"),
            ("builtin_005", "用户的本科专业是什么？", "用户提到教育背景", "easy"),
            ("builtin_006", "用户有什么兴趣爱好？", "用户提到个人兴趣", "medium"),
            ("builtin_007", "暑假有什么计划？", "用户提到近期安排", "medium"),
            ("builtin_008", "复试需要展示什么？", "用户讨论复试准备", "hard"),
        ]
        extended_queries = [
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
        query_map = {"builtin": builtin_queries, "extended": extended_queries}
        queries = query_map.get(dataset, builtin_queries)
        return [
            QuerySample(
                sample_id=sid,
                query=q,
                ground_truth_ids=[samples[i]],
                context=ctx,
                difficulty=diff,
                category="general",
            )
            for i, (sid, q, ctx, diff) in enumerate(queries)
        ]

    @staticmethod
    def render_ablation_markdown(
        results: list[BenchmarkMetrics],
        title: Optional[str] = None,
    ) -> str:
        """将一组消融结果渲染为包含总体指标与分维度拆解的 Markdown 文本。"""
        dataset = results[0].dataset_name if results else ""
        heading = title or (f"# 消融实验对比 ({dataset})" if dataset else "# 消融实验对比")
        lines = [
            heading,
            "",
            "| 配置 | R@1 | R@5 | R@10 | MRR | NDCG@5 | NDCG@10 | Avg Latency (ms) | Queries |",
            "|------|-----|-----|------|-----|--------|---------|------------------|---------|",
        ]
        for m in results:
            lines.append(
                f"| {m.method_name} | "
                f"{m.recall_at_1:.4f} | {m.recall_at_5:.4f} | {m.recall_at_10:.4f} | "
                f"{m.mrr:.4f} | {m.ndcg_at_5:.4f} | {m.ndcg_at_10:.4f} | "
                f"{m.avg_latency_ms:.2f} | {m.total_queries} |"
            )

        categories = sorted({cat for m in results for cat in (m.category_breakdown or {})})
        if categories and not (len(categories) == 1 and categories[0] == "general"):
            lines.extend(["", "## 分维度 MRR / R@1 对比", ""])
            header = "| 配置 | " + " | ".join(categories) + " |"
            sep = "|------|" + "|".join(["------"] * len(categories)) + "|"
            lines.extend([header, sep])
            for m in results:
                cells = []
                for cat in categories:
                    info = (m.category_breakdown or {}).get(cat)
                    if info:
                        cells.append(f"{float(info['mrr']):.3f} / {float(info['recall_at_1']):.3f}")
                    else:
                        cells.append("-")
                lines.append(f"| {m.method_name} | " + " | ".join(cells) + " |")

        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def render_evolution_markdown(eval_dir: Path) -> str:
        """渲染三阶段演进对比表与基于真实指标的客观机理分析。"""
        evolution = collect_evolution_snapshots(eval_dir)
        if not evolution:
            return ""

        lines: list[str] = [
            "## 三阶段检索校准演进对比（pre_calibration → stage1_cosine_gate → stage2_bm25_saturation）",
            "",
            "| 数据集 | 阶段 | Queries | Full MRR | Full R@1 | Full R@5 | Full NDCG@5 | No-BM25 MRR | Vector-Only MRR | BM25-Only MRR | Full - Vector ΔMRR | Full - No-BM25 ΔMRR |",
            "|------|------|---------|----------|----------|----------|-------------|-------------|-----------------|---------------|--------------------|---------------------|",
        ]

        by_dataset: dict[str, dict[str, dict[str, Any]]] = {}
        for item in evolution:
            ds_key = str(item["dataset"])
            ds_label = str(item["label"])
            nq = int(item["num_queries"])
            by_dataset[ds_key] = {}
            for st in item["stages"]:
                by_dataset[ds_key][str(st["stage"])] = st
                d_vec = float(st["ablation_full_mrr"]) - float(st["baseline_vector_mrr"])
                d_nobm25 = float(st["ablation_full_mrr"]) - float(st["ablation_no_bm25_mrr"])
                lines.append(
                    f"| {ds_key} ({ds_label}) | {st['label']} | {nq} | "
                    f"{st['ablation_full_mrr']:.4f} | {st['ablation_full_r1']:.4f} | "
                    f"{st['ablation_full_r5']:.4f} | {st['ablation_full_ndcg5']:.4f} | "
                    f"{st['ablation_no_bm25_mrr']:.4f} | {st['baseline_vector_mrr']:.4f} | "
                    f"{st['baseline_bm25_mrr']:.4f} | {d_vec:+.4f} | {d_nobm25:+.4f} |"
                )

        lines.extend(["", "## 客观机理分析", ""])
        for ds_key, ds_label in EVOLUTION_DATASETS:
            stage_map = by_dataset.get(ds_key)
            if not stage_map:
                continue
            pre = stage_map.get("pre_calibration")
            s1 = stage_map.get("stage1_cosine_gate")
            s2 = stage_map.get("stage2_bm25_saturation")
            if s2 and pre and s1:
                delta_s1_s2 = s2["ablation_full_mrr"] - s1["ablation_full_mrr"]
                delta_pre_s2 = s2["ablation_full_mrr"] - pre["ablation_full_mrr"]
                gap_vec_s2 = s2["ablation_full_mrr"] - s2["baseline_vector_mrr"]
                gap_nobm25_s2 = s2["ablation_full_mrr"] - s2["ablation_no_bm25_mrr"]
                lines.append(
                    f"- **{ds_key}（{ds_label}）**：`ablation_full` MRR 由校准前 `{pre['ablation_full_mrr']:.4f}` "
                    f"→ 一阶段（余弦零截断+相关性门控）`{s1['ablation_full_mrr']:.4f}` "
                    f"→ 二阶段（+BM25 查询参考分饱和校准）`{s2['ablation_full_mrr']:.4f}`"
                    f"（较一阶段 `{delta_s1_s2:+.4f}`，较校准前 `{delta_pre_s2:+.4f}`）。"
                    f"二阶段下 `ablation_full` 相对 `baseline_vector_only` 差值为 `{gap_vec_s2:+.4f}`，"
                    f"相对 `ablation_no_bm25` 差值为 `{gap_nobm25_s2:+.4f}`。"
                )
            elif s2:
                gap_vec = s2["ablation_full_mrr"] - s2["baseline_vector_mrr"]
                gap_bm25 = s2["ablation_full_mrr"] - s2["baseline_bm25_mrr"]
                gap_nobm25 = s2["ablation_full_mrr"] - s2["ablation_no_bm25_mrr"]
                lines.append(
                    f"- **{ds_key}（{ds_label}）**：作为二阶段新接入的外部公开基准，"
                    f"`ablation_full` MRR 为 `{s2['ablation_full_mrr']:.4f}`"
                    f"（R@1 `{s2['ablation_full_r1']:.4f}` / R@5 `{s2['ablation_full_r5']:.4f}`），"
                    f"相对 `baseline_vector_only`（`{s2['baseline_vector_mrr']:.4f}`）差值为 `{gap_vec:+.4f}`，"
                    f"相对 `baseline_bm25_only`（`{s2['baseline_bm25_mrr']:.4f}`）差值为 `{gap_bm25:+.4f}`，"
                    f"相对 `ablation_no_bm25`（`{s2['ablation_no_bm25_mrr']:.4f}`）差值为 `{gap_nobm25:+.4f}`。"
                )

        lines.append("")
        return "\n".join(lines)

    @classmethod
    def render_combined_ablation_markdown(cls, output_dir: Path) -> str:
        """汇总 output_dir 下所有结构化基准消融套件 JSON，并附带三阶段演进对比与客观分析。"""
        sections: list[str] = [
            "# LongMem Agent 五信号混合检索消融实验报告",
            "",
            f"> 生成时间 (UTC): {datetime.now(timezone.utc).isoformat()}",
            "",
        ]

        preferred_order = [ds for ds, _ in EVOLUTION_DATASETS]
        suite_files_map: dict[str, Path] = {}
        for suite_file in sorted(output_dir.glob("ablation_suite_*.json")):
            if suite_file.is_symlink() or not suite_file.is_file():
                continue
            ds_name = suite_file.stem.removeprefix("ablation_suite_")
            suite_files_map[ds_name] = suite_file

        ordered_keys = [k for k in preferred_order if k in suite_files_map] + sorted(
            k for k in suite_files_map if k not in preferred_order
        )

        for ds_key in ordered_keys:
            suite_file = suite_files_map[ds_key]
            try:
                payload = json.loads(suite_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("读取消融套件报告失败 (%s): %s", suite_file.name, exc)
                continue

            dataset_name = str(payload.get("dataset", ds_key))
            raw_ablations = payload.get("ablations", [])
            if not isinstance(raw_ablations, list) or not raw_ablations:
                continue

            metrics_objs = [
                BenchmarkMetrics(
                    dataset_name=str(item.get("dataset_name", dataset_name)),
                    method_name=str(item.get("method_name", "")),
                    recall_at_1=float(item.get("recall_at_1", 0.0)),
                    recall_at_5=float(item.get("recall_at_5", 0.0)),
                    recall_at_10=float(item.get("recall_at_10", 0.0)),
                    mrr=float(item.get("mrr", 0.0)),
                    ndcg_at_5=float(item.get("ndcg_at_5", 0.0)),
                    ndcg_at_10=float(item.get("ndcg_at_10", 0.0)),
                    token_efficiency=float(item.get("token_efficiency", 0.0)),
                    avg_latency_ms=float(item.get("avg_latency_ms", 0.0)),
                    total_queries=int(item.get("num_queries", item.get("total_queries", 0))),
                    timestamp=str(item.get("timestamp", "")),
                    category_breakdown=dict(item.get("category_breakdown", {})),
                )
                for item in raw_ablations
            ]
            sections.append(
                cls.render_ablation_markdown(
                    metrics_objs,
                    title=f"## 数据集: {dataset_name}",
                )
            )

        evolution_md = cls.render_evolution_markdown(output_dir)
        if evolution_md:
            sections.append(evolution_md)

        return "\n".join(sections)

    def _save_ablation_table(
        self,
        results: list[BenchmarkMetrics],
        filename: str = "ablation_comparison.md",
    ) -> Path:
        """保存消融实验对比 Markdown 表格。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.output_dir / filename
        filepath.write_text(self.render_ablation_markdown(results), encoding="utf-8")
        logger.info("消融对比表已保存: %s", filepath)
        return filepath
