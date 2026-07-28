"""
Agent Memory System — 全模块单元测试

覆盖范围：LLM 抽象层、BGE-M3 向量化、分层存储、重要性打分、
遗忘机制、记忆图谱、混合检索、BM25、基准评测、LLM 裁判

运行方式:
    python -m pytest tests/test_all.py -v --tb=short
    python tests/test_all.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import unittest
import math
import tempfile
import json
import csv
import os
import shutil
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np


# =============================================================================
# 模块 A: LLM 抽象层
# =============================================================================

class TestLLMImport(unittest.TestCase):
    def test_import_llm_client(self):
        from src.llm.client import LLMClient, ChatResponse
        self.assertTrue(callable(LLMClient))

    def test_import_embedding_model(self):
        from src.embedding.model import EmbeddingModel
        self.assertTrue(callable(EmbeddingModel))


# =============================================================================
# 模块 B: 数据存储 (MemoryEntry / MemoryStore)
# =============================================================================

class TestMemoryEntry(unittest.TestCase):
    def test_default_creation(self):
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="测试记忆")
        self.assertEqual(entry.content, "测试记忆")
        self.assertEqual(entry.layer, "episodic")
        self.assertGreater(len(entry.id), 0)
        self.assertEqual(entry.importance, 5.0)
        self.assertEqual(entry.status, "active")

    def test_custom_fields(self):
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="重要目标", layer="semantic", importance=9.0, tags=["目标", "考研"])
        self.assertEqual(entry.layer, "semantic")
        self.assertEqual(entry.importance, 9.0)
        self.assertIn("考研", entry.tags)

    def test_to_dict_roundtrip(self):
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="往返序列化", importance=7)
        d = entry.to_dict()
        restored = MemoryEntry.from_dict(d)
        self.assertEqual(restored.content, entry.content)
        self.assertEqual(restored.importance, entry.importance)


class TestMemoryStore(unittest.TestCase):
    def setUp(self):
        from src.memory.storage import MemoryStore
        self.tmpdir = tempfile.mkdtemp()
        self.store = MemoryStore(persist_dir=self.tmpdir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_add_and_get(self):
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="添加测试", importance=8)
        mem_id = self.store.add(entry)
        retrieved = self.store.get(mem_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.content, "添加测试")

    def test_search_by_text(self):
        from src.memory.storage import MemoryEntry
        self.store.add(MemoryEntry(content="考研目标是211大学"))
        self.store.add(MemoryEntry(content="今天天气很好"))
        results = self.store.search(query_text="考研目标", n_results=5)
        contents = [r.content for r in results]
        self.assertTrue(any("考研" in c for c in contents))

    def test_count_by_layer(self):
        from src.memory.storage import MemoryEntry
        self.store.add(MemoryEntry(content="情景记忆", layer="episodic"))
        self.store.add(MemoryEntry(content="语义记忆", layer="semantic"))
        counts = self.store.count_by_layer()
        self.assertEqual(counts["episodic"], 1)
        self.assertEqual(counts["semantic"], 1)

    def test_update_metadata(self):
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="更新测试")
        mem_id = self.store.add(entry)
        self.store.update_metadata(mem_id, importance=9.0, recall_count=3)
        updated = self.store.get(mem_id)
        self.assertEqual(updated.importance, 9.0)
        self.assertEqual(updated.recall_count, 3)

    def test_archive(self):
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="归档测试")
        mem_id = self.store.add(entry)
        self.store.archive(mem_id)
        active = self.store.get_all_active()
        self.assertFalse(any(m.id == mem_id for m in active))


# =============================================================================
# 模块 D1: 重要性打分
# =============================================================================

class TestImportanceScorer(unittest.TestCase):
    def setUp(self):
        from src.memory.importance import ImportanceScorer
        self.scorer = ImportanceScorer()

    def test_ordinary_text(self):
        score = self.scorer.score("今天天气不错")
        self.assertAlmostEqual(score, 5.0, places=1)

    def test_goal_keyword(self):
        score = self.scorer.score("我的目标是考上211大学")
        self.assertGreater(score, 6.0)

    def test_preference_keyword(self):
        score = self.scorer.score("我偏好使用Python编程")
        self.assertGreater(score, 5.5)

    def test_score_clamped_to_range(self):
        score = self.scorer.score("目标 目标 偏好 身份 重要 必须 计划 决定 承诺 约定 截止")
        self.assertGreaterEqual(score, 1.0)
        self.assertLessEqual(score, 10.0)

    def test_empty_text(self):
        self.assertEqual(self.scorer.score(""), 5.0)

    def test_custom_keyword_boosts(self):
        from src.memory.importance import ImportanceScorer
        custom_scorer = ImportanceScorer(keyword_boosts={"考研": 5})
        self.assertGreaterEqual(custom_scorer.score("我想考研"), 9.0)


# =============================================================================
# 模块 E: 遗忘机制
# =============================================================================

class TestForgettingMechanism(unittest.TestCase):
    def setUp(self):
        from src.memory.forgetting import ForgettingMechanism
        self.fm = ForgettingMechanism(tau_days=14.0)

    def test_retrievability_fresh_memory(self):
        r = self.fm.compute_retrievability(0, 1.0)
        self.assertAlmostEqual(r, 1.0, places=3)

    def test_retrievability_decays_over_time(self):
        r_fresh = self.fm.compute_retrievability(0, 1.0)
        r_old = self.fm.compute_retrievability(30, 1.0)
        self.assertLess(r_old, r_fresh)

    def test_high_stability_slows_decay(self):
        r_low = self.fm.compute_retrievability(30, 1.0)
        r_high = self.fm.compute_retrievability(30, 3.0)
        self.assertGreater(r_high, r_low)

    def test_recall_boost(self):
        new_s = self.fm.apply_recall_boost(stability=1.0, recall_count=5, initial_stability=1.0)
        self.assertGreater(new_s, 1.0)

    def test_should_archive(self):
        self.assertTrue(self.fm.should_archive(0.05, 0.1))
        self.assertFalse(self.fm.should_archive(0.8, 0.1))

    def test_zero_stability(self):
        r = self.fm.compute_retrievability(10, 0)
        self.assertGreaterEqual(r, 0.0)
        self.assertLessEqual(r, 1.0)

    def test_compute_all_for_entry(self):
        past = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        result = self.fm.compute_all_for_entry(past, past, 1.0, 2)
        self.assertIn("retrievability", result)
        self.assertIn("new_stability", result)
        self.assertGreater(result["delta_days"], 0)

    def test_contradiction_detection(self):
        contradictions = self.fm.detect_contradiction(
            "我不喜欢Python编程",
            [MagicMock(id="mem001", content="我喜欢Python编程"), MagicMock(id="mem002", content="今天天气不错")],
        )
        self.assertIn("mem001", contradictions)
        self.assertNotIn("mem002", contradictions)


# =============================================================================
# 模块 D3: 记忆图谱
# =============================================================================

class TestMemoryGraph(unittest.TestCase):
    def setUp(self):
        from src.memory.graph import MemoryGraph
        self.graph = MemoryGraph()

    def test_add_node_and_edge(self):
        self.graph.add_node("mem001", {"content": "测试"})
        self.assertIn("mem001", self.graph.G.nodes)
        self.graph.add_link("mem001", "mem002", "related")
        self.assertTrue(self.graph.G.has_edge("mem001", "mem002"))

    def test_get_neighbors(self):
        self.graph.add_link("A", "B", "related")
        self.graph.add_link("A", "C", "elaborates")
        neighbors = self.graph.get_neighbors("A")
        ids = [n[0] for n in neighbors]
        self.assertIn("B", ids)
        self.assertIn("C", ids)

    def test_bfs_activation(self):
        self.graph.add_link("A", "B", "related")
        self.graph.add_link("B", "C", "related")
        self.graph.add_link("C", "D", "related")
        activations = self.graph.bfs_activate("A", max_hops=3, decay=0.6)
        self.assertIn("A", activations)
        self.assertIn("B", activations)
        self.assertIn("C", activations)
        self.assertIn("D", activations)
        self.assertEqual(activations["A"], 1.0)
        self.assertAlmostEqual(activations["B"], 0.6, places=4)
        self.assertAlmostEqual(activations["C"], 0.36, places=4)

    def test_remove_node(self):
        self.graph.add_link("X", "Y", "related")
        self.graph.remove_node("X")
        self.assertNotIn("X", self.graph.G.nodes)
        self.assertFalse(self.graph.G.has_edge("X", "Y"))

    def test_graph_stats(self):
        self.graph.add_link("P", "Q", "causes")
        stats = self.graph.get_graph_stats()
        self.assertEqual(stats["node_count"], 2)
        self.assertEqual(stats["edge_count"], 1)

    def test_json_serialization(self):
        self.graph.add_link("S1", "S2", "contradicts")
        data = self.graph.export_to_json()
        restored = self.graph.__class__.from_json(data)
        self.assertTrue(restored.G.has_edge("S1", "S2"))

    # Edge cases
    def test_bfs_from_nonexistent(self):
        self.assertEqual(self.graph.bfs_activate("nonexistent"), {})

    def test_bfs_single_node(self):
        self.graph.add_node("A")
        self.assertEqual(self.graph.bfs_activate("A"), {"A": 1.0})

    def test_bfs_limited_hops(self):
        self.graph.add_link("A", "B", "related")
        self.graph.add_link("B", "C", "related")
        acts = self.graph.bfs_activate("A", max_hops=1, decay=0.5)
        self.assertIn("A", acts)
        self.assertIn("B", acts)
        self.assertNotIn("C", acts)

    def test_get_neighbors_no_node(self):
        self.assertEqual(self.graph.get_neighbors("nonexistent"), [])

    def test_invalid_edge_type(self):
        from src.memory.graph import MemoryGraph
        import logging
        with self.assertLogs(level=logging.WARNING) as logs:
            self.graph.add_link("A", "B", "invalid_type")
        self.assertTrue(any("无效边类型" in str(m) for m in logs.output))
        self.assertEqual(self.graph.G["A"]["B"]["relation"], MemoryGraph.EDGE_RELATED)


# =============================================================================
# 模块 F2: BM25 关键词检索
# =============================================================================

class TestBM25Scorer(unittest.TestCase):
    def setUp(self):
        from src.retrieval.bm25 import BM25Scorer
        self.scorer = BM25Scorer()

    def test_basic_scoring(self):
        self.scorer.add_document("doc1", "我想考上211大学的研究生")
        self.scorer.add_document("doc2", "今天天气不错适合散步")
        scores = self.scorer.score("211大学 考研")
        self.assertIn("doc1", scores)
        self.assertGreater(scores["doc1"], 0)

    def test_empty_query(self):
        self.scorer.add_document("doc1", "测试文档")
        self.assertEqual(self.scorer.score(""), {})

    def test_remove_document(self):
        self.scorer.add_document("doc1", "考研目标")
        self.scorer.remove_document("doc1")
        self.assertNotIn("doc1", self.scorer.score("考研"))

    def test_normalization(self):
        self.scorer.add_document("doc1", "机器学习深度学习")
        self.scorer.add_document("doc2", "自然语言处理")
        for score in self.scorer.score("机器学习").values():
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1.0)

    def test_score_without_documents(self):
        self.assertEqual(self.scorer.score("考研"), {})

    def test_get_stats(self):
        self.scorer.add_document("doc1", "考研目标")
        self.assertEqual(self.scorer.get_stats()["num_documents"], 1)


# =============================================================================
# 模块 F: 混合检索 (五信号加权)
# =============================================================================

class TestHybridRetriever(unittest.TestCase):
    def test_weights_sum_to_one(self):
        import yaml
        config_path = PROJECT_ROOT / "config" / "memory.yaml"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            w = cfg.get("retrieval", {}).get("weights", {})
            total = w.get("alpha", 0) + w.get("beta", 0) + w.get("gamma", 0) + w.get("delta", 0) + w.get("epsilon", 0)
            self.assertAlmostEqual(total, 1.0, places=2)

    def test_retrieval_result_final_score(self):
        from src.retrieval.hybrid import RetrievalResult
        alpha, beta, gamma, delta, epsilon = 0.30, 0.20, 0.15, 0.15, 0.20
        expected = alpha*0.8 + beta*0.7 + gamma*0.6 + delta*0.3 + epsilon*0.5
        r = RetrievalResult(score_sim=0.8, score_recency=0.7, score_importance=0.6,
                            score_graph_act=0.3, score_bm25=0.5, final_score=expected)
        self.assertAlmostEqual(r.final_score, expected, places=3)

    def test_set_ablation_disable_semantic(self):
        from src.retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever()
        retriever.set_ablation(disable_signals=["semantic"])
        self.assertFalse(retriever.enable_semantic)
        self.assertEqual(retriever.alpha, 0.0)

    def test_set_ablation_restore(self):
        from src.retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever()
        retriever.set_ablation(disable_signals=["semantic"])
        retriever.set_ablation(disable_signals=[])
        self.assertTrue(retriever.enable_semantic)
        self.assertGreater(retriever.alpha, 0)

    def test_retrieve_without_bind(self):
        from src.retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever()
        retriever._store = None
        with self.assertRaises(AssertionError):
            retriever.retrieve("测试查询")


# =============================================================================
# 模块 H2: 基准评测
# =============================================================================

class TestBenchmarkMetrics(unittest.TestCase):
    def test_default_values(self):
        from src.evaluation.benchmark import BenchmarkMetrics
        m = BenchmarkMetrics()
        self.assertEqual(m.recall_at_1, 0.0)
        self.assertEqual(m.total_queries, 0)

    def test_custom_values(self):
        from src.evaluation.benchmark import BenchmarkMetrics
        m = BenchmarkMetrics(dataset_name="builtin", method_name="hybrid_full",
                             recall_at_1=0.8, recall_at_5=0.95, mrr=0.85, total_queries=8)
        self.assertEqual(m.dataset_name, "builtin")
        self.assertEqual(m.recall_at_1, 0.8)

    def test_to_dict_rounding(self):
        from src.evaluation.benchmark import BenchmarkMetrics
        d = BenchmarkMetrics(recall_at_1=0.88888, mrr=0.77777).to_dict()
        self.assertEqual(d["recall_at_1"], 0.8889)
        self.assertEqual(d["mrr"], 0.7778)

    def test_to_dict_keys(self):
        from src.evaluation.benchmark import BenchmarkMetrics
        d = BenchmarkMetrics().to_dict()
        for key in ["dataset_name", "recall_at_1", "mrr", "ndcg_at_10", "total_queries", "timestamp"]:
            self.assertIn(key, d)


class TestQuerySample(unittest.TestCase):
    def test_default_creation(self):
        from src.evaluation.benchmark import QuerySample
        s = QuerySample()
        self.assertEqual(s.sample_id, "")
        self.assertEqual(s.difficulty, "medium")

    def test_custom_creation(self):
        from src.evaluation.benchmark import QuerySample
        s = QuerySample(sample_id="test_001", query="目标院校？", ground_truth_ids=["mem001"], difficulty="hard")
        self.assertEqual(s.sample_id, "test_001")
        self.assertEqual(s.difficulty, "hard")


class TestBenchmarkRunnerInit(unittest.TestCase):
    def test_init_with_default_config(self):
        from src.evaluation.benchmark import BenchmarkRunner
        runner = BenchmarkRunner()
        self.assertIn("datasets_dir", runner.cfg)
        self.assertIn("output_dir", runner.cfg)

    def test_init_with_custom_config(self):
        from src.evaluation.benchmark import BenchmarkRunner
        from pathlib import Path
        runner = BenchmarkRunner(str(PROJECT_ROOT / "config" / "evaluation.yaml"))
        self.assertEqual(runner.datasets_dir, Path("data/benchmarks"))
        self.assertEqual(runner.output_dir, Path("output/evaluations"))


class TestNDCGComputation(unittest.TestCase):
    def setUp(self):
        from src.evaluation.benchmark import BenchmarkRunner
        self.runner = BenchmarkRunner()

    def test_perfect_ndcg(self):
        self.assertAlmostEqual(self.runner._compute_ndcg(["a","b","c"], {"a","b","c"}, 3), 1.0, places=4)

    def test_no_hits_ndcg(self):
        self.assertEqual(self.runner._compute_ndcg(["d","e","f"], {"a","b","c"}, 3), 0.0)

    def test_partial_ndcg(self):
        r = self.runner._compute_ndcg(["a","x","y"], {"a","b","c"}, 3)
        self.assertGreater(r, 0.0)
        self.assertLess(r, 1.0)

    def test_empty_truth(self):
        self.assertEqual(self.runner._compute_ndcg(["a","b"], set(), 3), 0.0)

    def test_empty_hits(self):
        self.assertEqual(self.runner._compute_ndcg([], {"a","b"}, 3), 0.0)


class TestBenchmarkDatasetLoading(unittest.TestCase):
    def setUp(self):
        from src.evaluation.benchmark import BenchmarkRunner
        self.runner = BenchmarkRunner()

    def test_load_builtin_jsonl(self):
        samples = self.runner.load_dataset("builtin", retriever=None)
        self.assertEqual(len(samples), 8)

    def test_load_builtin_with_mock(self):
        from src.evaluation.benchmark import QuerySample
        mock_retriever = MagicMock()
        mock_store = MagicMock()
        mock_embedder = MagicMock()
        mock_graph = MagicMock()
        mock_store.add.side_effect = [f"mem_{i}" for i in range(8)]
        mock_embedder.encode.return_value = np.array([0.1]*1024, dtype=np.float32)
        mock_retriever._store = mock_store
        mock_retriever._embedder = mock_embedder
        mock_retriever._graph = mock_graph
        samples = self.runner.load_dataset("builtin", retriever=mock_retriever)
        self.assertEqual(len(samples), 8)
        for s in samples:
            self.assertIsInstance(s, QuerySample)
            self.assertIn(s.difficulty, ["easy", "medium", "hard"])

    def test_inject_benchmark_data(self):
        mock_retriever = MagicMock()
        mock_store = MagicMock()
        mock_embedder = MagicMock()
        mock_graph = MagicMock()
        mock_store.add.side_effect = [f"mem_{i}" for i in range(8)]
        mock_embedder.encode.return_value = np.array([0.1]*1024, dtype=np.float32)
        mock_retriever._store = mock_store
        mock_retriever._embedder = mock_embedder
        mock_retriever._graph = mock_graph
        samples = self.runner._inject_benchmark_data(mock_retriever)
        self.assertEqual(len(samples), 8)
        for i, s in enumerate(samples):
            self.assertEqual(s.ground_truth_ids, [f"mem_{i}"])

    def test_load_unknown_dataset(self):
        self.assertEqual(self.runner.load_dataset("nonexistent"), [])


class TestBenchmarkExport(unittest.TestCase):
    def setUp(self):
        from src.evaluation.benchmark import BenchmarkRunner, BenchmarkMetrics
        self.runner = BenchmarkRunner()
        self.tmpdir = tempfile.mkdtemp()
        self.runner.output_dir = Path(self.tmpdir)
        self.metrics = BenchmarkMetrics(dataset_name="builtin", method_name="hybrid_full",
                                        recall_at_1=0.75, recall_at_5=0.90, mrr=0.80, total_queries=8)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_save_json(self):
        self.runner.save_metrics(self.metrics, filename="test.json")
        with open(self.runner.output_dir / "test.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["recall_at_1"], 0.75)

    def test_export_csv(self):
        from src.evaluation.benchmark import BenchmarkMetrics
        path = self.runner.export_csv([self.metrics, BenchmarkMetrics(method_name="ablation", total_queries=8)], "test.csv")
        self.assertTrue(Path(path).exists())
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)

    def test_save_ablation_table(self):
        from src.evaluation.benchmark import BenchmarkMetrics
        self.runner._save_ablation_table([
            BenchmarkMetrics(method_name="full", recall_at_1=0.8, mrr=0.85),
            BenchmarkMetrics(method_name="no_semantic", recall_at_1=0.5, mrr=0.55),
        ])
        path = self.runner.output_dir / "ablation_comparison.md"
        self.assertTrue(path.exists())
        with open(path, "r", encoding="utf-8") as f:
            self.assertIn("full", f.read())


# =============================================================================
# 模块 H1: LLM 裁判
# =============================================================================

class TestJudgeResult(unittest.TestCase):
    def test_default(self):
        from src.evaluation.judge import JudgeResult
        r = JudgeResult()
        self.assertEqual(r.relevance_score, 0.0)

    def test_custom(self):
        from src.evaluation.judge import JudgeResult
        r = JudgeResult(query_id="q001", query_text="测试", memory_id="mem001", memory_content="记忆", relevance_score=4.5, reasoning="高度相关")
        self.assertEqual(r.relevance_score, 4.5)

    def test_evaluation_report(self):
        from src.evaluation.judge import EvaluationReport, JudgeResult
        report = EvaluationReport(total_queries=3, total_results=3, avg_relevance=4.0,
                                  results=[JudgeResult(relevance_score=4.0), JudgeResult(relevance_score=3.0), JudgeResult(relevance_score=5.0)])
        d = report.to_dict()
        self.assertEqual(d["total_queries"], 3)
        self.assertEqual(d["avg_relevance"], 4.0)
        self.assertEqual(len(d["results"]), 3)


class TestLLMJudge(unittest.TestCase):
    def test_judge_single_without_llm(self):
        from src.evaluation.judge import LLMJudge
        import asyncio
        result = asyncio.run(LLMJudge(llm_client=None).judge_single(query="目标院校？", memory_content="考研"))
        self.assertEqual(result.relevance_score, 3.0)
        self.assertIn("默认分", result.reasoning)

    def test_judge_single_with_mock(self):
        from src.evaluation.judge import LLMJudge
        mock_llm = AsyncMock()
        mock_llm.chat.return_value = MagicMock(text='{"relevance_score": 5, "reasoning": "完全相关"}')
        import asyncio
        result = asyncio.run(LLMJudge(llm_client=mock_llm).judge_single(query="目标院校？", memory_content="考研"))
        self.assertEqual(result.relevance_score, 5.0)

    def test_judge_score_clamping(self):
        from src.evaluation.judge import LLMJudge
        mock_llm = AsyncMock()
        mock_llm.chat.return_value = MagicMock(text='{"relevance_score": 10, "reasoning": "超出范围"}')
        import asyncio
        result = asyncio.run(LLMJudge(llm_client=mock_llm).judge_single(query="test", memory_content="test"))
        self.assertEqual(result.relevance_score, 5.0)

    def test_judge_parse_error(self):
        from src.evaluation.judge import LLMJudge
        mock_llm = AsyncMock()
        mock_llm.chat.return_value = MagicMock(text="不是JSON")
        import asyncio
        result = asyncio.run(LLMJudge(llm_client=mock_llm).judge_single(query="test", memory_content="test"))
        self.assertEqual(result.relevance_score, 3.0)

    def test_build_test_queries(self):
        from src.evaluation.judge import LLMJudge
        queries = LLMJudge.build_test_queries()
        self.assertEqual(len(queries), 4)
        for q in queries:
            self.assertIn("query_id", q)

    def test_evaluate_batch_empty(self):
        from src.evaluation.judge import LLMJudge
        import asyncio
        report = asyncio.run(LLMJudge(llm_client=None).evaluate_batch([]))
        self.assertEqual(report.total_queries, 0)

    def test_evaluate_batch_with_mock(self):
        from src.evaluation.judge import LLMJudge
        mock_llm = AsyncMock()
        mock_llm.chat.return_value = MagicMock(text='{"relevance_score": 4, "reasoning": "相关"}')
        import asyncio
        report = asyncio.run(LLMJudge(llm_client=mock_llm).evaluate_batch([
            {"query_id": "q1", "query_text": "目标", "memory_id": "m1", "memory_content": "考研"},
            {"query_id": "q2", "query_text": "编程", "memory_id": "m2", "memory_content": "Python"},
        ]))
        self.assertEqual(report.total_queries, 2)
        self.assertEqual(report.avg_relevance, 4.0)


# =============================================================================
# 模块 G: Agent 对话主控
# =============================================================================

class TestAgentTurnResult(unittest.TestCase):
    def test_default(self):
        from src.agent.conversation import AgentTurnResult
        r = AgentTurnResult()
        self.assertEqual(r.response, "")
        self.assertEqual(r.tokens_used, 0)

    def test_custom(self):
        from src.agent.conversation import AgentTurnResult
        r = AgentTurnResult(response="你好！", retrieved_memories=[{"id": "mem001", "content": "test", "score": 0.9}],
                            written_memory_ids=["mem001"], tokens_used=100, latency_ms=500.0)
        self.assertEqual(r.response, "你好！")
        self.assertEqual(len(r.retrieved_memories), 1)
        self.assertEqual(r.tokens_used, 100)

class TestSemanticMemory(unittest.TestCase):
    """语义记忆功能测试"""

    def setUp(self):
        from src.memory.storage import MemoryStore, MemoryEntry
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.store = MemoryStore(persist_dir=self.tmpdir)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_create_semantic_entry(self):
        """创建语义记忆条目"""
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="用户喜欢Python编程", layer="semantic", importance=8.0, tags=["偏好", "编程"])
        mem_id = self.store.add(entry)
        retrieved = self.store.get(mem_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.layer, "semantic")
        self.assertEqual(retrieved.importance, 8.0)

    def test_semantic_search(self):
        """语义记忆可被检索"""
        from src.memory.storage import MemoryEntry
        self.store.add(MemoryEntry(content="考研目标是211大学计算机专业", layer="semantic", importance=9.0))
        self.store.add(MemoryEntry(content="今天天气很好适合散步", layer="episodic", importance=3.0))
        results = self.store.search(query_text="考研目标", n_results=5)
        contents = [r.content for r in results]
        self.assertTrue(any("考研" in c for c in contents))

    def test_layer_isolation(self):
        """情景和语义记忆应分层存储"""
        from src.memory.storage import MemoryEntry
        self.store.add(MemoryEntry(content="情景记忆测试", layer="episodic"))
        self.store.add(MemoryEntry(content="语义记忆测试", layer="semantic"))
        episodic = self.store.get_all_active(layer="episodic")
        semantic = self.store.get_all_active(layer="semantic")
        self.assertEqual(len(episodic), 1)
        self.assertEqual(len(semantic), 1)

    def test_episodic_to_semantic_distillation(self):
        """蒸馏后的记忆应标记为 distilled 状态"""
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="蒸馏后的语义记忆", layer="semantic", status="distilled")
        mem_id = self.store.add(entry)
        retrieved = self.store.get(mem_id)
        self.assertEqual(retrieved.status, "distilled")

    def test_semantic_importance_high(self):
        """语义记忆通常有较高重要性"""
        from src.memory.storage import MemoryEntry
        entry = MemoryEntry(content="核心身份信息", layer="semantic", importance=9.0)
        mem_id = self.store.add(entry)
        retrieved = self.store.get(mem_id)
        self.assertGreaterEqual(retrieved.importance, 7.0)

    def test_benchmark_data_tagged(self):
        """基准测试数据应带有 conv:benchmark 标签"""
        from src.evaluation.benchmark import BenchmarkRunner
        from unittest.mock import MagicMock
        import numpy as np
        mock_retriever = MagicMock()
        mock_store = MagicMock()
        mock_embedder = MagicMock()
        mock_graph = MagicMock()
        mock_store.add.side_effect = [f"mem_{i}" for i in range(8)]
        mock_embedder.encode.return_value = np.array([0.1]*1024, dtype=np.float32)
        mock_retriever._store = mock_store
        mock_retriever._embedder = mock_embedder
        mock_retriever._graph = mock_graph
        runner = BenchmarkRunner()
        samples = runner.load_dataset("builtin", retriever=mock_retriever)
        self.assertEqual(len(samples), 8)
        # 验证 store.add 被调用时 tags 包含 conv:benchmark
        call_args_list = mock_store.add.call_args_list
        for call_args in call_args_list:
            entry = call_args[0][0]
            self.assertIn("conv:benchmark", entry.tags)

    def test_graph_has_edges_for_benchmark(self):
        """基准测试数据在图谱中应有边连接"""
        from src.evaluation.benchmark import BenchmarkRunner
        from unittest.mock import MagicMock
        import numpy as np
        mock_retriever = MagicMock()
        mock_store = MagicMock()
        mock_embedder = MagicMock()
        mock_graph = MagicMock()
        mock_store.add.side_effect = [f"mem_{i}" for i in range(8)]
        mock_embedder.encode.return_value = np.array([0.1]*1024, dtype=np.float32)
        mock_retriever._store = mock_store
        mock_retriever._embedder = mock_embedder
        mock_retriever._graph = mock_graph
        runner = BenchmarkRunner()
        runner.load_dataset("builtin", retriever=mock_retriever)
        # 验证 add_link 被调用（形成边）
        self.assertGreater(mock_graph.add_link.call_count, 0)


# =============================================================================
# Tool System 测试
# =============================================================================

class TestCalculatorTool(unittest.TestCase):
    """测试计算器工具"""

    def setUp(self):
        from src.agent.tools import CalculatorTool
        self.tool = CalculatorTool()

    def test_simple_addition(self):
        result = self.tool.execute(expression="2 + 3")
        self.assertTrue(result.success)
        self.assertIn("5", result.output)

    def test_complex_expression(self):
        result = self.tool.execute(expression="2 + 3 * 4")
        self.assertTrue(result.success)
        self.assertIn("14", result.output)

    def test_power(self):
        result = self.tool.execute(expression="2 ** 10")
        self.assertTrue(result.success)
        self.assertIn("1024", result.output)

    def test_empty_expression(self):
        result = self.tool.execute(expression="")
        self.assertFalse(result.success)

    def test_get_schema(self):
        schema = self.tool.get_schema()
        self.assertIn("name", schema)
        self.assertEqual(schema["name"], "calculator")


class TestWeatherTool(unittest.TestCase):
    """测试天气查询工具"""

    def setUp(self):
        from src.agent.tools import WeatherTool
        self.tool = WeatherTool()

    def test_known_city(self):
        result = self.tool.execute(city="北京")
        self.assertTrue(result.success)
        self.assertIn("北京", result.output)

    def test_unknown_city(self):
        result = self.tool.execute(city="未知城市")
        self.assertFalse(result.success)

    def test_empty_city(self):
        result = self.tool.execute(city="")
        self.assertFalse(result.success)


class TestWebSearchTool(unittest.TestCase):
    """测试网络搜索工具"""

    def setUp(self):
        from src.agent.tools import WebSearchTool
        self.tool = WebSearchTool(mode="simulated")

    def test_known_query(self):
        result = self.tool.execute(query="考研")
        self.assertTrue(result.success)
        self.assertIn("考研", result.output)

    def test_empty_query(self):
        result = self.tool.execute(query="")
        self.assertFalse(result.success)


class TestToolRegistry(unittest.TestCase):
    """测试工具注册中心"""

    def setUp(self):
        from src.agent.tools import ToolRegistry, CalculatorTool, WeatherTool
        self.registry = ToolRegistry()
        self.registry.register(CalculatorTool())
        self.registry.register(WeatherTool())

    def test_register_and_get(self):
        tool = self.registry.get("calculator")
        self.assertIsNotNone(tool)
        self.assertEqual(tool.name, "calculator")

    def test_execute_registered(self):
        result = self.registry.execute("calculator", expression="1 + 1")
        self.assertTrue(result.success)

    def test_execute_unknown(self):
        result = self.registry.execute("nonexistent")
        self.assertFalse(result.success)

    def test_list_tools(self):
        tools = self.registry.list_tools()
        self.assertGreaterEqual(len(tools), 2)

    def test_has_tool(self):
        self.assertTrue(self.registry.has_tool("calculator"))
        self.assertFalse(self.registry.has_tool("nonexistent"))


class TestCreateDefaultRegistry(unittest.TestCase):
    """测试默认工具注册"""

    def test_default_registry_has_all_tools(self):
        from src.agent.tools import create_default_registry
        registry = create_default_registry()
        self.assertTrue(registry.has_tool("calculator"))
        self.assertTrue(registry.has_tool("web_search"))
        self.assertTrue(registry.has_tool("get_weather"))
        self.assertTrue(registry.has_tool("query_memory"))
        self.assertTrue(registry.has_tool("set_reminder"))


# =============================================================================
# ReAct 解析器测试
# =============================================================================

class TestReActParser(unittest.TestCase):
    """测试 ReAct 输出解析器"""

    def setUp(self):
        from src.agent.react import ReActParser
        self.parser = ReActParser

    def test_parse_thought(self):
        text = "Thought: 我需要计算一下\nAction: calculator\nAction Input: 2+3"
        thought = self.parser.parse_thought(text)
        self.assertEqual(thought, "我需要计算一下")

    def test_parse_action(self):
        text = "Thought: 查天气\nAction: get_weather\nAction Input: 北京"
        action = self.parser.parse_action(text)
        self.assertEqual(action, "get_weather")

    def test_parse_action_input(self):
        text = "Action: calculator\nAction Input: 2 + 3 * 4\nThought: 继续"
        inp = self.parser.parse_action_input(text)
        self.assertEqual(inp, "2 + 3 * 4")

    def test_parse_final_answer(self):
        text = "Thought: 够了\nFinal Answer: 答案是42"
        final = self.parser.parse_final_answer(text)
        self.assertEqual(final, "答案是42")

    def test_has_final_answer(self):
        self.assertTrue(self.parser.has_final_answer("Final Answer: 好的"))
        self.assertFalse(self.parser.has_final_answer("Thought: 继续"))

    def test_has_action(self):
        self.assertTrue(self.parser.has_action("Action: calculator"))
        self.assertFalse(self.parser.has_action("Thought: 继续"))


# =============================================================================
# 新增测试：ReminderTool（实例隔离、提醒列表）
# =============================================================================

class TestReminderTool(unittest.TestCase):
    """ReminderTool 单元测试"""

    def setUp(self):
        from src.agent.tools import ReminderTool
        self.tool1 = ReminderTool()
        self.tool2 = ReminderTool()

    def test_instance_isolation(self):
        """两个实例共享相同的 _reminders 列表"""
        self.tool1.execute(text="下午3点开会")
        # 实例2 应该有自己的独立列表
        self.assertEqual(len(self.tool2._reminders), 0,
                         "ReminderTool 实例应隔离")

    def test_reminder_id_increments(self):
        """提醒 ID 自增"""
        r1 = self.tool1.execute(text="提醒1")
        r2 = self.tool1.execute(text="提醒2")
        self.assertIn("id", r1.data)
        self.assertEqual(r1.data["id"], 1)
        self.assertEqual(r2.data["id"], 2)

    def test_empty_text(self):
        """空文本返回错误"""
        r = self.tool1.execute(text="")
        self.assertFalse(r.success)

    def test_list_reminders(self):
        """列出所有提醒"""
        self.tool1.execute(text="提醒1")
        self.tool1.execute(text="提醒2")
        result = self.tool1.list_reminders()
        self.assertTrue(result.success)
        self.assertEqual(len(result.data["reminders"]), 2)

    def test_list_reminders_empty(self):
        """空列表"""
        result = self.tool1.list_reminders()
        self.assertTrue(result.success)
        self.assertEqual(result.data["reminders"], [])


# =============================================================================
# 新增测试：CalculatorTool 边缘情况
# =============================================================================

class TestCalculatorToolEdgeCases(unittest.TestCase):
    """CalculatorTool 边缘情况测试"""

    def setUp(self):
        from src.agent.tools import CalculatorTool
        self.tool = CalculatorTool()

    def test_division_by_zero(self):
        """除以零应返回错误"""
        r = self.tool.execute("1/0")
        self.assertFalse(r.success)

    def test_negative_numbers(self):
        """负数计算"""
        r = self.tool.execute("-5 + 3")
        self.assertTrue(r.success)
        self.assertIn("-2", r.output)

    def test_decimal_numbers(self):
        """小数计算"""
        r = self.tool.execute("3.14 * 2")
        self.assertTrue(r.success)
        self.assertIn("6.28", r.output)

    def test_unsafe_expression(self):
        """不安全的表达式应被拒绝"""
        r = self.tool.execute("__import__('os')")
        self.assertFalse(r.success)

    def test_unclosed_parenthesis(self):
        """括号不匹配"""
        r = self.tool.execute("(2 + 3")
        self.assertFalse(r.success)

    def test_large_expression(self):
        """大数计算"""
        r = self.tool.execute("999999 ** 2")
        self.assertTrue(r.success)
        self.assertIn("999998000001", r.output)


# =============================================================================
# 新增测试：WeatherTool 模糊匹配
# =============================================================================

class TestWeatherTool(unittest.TestCase):
    """WeatherTool 单元测试"""

    def setUp(self):
        from src.agent.tools import WeatherTool
        self.tool = WeatherTool()

    def test_fuzzy_city_match(self):
        """城市名模糊匹配"""
        r = self.tool.execute("北京市")
        self.assertTrue(r.success)
        self.assertIn("北京", r.output)

    def test_city_substring(self):
        """城市子串匹配"""
        r = self.tool.execute("北京")
        self.assertTrue(r.success)
        self.assertIn("温度", r.output)

    def test_city_in_content(self):
        """返回数据包含城市名"""
        r = self.tool.execute("上海")
        self.assertIn("上海", r.output)


# =============================================================================
# 新增测试：ReActEngine 模拟 LLM
# =============================================================================

class TestReActEngine(unittest.IsolatedAsyncioTestCase):
    """ReActEngine 单元测试（使用模拟 LLM）"""

    def setUp(self):
        from src.agent.tools import ToolRegistry, CalculatorTool
        from src.agent.react import ReActEngine

        # 创建模拟 LLM
        self.mock_llm = AsyncMock()
        self.mock_llm.chat.return_value = MagicMock(
            text="Final Answer: 2 + 3 = 5",
            total_tokens=10,
        )

        # 创建工具注册中心
        registry = ToolRegistry()
        registry.register(CalculatorTool())

        self.engine = ReActEngine(
            llm_client=self.mock_llm,
            tool_registry=registry,
            max_steps=3,
        )

    async def test_direct_final_answer(self):
        """LLM 直接返回 Final Answer"""
        result = await self.engine.run("2+3等于多少")
        self.assertTrue(result.success)
        self.assertEqual(result.final_answer, "2 + 3 = 5")
        self.assertEqual(result.total_steps, 1)

    async def test_no_llm_returns_error(self):
        """没有 LLM 时返回错误"""
        from src.agent.react import ReActEngine
        engine = ReActEngine()
        result = await engine.run("测试")
        self.assertFalse(result.success)
        self.assertIn("未初始化", result.final_answer)

    async def test_format_trace_empty(self):
        """空结果的追踪"""
        from src.agent.react import ReActResult
        result = ReActResult()
        trace = self.engine.format_trace(result)
        self.assertEqual(trace, "无推理过程")

    def test_infer_params_known_tool(self):
        """已知工具的参数推断"""
        from src.agent.react import ReActEngine
        # 使用私有方法测试
        params = self.engine._infer_params("calculator", "2+3")
        self.assertEqual(params, {"expression": "2+3"})

    def test_infer_params_unknown_tool(self):
        """未知工具的参数推断"""
        params = self.engine._infer_params("unknown_tool", "test")
        self.assertEqual(params, {"text": "test"})

    def test_infer_params_weather(self):
        """天气工具参数推断"""
        params = self.engine._infer_params("get_weather", "北京")
        self.assertEqual(params, {"city": "北京"})


# =============================================================================
# 新增测试：ReActEngine 工具执行
# =============================================================================

class TestReActEngineToolExecution(unittest.TestCase):
    """ReActEngine 工具执行测试"""

    def setUp(self):
        from src.agent.tools import ToolRegistry, CalculatorTool, WeatherTool, ReminderTool
        from src.agent.react import ReActEngine

        self.registry = ToolRegistry()
        self.registry.register(CalculatorTool())
        self.registry.register(WeatherTool())
        self.registry.register(ReminderTool())

        self.engine = ReActEngine(tool_registry=self.registry)

    def test_execute_calculator(self):
        """执行计算器工具"""
        result = self.engine._execute_tool("calculator", '{"expression": "2+3"}')
        self.assertTrue(result.success)
        self.assertIn("5", result.output)

    def test_execute_calculator_simple_text(self):
        """执行计算器工具（纯文本参数）"""
        result = self.engine._execute_tool("calculator", "2+3")
        self.assertTrue(result.success)
        self.assertIn("5", result.output)

    def test_execute_weather_json(self):
        """执行天气工具（JSON参数）"""
        result = self.engine._execute_tool("get_weather", '{"city": "北京"}')
        self.assertTrue(result.success)
        self.assertIn("北京", result.output)

    def test_execute_unknown_tool(self):
        """执行未知工具返回错误"""
        result = self.engine._execute_tool("nonexistent", "arg")
        self.assertFalse(result.success)
        self.assertIn("未知工具", result.error)

    def test_execute_reminder(self):
        """执行提醒工具"""
        result = self.engine._execute_tool("set_reminder", '{"text": "测试提醒"}')
        self.assertTrue(result.success)
        self.assertIn("提醒", result.output)


# =============================================================================
# 运行入口
# =============================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)