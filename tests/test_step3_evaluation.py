"""Step 3 tests: structured datasets, isolated sandbox, 8-way ablation, and evaluation API."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.evaluation.benchmark import BenchmarkRunner, _BM25OnlyRetriever
from src.memory.forgetting import ForgettingMechanism
from src.memory.graph import MemoryGraph
from src.memory.storage import MemoryEntry, MemoryStore
from src.retrieval.hybrid import HybridRetriever

PROJECT_ROOT = Path(__file__).parent.parent
BENCH_DIR = PROJECT_ROOT / "data" / "benchmarks"


class DeterministicHashEmbedder:
    """Fast deterministic n-gram hash embedder for unit tests (no BGE-M3 download/CPU cost)."""

    dim = 64

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = text.strip().lower()
        if not cleaned:
            vec[0] = 1.0
            return vec
        tokens = [cleaned[i : i + 2] for i in range(max(1, len(cleaned) - 1))]
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = digest[0] % self.dim
            sign = 1.0 if (digest[1] & 1) else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def encode(self, texts: str | list[str]) -> np.ndarray:
        if isinstance(texts, str):
            return self._embed_one(texts)
        return np.stack([self._embed_one(t) for t in texts], axis=0)


# =============================================================================
# 1. Dataset Integrity & Schema Validation
# =============================================================================


def test_chinese_longmem_dataset_integrity() -> None:
    """Validate memory count, edges, 5 categories, references, time span, importance & stability."""
    path = BENCH_DIR / "chinese_longmem_eval.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert {"metadata", "memories", "edges", "queries"} <= set(data.keys())

    memories = data["memories"]
    edges = data["edges"]
    queries = data["queries"]

    assert 70 <= len(memories) <= 90
    assert 30 <= len(edges) <= 50
    assert 60 <= len(queries) <= 80

    mem_ids = [m["id"] for m in memories]
    assert len(mem_ids) == len(set(mem_ids))
    mem_id_set = set(mem_ids)

    layers = Counter(m["layer"] for m in memories)
    assert layers["episodic"] > layers["semantic"] >= 5

    days = [float(m["days_ago"]) for m in memories]
    assert min(days) <= 2.0 and max(days) >= 75.0

    importances = [float(m["importance"]) for m in memories]
    assert sum(1 for v in importances if v <= 3) >= 8
    assert sum(1 for v in importances if 5 <= v <= 7) >= 20
    assert sum(1 for v in importances if v >= 8) >= 15

    fm = ForgettingMechanism(tau_days=14.0, recall_boost_factor=0.3)
    for m in memories:
        assert 0 <= int(m["recall_count"]) <= 6
        expected_s = round(fm.apply_recall_boost(1.0, int(m["recall_count"])), 2)
        assert float(m["stability"]) == pytest.approx(expected_s, abs=1e-4)
        assert 0.0 <= float(m.get("last_recalled_days_ago", m["days_ago"])) <= float(m["days_ago"])

    valid_relations = {"related", "elaborates", "causes", "contradicts"}
    for edge in edges:
        assert edge["source"] in mem_id_set and edge["target"] in mem_id_set
        assert edge["source"] != edge["target"]
        assert edge["relation"] in valid_relations
        assert 0.0 < float(edge["weight"]) <= 1.0

    q_ids = [q["sample_id"] for q in queries]
    assert len(q_ids) == len(set(q_ids))
    cat_counts = Counter(q["category"] for q in queries)
    expected_cats = {"semantic", "temporal", "importance", "multi_hop_graph", "lexical_proper_noun"}
    assert set(cat_counts.keys()) == expected_cats
    for cat in expected_cats:
        assert cat_counts[cat] >= 12
    for q in queries:
        assert q["ground_truth_ids"]
        assert set(q["ground_truth_ids"]) <= mem_id_set


def test_locomo_subset_dataset_integrity() -> None:
    """Validate LoCoMo-compatible multi-session schema, 4 classic categories, and metadata honesty."""
    path = BENCH_DIR / "locomo_subset.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data["metadata"]
    assert meta.get("schema") == "LoCoMo-compatible benchmark schema"
    assert "source_note" in meta and meta["source_note"]

    memories = data["memories"]
    edges = data["edges"]
    queries = data["queries"]

    assert 50 <= len(memories) <= 70
    assert 25 <= len(queries) <= 30
    assert len(edges) >= 25

    mem_ids = {m["id"] for m in memories}
    assert len(mem_ids) == len(memories)
    sessions = {m["session_id"] for m in memories}
    assert len(sessions) >= 10

    for edge in edges:
        assert edge["source"] in mem_ids and edge["target"] in mem_ids
    cat_counts = Counter(q["category"] for q in queries)
    expected_cats = {"single_hop", "temporal_reasoning", "multi_hop", "preference_evolution"}
    assert set(cat_counts.keys()) == expected_cats
    for cat in expected_cats:
        assert cat_counts[cat] >= 6
    for q in queries:
        assert q["ground_truth_ids"] and set(q["ground_truth_ids"]) <= mem_ids


# =============================================================================
# 2. Sandbox Isolation, Exception Cleanup & Historical Recency
# =============================================================================


def _snapshot_data_files() -> dict[str, tuple[int, str]]:
    data_dir = PROJECT_ROOT / "data"
    snap: dict[str, tuple[int, str]] = {}
    for target in ("chroma/chroma.sqlite3", "memory_graph.json", "call_logs.db"):
        p = data_dir / target
        if p.exists():
            snap[target] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
    return snap


def test_isolated_ablation_zero_production_pollution_and_8_configs(tmp_path: Path) -> None:
    """Running isolated 8-way ablation must not modify production data/ and returns full breakdown."""
    before = _snapshot_data_files()
    runner = BenchmarkRunner()
    runner.output_dir = tmp_path / "eval_out"
    embedder = DeterministicHashEmbedder()

    results = runner.run_isolated_ablation(
        embedder=embedder,
        dataset_name="chinese_longmem",
        include_baselines=True,
        save_reports=True,
    )
    after = _snapshot_data_files()
    assert before == after

    expected_methods = [
        "ablation_full",
        "ablation_no_semantic",
        "ablation_no_recency",
        "ablation_no_importance",
        "ablation_no_graph",
        "ablation_no_bm25",
        "baseline_vector_only",
        "baseline_bm25_only",
    ]
    assert [m.method_name for m in results] == expected_methods

    expected_cats = {"semantic", "temporal", "importance", "multi_hop_graph", "lexical_proper_noun"}
    for m in results:
        d = m.to_dict()
        assert d["num_queries"] == d["total_queries"] == 72
        assert 0.0 <= d["recall_at_1"] <= d["recall_at_5"] <= d["recall_at_10"] <= 1.0
        assert 0.0 <= d["mrr"] <= 1.0
        assert 0.0 <= d["ndcg_at_5"] <= 1.0 and 0.0 <= d["ndcg_at_10"] <= 1.0
        assert d["avg_latency_ms"] >= 0.0
        assert set(d["category_breakdown"].keys()) == expected_cats
        assert sum(v["num_queries"] for v in d["category_breakdown"].values()) == 72

    md_file = runner.output_dir / "ablation_comparison.md"
    assert md_file.exists()
    md_text = md_file.read_text(encoding="utf-8")
    for method in expected_methods:
        assert method in md_text


def test_ablation_exception_restores_retriever_and_cleans_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception mid-ablation must still restore set_ablation([]) and delete sandbox dir."""
    runner = BenchmarkRunner()
    runner.output_dir = tmp_path / "out"
    embedder = DeterministicHashEmbedder()

    created_dirs: list[Path] = []
    real_isolated = runner._isolated_retriever

    from contextlib import contextmanager

    @contextmanager
    def spy_isolated(*args: object, **kwargs: object):
        with real_isolated(*args, **kwargs) as retriever:
            created_dirs.append(Path(retriever._store.persist_dir).parent)
            yield retriever

    monkeypatch.setattr(runner, "_isolated_retriever", spy_isolated)

    call_count = 0
    real_run = runner.run_benchmark

    def fail_on_second(*args: object, **kwargs: object):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("simulated mid-ablation crash")
        return real_run(*args, **kwargs)

    monkeypatch.setattr(runner, "run_benchmark", fail_on_second)
    with pytest.raises(RuntimeError, match="simulated mid-ablation crash"):
        runner.run_isolated_ablation(embedder=embedder, dataset_name="locomo_subset", save_reports=False)

    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()

    # Also verify direct run_ablation_study restores flags on exception
    store = MemoryStore(str(tmp_path / "direct_chroma"))
    try:
        retriever = HybridRetriever()
        retriever.bind_components(
            store=store,
            embedder=embedder,
            graph=MemoryGraph(),
            forgetting=ForgettingMechanism(),
        )
        baseline = (
            retriever.alpha,
            retriever.beta,
            retriever.gamma,
            retriever.delta,
            retriever.epsilon,
            retriever.enable_semantic,
            retriever.enable_bm25,
        )
        call_count = 0
        with pytest.raises(RuntimeError, match="simulated mid-ablation crash"):
            runner.run_ablation_study(retriever, dataset_name="locomo_subset", save_reports=False)
        assert (
            retriever.alpha,
            retriever.beta,
            retriever.gamma,
            retriever.delta,
            retriever.epsilon,
            retriever.enable_semantic,
            retriever.enable_bm25,
        ) == baseline
    finally:
        store.client.close()


def test_historical_days_ago_produces_real_recency_differentiation(tmp_path: Path) -> None:
    """Injected structured memories must carry real historical timestamps so recency varies strongly."""
    runner = BenchmarkRunner()
    embedder = DeterministicHashEmbedder()
    ref_time = datetime.now(timezone.utc)

    with runner._isolated_retriever(embedder=embedder) as retriever:
        runner.load_dataset("chinese_longmem", retriever=retriever, reference_time=ref_time)
        old_entry = retriever._store.get("mem_013")  # 86 days ago, recall_count=0
        new_entry = retriever._store.get("mem_014")  # 2 days ago, recall_count=5, last_recalled=1d
        assert old_entry is not None and new_entry is not None
        assert old_entry.timestamp != new_entry.timestamp
        assert old_entry.last_recalled != new_entry.last_recalled

        old_scored = retriever._compute_scores(old_entry, old_entry.embedding, ref_time, 0.0, 0, 0.0)
        new_scored = retriever._compute_scores(new_entry, new_entry.embedding, ref_time, 0.0, 0, 0.0)

        assert old_scored.score_recency < 0.05
        assert new_scored.score_recency > 0.90
        assert new_scored.score_recency - old_scored.score_recency > 0.85
        assert old_scored.days_since_recall == pytest.approx(86.0, abs=0.2)
        assert new_scored.days_since_recall == pytest.approx(1.0, abs=0.2)


def test_baseline_bm25_only_does_not_call_vector_search() -> None:
    """Pure BM25 baseline must never invoke vector search or return zero-lexical vector hits."""

    class NoVectorStore:
        def __init__(self) -> None:
            self.entries = {
                "lex_hit": MemoryEntry(id="lex_hit", content="CUDA 12.4 PyTorch 2.4.1", embedding=[0.0, 1.0]),
                "vec_only": MemoryEntry(id="vec_only", content="天气很好适合散步", embedding=[1.0, 0.0]),
            }

        def search(self, *args: object, **kwargs: object) -> list[MemoryEntry]:
            raise AssertionError("baseline_bm25_only must not call vector search")

        def get(self, doc_id: str) -> MemoryEntry | None:
            return self.entries.get(doc_id)

        def get_all_active(self) -> list[MemoryEntry]:
            return list(self.entries.values())

    retriever = HybridRetriever()
    retriever.bind_components(store=NoVectorStore(), embedder=object(), graph=MemoryGraph())
    bm25_only = _BM25OnlyRetriever(retriever)

    hits = bm25_only.retrieve("CUDA 12.4", final_k=10)
    assert [h.memory_id for h in hits] == ["lex_hit"]
    assert hits[0].score_bm25 == pytest.approx(760 / 1041)
    assert bm25_only.retrieve("完全不存在的词条XYZ", final_k=10) == []


# =============================================================================
# 3. API Integration Tests for New Datasets & Reports
# =============================================================================


class _FakeLLM:
    active_provider = "mock"
    providers = {"mock": {"model": "fixture"}}

    async def chat(self, messages: list[dict], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(text="ok", total_tokens=4)


@pytest.mark.parametrize(
    ("dataset", "expected_queries", "expected_categories"),
    [
        (
            "chinese_longmem",
            72,
            {"semantic", "temporal", "importance", "multi_hop_graph", "lexical_proper_noun"},
        ),
        (
            "locomo_subset",
            28,
            {"single_hop", "temporal_reasoning", "multi_hop", "preference_evolution"},
        ),
    ],
)
def test_api_evaluation_run_and_reports_for_new_datasets(
    tmp_path: Path,
    dataset: str,
    expected_queries: int,
    expected_categories: set[str],
) -> None:
    """POST /api/evaluation/run and GET /api/evaluation/reports support both Step 3 datasets."""
    from fastapi.testclient import TestClient

    from src.agent.conversation import ConversationAgent
    from src.agent.session_store import SessionStore
    from src.api.app import create_app

    store = MemoryStore(str(tmp_path / "agent_chroma"))
    try:
        agent = ConversationAgent(
            data_dir=tmp_path / "agent_data",
            store=store,
            embedder=DeterministicHashEmbedder(),
            llm_client=_FakeLLM(),
        )
        app = create_app(
            agent=agent,
            session_store=SessionStore(tmp_path / "sessions.json"),
            eval_dir=tmp_path / "reports",
        )
        with TestClient(app) as client:
            resp = client.post("/api/evaluation/run", json={"dataset": dataset, "ablation": True})
            assert resp.status_code == 200
            body = resp.json()
            assert body["dataset"] == dataset
            assert body["metrics"]["num_queries"] == expected_queries
            assert set(body["category_breakdown"].keys()) == expected_categories
            assert body["summary"]["dataset"] == dataset
            assert body["summary"]["ablation_count"] == 8
            assert len(body["ablations"]) == 8
            assert {item["method_name"] for item in body["ablations"]} == {
                "ablation_full",
                "ablation_no_semantic",
                "ablation_no_recency",
                "ablation_no_importance",
                "ablation_no_graph",
                "ablation_no_bm25",
                "baseline_vector_only",
                "baseline_bm25_only",
            }
            # Agent's own store must remain completely empty
            assert store.get_all_active() == []

            reports_resp = client.get("/api/evaluation/reports")
            assert reports_resp.status_code == 200
            reports = reports_resp.json()["reports"]
            assert len(reports) == 1
            assert reports[0]["status"] == "ok"
            assert reports[0]["summary"]["dataset"] == dataset
            assert reports[0]["summary"]["ablation_count"] == 8
    finally:
        store.client.close()


def test_evaluation_yaml_registers_step3_datasets() -> None:
    """config/evaluation.yaml must declare both new datasets with existing paths."""
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "evaluation.yaml").read_text(encoding="utf-8"))
    datasets = cfg["datasets"]
    for key in ("chinese_longmem", "locomo_subset"):
        assert key in datasets
        assert datasets[key]["enabled"] is True
        assert (PROJECT_ROOT / datasets[key]["data_path"]).exists()
