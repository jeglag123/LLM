"""Step 9 tests: official LoCoMo subset, 3-stage evolution API, and CLI integration."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from src.agent.conversation import ConversationAgent
from src.agent.session_store import SessionStore
from src.api.app import create_app
from src.api.schemas import EvaluationEvolution
from src.evaluation.benchmark import BenchmarkRunner
from src.memory.storage import MemoryStore
from tools.run_evaluation import ALL_DATASETS, _write_combined_ablation_markdown, build_parser

PROJECT_ROOT = Path(__file__).parent.parent
BENCH_DIR = PROJECT_ROOT / "data" / "benchmarks"
REAL_EVAL_DIR = PROJECT_ROOT / "output" / "evaluations"

EXPECTED_EIGHT_METHODS = [
    "ablation_full",
    "ablation_no_semantic",
    "ablation_no_recency",
    "ablation_no_importance",
    "ablation_no_graph",
    "ablation_no_bm25",
    "baseline_vector_only",
    "baseline_bm25_only",
]


class DeterministicHashEmbedder:
    """Fast deterministic n-gram hash embedder for isolated unit tests."""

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


class _FakeLLM:
    active_provider = "mock"
    providers = {"mock": {"model": "fixture"}}

    async def chat(self, messages: list[dict], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(text="ok", total_tokens=4)


def _snapshot_data_files() -> dict[str, tuple[int, str]]:
    data_dir = PROJECT_ROOT / "data"
    snap: dict[str, tuple[int, str]] = {}
    for target in ("chroma/chroma.sqlite3", "memory_graph.json", "conversations.json", "call_logs.db"):
        p = data_dir / target
        if p.exists():
            snap[target] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
    return snap


def _make_suite_payload(
    dataset: str,
    num_queries: int,
    full_mrr: float,
    full_r1: float,
    full_r5: float,
    full_ndcg5: float,
    no_bm25_mrr: float,
    vec_mrr: float,
    bm25_mrr: float,
) -> dict:
    """Build a minimal valid ablation_suite_<dataset>.json payload for testing."""

    def _entry(method: str, mrr: float, r1: float, r5: float, ndcg5: float) -> dict:
        return {
            "dataset_name": dataset,
            "method_name": method,
            "recall_at_1": r1,
            "recall_at_5": r5,
            "recall_at_10": min(1.0, r5),
            "mrr": mrr,
            "ndcg_at_5": ndcg5,
            "ndcg_at_10": ndcg5,
            "token_efficiency": 500.0,
            "avg_latency_ms": 10.0,
            "total_queries": num_queries,
            "num_queries": num_queries,
            "timestamp": "2026-12-31T00:00:00+00:00",
            "category_breakdown": {},
        }

    full = _entry("ablation_full", full_mrr, full_r1, full_r5, full_ndcg5)
    ablations = [
        full,
        _entry("ablation_no_semantic", max(0.0, full_mrr - 0.05), full_r1, full_r5, full_ndcg5),
        _entry("ablation_no_recency", max(0.0, full_mrr - 0.02), full_r1, full_r5, full_ndcg5),
        _entry("ablation_no_importance", full_mrr, full_r1, full_r5, full_ndcg5),
        _entry("ablation_no_graph", full_mrr, full_r1, full_r5, full_ndcg5),
        _entry("ablation_no_bm25", no_bm25_mrr, full_r1, full_r5, full_ndcg5),
        _entry("baseline_vector_only", vec_mrr, full_r1, full_r5, full_ndcg5),
        _entry("baseline_bm25_only", bm25_mrr, full_r1, full_r5, full_ndcg5),
    ]
    return {
        "id": f"ablation_suite_{dataset}",
        "dataset": dataset,
        "metrics": full,
        "ablations": ablations,
        "category_breakdown": {},
        "summary": {"dataset": dataset, "num_queries": num_queries, "ablation_count": len(ablations)},
        "timestamp": "2026-12-31T00:00:00+00:00",
    }


# =============================================================================
# 1. Config Registration & Official LoCoMo Loading
# =============================================================================


def test_evaluation_yaml_registers_locomo_official() -> None:
    """config/evaluation.yaml must declare locomo_official pointing to the existing JSON file."""
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "evaluation.yaml").read_text(encoding="utf-8"))
    datasets = cfg["datasets"]
    assert "locomo_official" in datasets
    entry = datasets["locomo_official"]
    assert entry["enabled"] is True
    assert entry["data_path"] == "data/benchmarks/locomo_official_subset.json"
    assert (PROJECT_ROOT / entry["data_path"]).exists()
    assert "LoCoMo" in entry.get("description", "")


def test_locomo_official_loading_and_historical_timestamps() -> None:
    """Loader must ingest all 102 memories, 83 edges, 56 queries with 4 categories and historical timestamps."""
    raw = json.loads((BENCH_DIR / "locomo_official_subset.json").read_text(encoding="utf-8"))
    assert len(raw["memories"]) == 102
    assert len(raw["edges"]) == 83
    assert len(raw["queries"]) == 56

    runner = BenchmarkRunner()
    embedder = DeterministicHashEmbedder()
    ref_time = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)

    with runner._isolated_retriever(embedder=embedder) as retriever:
        samples = runner.load_dataset("locomo_official", retriever=retriever, reference_time=ref_time)
        assert len(samples) == 56

        cat_counts = Counter(s.category for s in samples)
        assert cat_counts == {
            "multi_hop": 15,
            "temporal": 15,
            "open_domain": 11,
            "single_hop": 15,
        }

        active_entries = retriever._store.get_all_active()
        assert len(active_entries) == 102
        assert retriever._graph.G.number_of_nodes() == 102
        assert retriever._graph.G.number_of_edges() == 83

        # Verify days_ago conversion into distinct historical timestamps and recency values
        oldest_raw = max(raw["memories"], key=lambda m: float(m["days_ago"]))
        newest_raw = min(raw["memories"], key=lambda m: float(m["days_ago"]))
        oldest = retriever._store.get(oldest_raw["id"])
        newest = retriever._store.get(newest_raw["id"])
        assert oldest is not None and newest is not None
        assert oldest.recall_count == 0
        assert oldest.stability == pytest.approx(1.0)
        assert oldest.timestamp != newest.timestamp

        oldest_scored = retriever._compute_scores(oldest, oldest.embedding, ref_time, 0.0, 0, 0.0)
        newest_scored = retriever._compute_scores(newest, newest.embedding, ref_time, 0.0, 0, 0.0)
        assert oldest_scored.days_since_recall == pytest.approx(float(oldest_raw["days_ago"]), abs=0.2)
        assert newest_scored.days_since_recall == pytest.approx(float(newest_raw["days_ago"]), abs=0.2)
        assert newest_scored.score_recency > oldest_scored.score_recency + 0.8


# =============================================================================
# 2. Isolated 8-Way Ablation on locomo_official
# =============================================================================


def test_locomo_official_isolated_8way_ablation(tmp_path: Path) -> None:
    """run_isolated_ablation('locomo_official') must run all 8 configs in sandbox with zero pollution."""
    before = _snapshot_data_files()
    runner = BenchmarkRunner()
    runner.output_dir = tmp_path / "eval_out"
    embedder = DeterministicHashEmbedder()

    results = runner.run_isolated_ablation(
        embedder=embedder,
        dataset_name="locomo_official",
        include_baselines=True,
        save_reports=False,
    )
    after = _snapshot_data_files()
    assert before == after

    assert [m.method_name for m in results] == EXPECTED_EIGHT_METHODS
    expected_cats = {"multi_hop", "temporal", "open_domain", "single_hop"}
    for metrics in results:
        d = metrics.to_dict()
        assert d["dataset_name"] == "locomo_official"
        assert d["num_queries"] == d["total_queries"] == 56
        assert 0.0 <= d["recall_at_1"] <= d["recall_at_5"] <= d["recall_at_10"] <= 1.0
        assert 0.0 <= d["mrr"] <= 1.0
        assert 0.0 <= d["ndcg_at_5"] <= 1.0
        assert 0.0 <= d["ndcg_at_10"] <= 1.0
        assert set(d["category_breakdown"].keys()) == expected_cats
        assert sum(int(v["num_queries"]) for v in d["category_breakdown"].values()) == 56


# =============================================================================
# 3. API End-to-End: POST /api/evaluation/run & GET /api/evaluation/reports
# =============================================================================


def test_api_evaluation_run_and_reports_for_locomo_official(tmp_path: Path) -> None:
    """POST /api/evaluation/run supports locomo_official and GET /api/evaluation/reports ignores subdirs."""
    eval_dir = tmp_path / "reports"
    # Populate subdirectories that must NOT leak into GET /api/evaluation/reports
    for subdir in ("pre_calibration", "stage1_cosine_gate", "legacy_202607"):
        sub = eval_dir / subdir
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "ablation_suite_chinese_longmem.json").write_text("{}", encoding="utf-8")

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
            eval_dir=eval_dir,
        )
        with TestClient(app) as client:
            resp = client.post("/api/evaluation/run", json={"dataset": "locomo_official", "ablation": True})
            assert resp.status_code == 200
            body = resp.json()
            assert body["dataset"] == "locomo_official"
            assert body["metrics"]["num_queries"] == 56
            assert set(body["category_breakdown"].keys()) == {
                "multi_hop",
                "temporal",
                "open_domain",
                "single_hop",
            }
            assert len(body["ablations"]) == 8
            assert [item["method_name"] for item in body["ablations"]] == EXPECTED_EIGHT_METHODS
            assert store.get_all_active() == []

            reports_resp = client.get("/api/evaluation/reports")
            assert reports_resp.status_code == 200
            reports = reports_resp.json()["reports"]
            assert len(reports) == 1
            assert reports[0]["name"] == f"{body['id']}.json"
            assert reports[0]["status"] == "ok"
            assert reports[0]["summary"]["dataset"] == "locomo_official"
            assert reports[0]["summary"]["ablation_count"] == 8
    finally:
        store.client.close()


# =============================================================================
# 4. GET /api/evaluation/evolution Contract & Real Snapshot Verification
# =============================================================================


def test_api_evaluation_evolution_contract_and_partial_stages(tmp_path: Path) -> None:
    """GET /api/evaluation/evolution enforces dataset/stage order, schema, and graceful missing-stage handling."""
    eval_dir = tmp_path / "eval_snapshots"
    (eval_dir / "pre_calibration").mkdir(parents=True)
    (eval_dir / "stage1_cosine_gate").mkdir(parents=True)

    # chinese_longmem: all 3 stages
    (eval_dir / "pre_calibration" / "ablation_suite_chinese_longmem.json").write_text(
        json.dumps(_make_suite_payload("chinese_longmem", 72, 0.70, 0.55, 0.90, 0.75, 0.72, 0.85, 0.69)),
        encoding="utf-8",
    )
    (eval_dir / "stage1_cosine_gate" / "ablation_suite_chinese_longmem.json").write_text(
        json.dumps(_make_suite_payload("chinese_longmem", 72, 0.77, 0.62, 0.97, 0.82, 0.88, 0.85, 0.69)),
        encoding="utf-8",
    )
    (eval_dir / "ablation_suite_chinese_longmem.json").write_text(
        json.dumps(_make_suite_payload("chinese_longmem", 72, 0.89, 0.80, 0.99, 0.92, 0.88, 0.85, 0.71)),
        encoding="utf-8",
    )

    # locomo_official: only stage2 exists
    (eval_dir / "ablation_suite_locomo_official.json").write_text(
        json.dumps(_make_suite_payload("locomo_official", 56, 0.64, 0.50, 0.86, 0.70, 0.61, 0.58, 0.52)),
        encoding="utf-8",
    )

    # locomo_subset: pre_calibration malformed (skipped gracefully) + stage2 valid
    (eval_dir / "pre_calibration" / "ablation_suite_locomo_subset.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )
    (eval_dir / "ablation_suite_locomo_subset.json").write_text(
        json.dumps(_make_suite_payload("locomo_subset", 28, 0.82, 0.68, 0.96, 0.86, 0.75, 0.75, 0.73)),
        encoding="utf-8",
    )

    store = MemoryStore(str(tmp_path / "chroma"))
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
            eval_dir=eval_dir,
        )
        with TestClient(app) as client:
            resp = client.get("/api/evaluation/evolution")
            assert resp.status_code == 200
            parsed = EvaluationEvolution.model_validate(resp.json())

            assert [d.dataset for d in parsed.datasets] == [
                "chinese_longmem",
                "locomo_official",
                "locomo_subset",
            ]

            cl = parsed.datasets[0]
            assert cl.num_queries == 72
            assert [s.stage for s in cl.stages] == [
                "pre_calibration",
                "stage1_cosine_gate",
                "stage2_bm25_saturation",
            ]
            assert cl.stages[2].ablation_full_mrr == pytest.approx(0.89)
            assert cl.stages[2].ablation_full_r1 == pytest.approx(0.80)
            assert cl.stages[2].ablation_full_r5 == pytest.approx(0.99)
            assert cl.stages[2].ablation_full_ndcg5 == pytest.approx(0.92)
            assert cl.stages[2].ablation_no_bm25_mrr == pytest.approx(0.88)
            assert cl.stages[2].baseline_vector_mrr == pytest.approx(0.85)
            assert cl.stages[2].baseline_bm25_mrr == pytest.approx(0.71)

            lo = parsed.datasets[1]
            assert lo.num_queries == 56
            assert [s.stage for s in lo.stages] == ["stage2_bm25_saturation"]
            assert lo.stages[0].ablation_full_mrr == pytest.approx(0.64)

            ls = parsed.datasets[2]
            assert ls.num_queries == 28
            assert [s.stage for s in ls.stages] == ["stage2_bm25_saturation"]
    finally:
        store.client.close()


def test_api_evaluation_evolution_empty_dir_returns_empty_list(tmp_path: Path) -> None:
    """Missing or empty evaluation directory must return HTTP 200 with datasets=[]."""
    store = MemoryStore(str(tmp_path / "chroma"))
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
            eval_dir=tmp_path / "nonexistent_evals",
        )
        with TestClient(app) as client:
            resp = client.get("/api/evaluation/evolution")
            assert resp.status_code == 200
            assert resp.json() == {"datasets": []}
    finally:
        store.client.close()


def test_api_evaluation_evolution_reads_real_project_snapshots_readonly(tmp_path: Path) -> None:
    """Read-only check against output/evaluations/ must return 3/1/3 stages matching source JSON."""
    store = MemoryStore(str(tmp_path / "chroma"))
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
            eval_dir=REAL_EVAL_DIR,
        )
        with TestClient(app) as client:
            resp = client.get("/api/evaluation/evolution")
            assert resp.status_code == 200
            parsed = EvaluationEvolution.model_validate(resp.json())

            assert [d.dataset for d in parsed.datasets] == [
                "chinese_longmem",
                "locomo_official",
                "locomo_subset",
            ]
            by_ds = {d.dataset: d for d in parsed.datasets}

            assert [s.stage for s in by_ds["chinese_longmem"].stages] == [
                "pre_calibration",
                "stage1_cosine_gate",
                "stage2_bm25_saturation",
            ]
            assert by_ds["chinese_longmem"].num_queries == 72

            assert [s.stage for s in by_ds["locomo_official"].stages] == [
                "stage2_bm25_saturation",
            ]
            assert by_ds["locomo_official"].num_queries == 56

            assert [s.stage for s in by_ds["locomo_subset"].stages] == [
                "pre_calibration",
                "stage1_cosine_gate",
                "stage2_bm25_saturation",
            ]
            assert by_ds["locomo_subset"].num_queries == 28

            # Cross-check stage2 MRR values directly against source JSON on disk
            for ds_key in ("chinese_longmem", "locomo_official", "locomo_subset"):
                src = json.loads((REAL_EVAL_DIR / f"ablation_suite_{ds_key}.json").read_text(encoding="utf-8"))
                by_method = {m["method_name"]: m for m in src["ablations"]}
                stage2 = by_ds[ds_key].stages[-1]
                assert stage2.ablation_full_mrr == pytest.approx(float(by_method["ablation_full"]["mrr"]))
                assert stage2.ablation_no_bm25_mrr == pytest.approx(float(by_method["ablation_no_bm25"]["mrr"]))
                assert stage2.baseline_vector_mrr == pytest.approx(float(by_method["baseline_vector_only"]["mrr"]))
                assert stage2.baseline_bm25_mrr == pytest.approx(float(by_method["baseline_bm25_only"]["mrr"]))
    finally:
        store.client.close()


# =============================================================================
# 5. CLI Parser & Combined Markdown Merging
# =============================================================================


def test_cli_parser_and_combined_markdown_merges_existing_suites(tmp_path: Path) -> None:
    """tools/run_evaluation.py must accept locomo_official/all and preserve other suites when rendering md."""
    parser = build_parser()
    args_official = parser.parse_args(["--dataset", "locomo_official", "--ablation"])
    assert args_official.dataset == "locomo_official"
    assert args_official.ablation is True

    args_all = parser.parse_args(["--dataset", "all", "--ablation"])
    assert args_all.dataset == "all"
    assert args_all.ablation is True
    assert ALL_DATASETS == ("chinese_longmem", "locomo_subset", "locomo_official")

    # Verify _write_combined_ablation_markdown merges all 3 suites + evolution table
    for ds_key, nq in (("chinese_longmem", 72), ("locomo_official", 56), ("locomo_subset", 28)):
        (tmp_path / f"ablation_suite_{ds_key}.json").write_text(
            json.dumps(_make_suite_payload(ds_key, nq, 0.80, 0.70, 0.95, 0.85, 0.78, 0.75, 0.65)),
            encoding="utf-8",
        )
    md_path = _write_combined_ablation_markdown(tmp_path)
    text = md_path.read_text(encoding="utf-8")
    assert "## 数据集: chinese_longmem" in text
    assert "## 数据集: locomo_official" in text
    assert "## 数据集: locomo_subset" in text
    assert "三阶段检索校准演进对比" in text
    assert "## 客观机理分析" in text
