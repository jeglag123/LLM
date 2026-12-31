"""Step 5a tests: semantic cosine calibration, graph seed selection, and relevance-gated priors."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from src.memory.forgetting import ForgettingMechanism
from src.memory.graph import MemoryGraph
from src.memory.storage import MemoryEntry
from src.retrieval.hybrid import HybridRetriever


class _InMemoryCandidateStore:
    """Controlled in-memory store for deterministic HybridRetriever unit tests."""

    def __init__(self, entries: list[MemoryEntry], vector_ids: list[str] | None = None) -> None:
        self.entries = {entry.id: entry for entry in entries}
        self.vector_ids = list(vector_ids) if vector_ids is not None else [e.id for e in entries]

    def search(
        self,
        *,
        query_embedding: list[float],
        n_results: int,
        where_filter: dict,
    ) -> list[MemoryEntry]:
        active = [
            self.entries[doc_id]
            for doc_id in self.vector_ids
            if doc_id in self.entries and self.entries[doc_id].status == where_filter.get("status", "active")
        ]
        return active[:n_results]

    def get(self, doc_id: str) -> MemoryEntry | None:
        return self.entries.get(doc_id)

    def get_all_active(self) -> list[MemoryEntry]:
        return [entry for entry in self.entries.values() if entry.status == "active"]


# =============================================================================
# 1. Zero-Clipped Cosine Similarity Boundaries
# =============================================================================


@pytest.mark.parametrize(
    ("entry_vec", "query_vec", "expected"),
    [
        ([1.0, 0.0], [1.0, 0.0], 1.0),
        ([0.5, math.sqrt(0.75)], [1.0, 0.0], 0.5),
        ([0.0, 1.0], [1.0, 0.0], 0.0),
        ([-0.4, math.sqrt(1.0 - 0.16)], [1.0, 0.0], 0.0),
        ([-1.0, 0.0], [1.0, 0.0], 0.0),
        ([3.0, 4.0], [6.0, 8.0], 1.0),
    ],
)
def test_semantic_score_zero_clipped_cosine_boundaries(
    entry_vec: list[float],
    query_vec: list[float],
    expected: float,
) -> None:
    """Positive cosines keep exact scale; orthogonal and negative cosines clip to 0.0."""
    entry = MemoryEntry(id="m1", content="test", embedding=entry_vec)
    assert HybridRetriever._semantic_score(entry, query_vec) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "bad_embedding",
    [
        [],
        [1.0, 0.0, 0.0],  # dimension mismatch against 2D query
        [0.0, 0.0],  # zero norm
        [float("nan"), 1.0],
        [float("inf"), 0.0],
        ["bad", "vector"],
        [[1.0, 0.0]],  # 2D matrix
        None,
    ],
)
def test_semantic_score_invalid_or_mismatched_vectors_return_zero(bad_embedding: object) -> None:
    """Missing, invalid, non-finite, zero-norm, or dimension-mismatched vectors score 0.0."""
    entry = MemoryEntry(id="bad", content="invalid")
    entry.embedding = bad_embedding  # type: ignore[assignment]
    assert HybridRetriever._semantic_score(entry, [1.0, 0.0]) == 0.0


# =============================================================================
# 2. Graph Seed Selection Without (2 * sim - 1) Inversion
# =============================================================================


def test_select_graph_seeds_uses_non_negative_cosine_and_threshold_boundary() -> None:
    """Seed relevance uses zero-clipped cosine directly and enforces strict > 0.35 threshold."""
    retriever = HybridRetriever()
    # Default weights: alpha=0.30, epsilon=0.20, weight_sum=0.50
    candidates = {
        # cos=0.60, bm25=0 -> relevance = (0.30*0.60)/0.50 = 0.36 > 0.35 (included)
        "pass_sem": MemoryEntry(id="pass_sem", embedding=[0.6, 0.8]),
        # cos=0.58333 -> (0.30*0.58333)/0.50 = 0.35 (exact boundary -> excluded)
        "boundary_eq": MemoryEntry(id="boundary_eq", embedding=[0.35 * 0.5 / 0.3, math.sqrt(1 - (0.35 * 0.5 / 0.3) ** 2)]),
        # cos=-0.80 -> clipped 0.0, bm25=1.0 -> relevance = (0.20*1.0)/0.50 = 0.40 > 0.35 (included)
        "neg_cos_lex": MemoryEntry(id="neg_cos_lex", embedding=[-0.8, 0.6]),
        # cos=0.0, bm25=0.5 -> relevance = 0.20 <= 0.35 (excluded)
        "low_both": MemoryEntry(id="low_both", embedding=[0.0, 1.0]),
    }
    bm25_scores = {"neg_cos_lex": 1.0, "low_both": 0.5}

    seeds = retriever._select_graph_seeds(candidates, [1.0, 0.0], bm25_scores)
    assert set(seeds.keys()) == {"neg_cos_lex", "pass_sem"}
    assert seeds["neg_cos_lex"] == pytest.approx(0.40, abs=1e-6)
    assert seeds["pass_sem"] == pytest.approx(0.36, abs=1e-6)


def test_select_graph_seeds_semantic_disabled_and_both_disabled() -> None:
    """When semantic is disabled, seeds rely solely on lexical scores without phantom similarity."""
    retriever = HybridRetriever()
    candidates = {
        "c1": MemoryEntry(id="c1", embedding=[1.0, 0.0]),
        "c2": MemoryEntry(id="c2", embedding=[1.0, 0.0]),
    }
    retriever.set_ablation(["semantic"])
    seeds = retriever._select_graph_seeds(candidates, [1.0, 0.0], {"c1": 0.5, "c2": 0.35})
    assert seeds == {"c1": pytest.approx(0.5)}

    retriever.set_ablation(["semantic", "bm25"])
    assert retriever._select_graph_seeds(candidates, [1.0, 0.0], {"c1": 1.0}) == {}


# =============================================================================
# 3. Relevance-Gated Priors Core Properties
# =============================================================================


def test_irrelevant_recent_high_importance_distractor_cannot_beat_old_relevant_target() -> None:
    """A fresh, importance=10 distractor with g=0 must lose to an old, low-importance relevant target."""
    now = datetime.now(timezone.utc)
    distractor = MemoryEntry(
        id="distractor",
        content="今天吃火锅真开心",
        embedding=[0.0, 1.0],  # orthogonal: cos=0 -> sim=0
        importance=10.0,
        last_recalled=now.isoformat(),
        stability=5.0,
    )
    neg_distractor = MemoryEntry(
        id="neg_distractor",
        content="昨天买了一件外套",
        embedding=[-0.6, 0.8],  # negative cosine -> sim=0
        importance=10.0,
        last_recalled=now.isoformat(),
        stability=5.0,
    )
    old_target = MemoryEntry(
        id="old_target",
        content="目标院校与复试准备计划",
        embedding=[0.45, math.sqrt(1.0 - 0.45**2)],  # moderate semantic match: cos=0.45
        importance=2.0,
        last_recalled=(now - timedelta(days=60)).isoformat(),
        stability=1.0,
    )

    store = _InMemoryCandidateStore([distractor, neg_distractor, old_target])
    retriever = HybridRetriever()
    retriever.bind_components(
        store=store,
        embedder=object(),
        graph=MemoryGraph(),
        forgetting=ForgettingMechanism(tau_days=14.0),
    )

    results = retriever.retrieve("完全无关键词重叠查询", query_embedding=[1.0, 0.0], top_k=10, final_k=5)
    assert results[0].memory_id == "old_target"
    by_id = {r.memory_id: r for r in results}
    assert by_id["distractor"].final_score == pytest.approx(0.0)
    assert by_id["neg_distractor"].final_score == pytest.approx(0.0)
    # Raw ungated prior components stay intact for explainability even when g=0.
    assert by_id["distractor"].score_recency > 0.99
    assert by_id["distractor"].score_importance == pytest.approx(1.0)
    assert by_id["old_target"].final_score > 0.14


def test_relevance_gate_monotonicity_for_recency_and_importance() -> None:
    """Under equal positive relevance g > 0, higher recency or higher importance strictly raises final_score."""
    now = datetime.now(timezone.utc)
    fm = ForgettingMechanism(tau_days=14.0)
    retriever = HybridRetriever()
    retriever.bind_components(store=_InMemoryCandidateStore([]), embedder=object(), forgetting=fm)

    vec = [0.6, 0.8]  # cos=0.6 -> g=0.6
    q_vec = [1.0, 0.0]

    old_low = MemoryEntry(
        id="old_low",
        embedding=vec,
        importance=3.0,
        last_recalled=(now - timedelta(days=30)).isoformat(),
        stability=1.0,
    )
    fresh_low = MemoryEntry(
        id="fresh_low",
        embedding=vec,
        importance=3.0,
        last_recalled=(now - timedelta(days=1)).isoformat(),
        stability=1.0,
    )
    old_high = MemoryEntry(
        id="old_high",
        embedding=vec,
        importance=9.0,
        last_recalled=(now - timedelta(days=30)).isoformat(),
        stability=1.0,
    )

    r_old_low = retriever._compute_scores(old_low, q_vec, now, 0.0, 0, 0.0)
    r_fresh_low = retriever._compute_scores(fresh_low, q_vec, now, 0.0, 0, 0.0)
    r_old_high = retriever._compute_scores(old_high, q_vec, now, 0.0, 0, 0.0)

    assert r_fresh_low.final_score > r_old_low.final_score
    assert r_old_high.final_score > r_old_low.final_score

    expected_rec_diff = 0.6 * retriever.beta * (r_fresh_low.score_recency - r_old_low.score_recency)
    expected_imp_diff = 0.6 * retriever.gamma * (r_old_high.score_importance - r_old_low.score_importance)
    assert (r_fresh_low.final_score - r_old_low.final_score) == pytest.approx(expected_rec_diff, abs=1e-6)
    assert (r_old_high.final_score - r_old_low.final_score) == pytest.approx(expected_imp_diff, abs=1e-6)


def test_graph_activated_node_receives_prior_gain_proportional_to_activation() -> None:
    """A graph-expanded node with sim=0 and bm25=0 uses g=act to scale its prior contribution."""
    now = datetime.now(timezone.utc)
    fm = ForgettingMechanism(tau_days=14.0)
    seed = MemoryEntry(
        id="seed",
        content="主线记忆",
        embedding=[1.0, 0.0],
        importance=5.0,
        last_recalled=now.isoformat(),
    )
    neighbor = MemoryEntry(
        id="neighbor",
        content="多跳关联记忆",
        embedding=[0.0, 1.0],  # sim=0
        importance=10.0,  # imp=1.0
        last_recalled=now.isoformat(),  # recency~1.0
    )
    graph = MemoryGraph()
    graph.add_link("seed", "neighbor", weight=1.0)

    store = _InMemoryCandidateStore([seed, neighbor], vector_ids=["seed"])
    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object(), graph=graph, forgetting=fm)

    results = retriever.retrieve("无词法重合查询", query_embedding=[1.0, 0.0], top_k=1, final_k=5)
    by_id = {r.memory_id: r for r in results}
    assert set(by_id.keys()) == {"seed", "neighbor"}

    nb = by_id["neighbor"]
    assert nb.score_sim == pytest.approx(0.0)
    assert nb.score_bm25 == pytest.approx(0.0)
    # Seed relevance = (0.30*1.0)/0.50 = 0.60; 1-hop activation = 0.60 * 0.6 = 0.36
    assert nb.score_graph_act == pytest.approx(0.36, abs=1e-6)
    expected_final = (
        retriever.delta * nb.score_graph_act
        + nb.score_graph_act * (retriever.beta * nb.score_recency + retriever.gamma * nb.score_importance)
    )
    assert nb.final_score == pytest.approx(expected_final, abs=1e-6)
    # Explainability: raw priors remain unscaled in [0, 1].
    assert nb.score_recency > 0.99
    assert nb.score_importance == pytest.approx(1.0)


def test_pure_prior_ablation_degenerates_gate_to_one() -> None:
    """When semantic, bm25, and graph_activation are all disabled, g degrades to 1.0."""
    now = datetime.now(timezone.utc)
    fm = ForgettingMechanism(tau_days=14.0)
    retriever = HybridRetriever()
    retriever.bind_components(store=_InMemoryCandidateStore([]), embedder=object(), forgetting=fm)
    retriever.set_ablation(["semantic", "bm25", "graph_activation"])

    entry = MemoryEntry(
        id="prior_only",
        embedding=[0.0, 1.0],
        importance=8.0,
        last_recalled=(now - timedelta(days=7)).isoformat(),
        stability=1.0,
    )
    res = retriever._compute_scores(entry, [1.0, 0.0], now, graph_activation=0.9, graph_hops=1, lexical_score=0.9)
    assert res.score_sim == 0.0
    assert res.score_bm25 == 0.0
    assert res.score_graph_act == 0.0
    expected_rec = fm.compute_retrievability(7.0, 1.0)
    expected_imp = (8.0 - 1.0) / 9.0
    assert res.score_recency == pytest.approx(expected_rec, abs=1e-4)
    assert res.score_importance == pytest.approx(expected_imp, abs=1e-6)
    # g = 1.0 -> full renormalized prior weights apply directly.
    expected_final = retriever.beta * res.score_recency + retriever.gamma * res.score_importance
    assert res.final_score == pytest.approx(expected_final, abs=1e-6)
    assert res.final_score > 0.5


def test_explainability_and_exact_gated_formula_with_mixed_signals() -> None:
    """score_recency/score_importance stay raw while final_score matches the exact max-gated formula."""
    now = datetime.now(timezone.utc)
    fm = ForgettingMechanism(tau_days=14.0)
    retriever = HybridRetriever()
    retriever.bind_components(store=_InMemoryCandidateStore([]), embedder=object(), forgetting=fm)

    entry = MemoryEntry(
        id="mixed",
        embedding=[0.3, math.sqrt(1.0 - 0.09)],  # sim = 0.30
        importance=7.0,  # imp = 6/9
        last_recalled=(now - timedelta(days=14)).isoformat(),  # recency = exp(-1)
        stability=1.0,
    )
    res = retriever._compute_scores(entry, [1.0, 0.0], now, graph_activation=0.25, graph_hops=2, lexical_score=0.72)

    assert res.score_sim == pytest.approx(0.30, abs=1e-6)
    assert res.score_bm25 == pytest.approx(0.72, abs=1e-6)
    assert res.score_graph_act == pytest.approx(0.25, abs=1e-6)
    assert res.score_recency == pytest.approx(math.exp(-1.0), abs=1e-4)
    assert res.score_importance == pytest.approx(6.0 / 9.0, abs=1e-6)

    gate = max(res.score_sim, res.score_bm25, res.score_graph_act)
    assert gate == pytest.approx(0.72, abs=1e-6)
    expected_final = (
        retriever.alpha * res.score_sim
        + retriever.epsilon * res.score_bm25
        + retriever.delta * res.score_graph_act
        + gate * (retriever.beta * res.score_recency + retriever.gamma * res.score_importance)
    )
    assert res.final_score == pytest.approx(expected_final, abs=1e-6)


def test_compute_scores_robustness_on_non_finite_and_all_disabled() -> None:
    """Non-finite inputs clamp safely to 0.0 and disabling all 5 signals yields 0.0."""
    now = datetime.now(timezone.utc)
    retriever = HybridRetriever()
    entry = MemoryEntry(id="edge", embedding=[float("nan"), 0.0], importance=10.0)

    res = retriever._compute_scores(
        entry,
        [1.0, 0.0],
        now,
        graph_activation=float("nan"),
        graph_hops=1,
        lexical_score=float("inf"),
    )
    assert res.score_sim == 0.0
    assert res.score_graph_act == 0.0
    assert res.score_bm25 == 0.0
    assert res.final_score == 0.0

    retriever.set_ablation(["semantic", "recency", "importance", "graph_activation", "bm25"])
    all_off = retriever._compute_scores(
        MemoryEntry(id="off", embedding=[1.0, 0.0], importance=10.0),
        [1.0, 0.0],
        now,
        graph_activation=1.0,
        graph_hops=1,
        lexical_score=1.0,
    )
    assert all_off.final_score == 0.0


def test_recall_age_remains_visible_when_recency_is_disabled() -> None:
    """Recency ablation keeps recall age and the stored retrievability for display."""
    now = datetime.now(timezone.utc)
    entry = MemoryEntry(
        id="historical",
        content="历史记忆",
        embedding=[1.0, 0.0],
        last_recalled=(now - timedelta(days=14)).isoformat(),
        retrievability=0.32,
    )
    retriever = HybridRetriever()
    retriever.bind_components(
        store=_InMemoryCandidateStore([entry]),
        embedder=object(),
        graph=MemoryGraph(),
        forgetting=ForgettingMechanism(tau_days=14.0),
    )
    retriever.set_ablation(["recency"])

    (result,) = retriever.retrieve("历史记忆", query_embedding=[1.0, 0.0])
    assert result.days_since_recall > 0.0
    assert result.score_recency == 0.0
    assert result.retrievability == entry.retrievability
