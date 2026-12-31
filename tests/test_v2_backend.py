"""Verify Step 7a API contracts against isolated stores and deterministic models."""

from __future__ import annotations

import asyncio
import json
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.agent.conversation import ConversationAgent, MemoryWrite
from src.agent.session_store import SessionStore
from src.api.app import create_app
from src.api.services import Services, evaluation_directory
from src.evaluation.benchmark import _close_store_safely
from src.llm.client import ChatResponse
from src.memory.storage import MemoryEntry, MemoryStore
from src.retrieval.bm25 import BM25Scorer


class FakeEmbedder:
    """Record encodings and produce stable two-dimensional vectors."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.single: list[str] = []
        self.fail_batch = False

    def encode(self, text: str | list[str]) -> np.ndarray:
        """Encode one retrieval query, with the built-in list API as a fallback."""
        if isinstance(text, list):
            return self.encode_batch(text)
        self.single.append(text)
        return np.array([1.0, 0.0])

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Return one vector per input, or an invalid batch when requested."""
        self.batches.append(texts)
        return np.full((len(texts), 2), np.nan) if self.fail_batch else np.tile([1.0, 0.0], (len(texts), 1))


class FakeLLM:
    """Capture calls and require both comparison requests to be in flight together."""

    active_provider = "test"
    providers = {"test": {"model": "fixture-model"}}

    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, str]], str]] = []
        self.compare_ready = asyncio.Event()
        self.fail_baseline = False

    async def chat(self, messages: list[dict[str, str]], *, session_id: str) -> ChatResponse:
        """Return distinct baseline and enhanced responses with controlled metadata."""
        self.calls.append((messages, session_id))
        if session_id.startswith("compare_"):
            if len(self.calls) % 2 == 0:
                self.compare_ready.set()
            await asyncio.wait_for(self.compare_ready.wait(), timeout=5)
        if self.fail_baseline and session_id.startswith("compare_base_"):
            raise RuntimeError("sensitive upstream error")
        reply = session_id.split("_")[1] if session_id.startswith("compare_") else "ok"
        return ChatResponse(text=reply, total_tokens=13, latency_ms=4.0, model="fixture-model")


@dataclass
class System:
    client: TestClient
    ctx: Services
    store: MemoryStore
    embedder: FakeEmbedder
    llm: FakeLLM
    root: Path


@contextmanager
def isolated_system() -> Iterator[System]:
    """Inject all persistence paths and both model dependencies."""
    with evaluation_directory() as root:
        store = MemoryStore(str(root / "chroma"))
        sessions = SessionStore(root / "conversations.json")
        embedder, llm = FakeEmbedder(), FakeLLM()
        agent = ConversationAgent(data_dir=root, store=store, embedder=embedder, llm_client=llm)
        app = create_app(agent, sessions, root / "reports")
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                ctx = app.state.services
                ctx.presets_dir = root / "presets"
                yield System(client, ctx, store, embedder, llm, root)
        finally:
            _close_store_safely(store)


@pytest.fixture
def system() -> Iterator[System]:
    """Supply an independent API instance with no production dependencies."""
    with isolated_system() as active:
        yield active


def save_memory(system: System, memory_id: str, content: str, age: int, **overrides: object) -> None:
    """Insert a known raw record directly into the isolated test store."""
    entry = MemoryEntry(**{
        "id": memory_id, "content": content, "embedding": [1.0, 0.0],
        "timestamp": f"2026-01-{29 - age:02d}T12:00:00+00:00", **overrides,
    })
    system.store.add(entry)


def preset_document() -> dict:
    """Build a valid mixed-layer preset with an archive and two types of edge."""
    def memory(memory_id: str, content: str, layer: str, status: str) -> dict:
        """Build a memory with explicit age and recall data."""
        return {
            "id": memory_id, "content": content, "layer": layer, "status": status, "importance": 7,
            "days_ago": 10, "last_recalled_days_ago": 3, "recall_count": 2, "tags": ["demo"], "keywords": ["原文"],
        }
    return {
        "id": "daily_demo_preset", "name": "日常演示", "description": "隔离测试用例",
        "recommended_queries": ["你好？"],
        "memories": [
            memory("hello", "  你好  ", "episodic", "active"),
            memory("fact", "用户事实", "semantic", "active"),
            memory("old", "旧记录", "semantic", "archived"),
        ],
        "edges": [
            {"source": "hello", "target": "fact", "relation": "elaborates", "weight": 0.8},
            {"source": "old", "target": "fact", "relation": "contradicts", "weight": 0.9},
        ],
    }


def write_preset(system: System, data: dict, filename: str = "daily_demo_preset.json") -> None:
    """Write a test fixture to the injected preset directory."""
    system.ctx.presets_dir.mkdir(exist_ok=True)
    (system.ctx.presets_dir / filename).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("size", [2, 10, 100, 10_000])
def test_bm25_query_reference_for_full_and_partial_matches(size: int) -> None:
    """Scores use the full query reference, including repeated and unknown terms."""
    scorer = BM25Scorer()
    scorer.add_document("exact", "bgespecial")
    for n in range(size - 1):
        scorer.add_document(f"other_{n}", "unrelated")
    assert scorer.score("bgespecial")["exact"] == pytest.approx(2 / 3)
    assert scorer.score("bgespecial bgespecial")["exact"] == pytest.approx(2 / 3)
    assert 0 < scorer.score("bgespecial " + "absent " * 9)["exact"] < 0.3
    idf = math.log1p((size - 0.5) / 1.5)
    unknown_idf = math.log1p((size + 0.5) / 0.5)
    assert scorer.score("bgespecial absent absent")["exact"] == pytest.approx(
        idf / (idf + 0.5 * (idf + 2 * unknown_idf)),
    )
    assert scorer.score("absent") == scorer.score(" ") == {}


def test_bm25_saturation_preserves_rank_and_top_k() -> None:
    """Compare the exact formula, tie order and score stability after truncation."""
    scorer = BM25Scorer(saturation_ratio=0.25)
    for memory_id, text in [("b", "term other other"), ("a", "term other other"), ("c", "term term term")]:
        scorer.add_document(memory_id, text)
    scores = scorer.score("term", top_k=None)
    assert list(scores) == ["c", "a", "b"]
    assert scores == pytest.approx({"c": (5 / 3) / (5 / 3 + 0.25), "a": 0.8, "b": 0.8})
    assert scorer.score("term", top_k=2) == {key: scores[key] for key in ("c", "a")}
    assert scorer.score("term", top_k=0) == {}


def test_bm25_keeps_raw_rank_at_floating_point_saturation() -> None:
    """Keep a strict open interval and the raw order even at the smallest positive ratio."""
    scorer = BM25Scorer(saturation_ratio=math.nextafter(0.0, 1.0))
    scorer.add_document("a", "term other")
    scorer.add_document("z", "term term")
    scores = scorer.score("term")
    assert list(scores) == ["z", "a"] and all(0 < score < 1 for score in scores.values())


def test_graph_seed_calibration_propagates_full_lexical_match_only(system: System) -> None:
    """A full lexical match can expand the graph while a one-in-ten match cannot."""
    save_memory(system, "match", "exclusive", 0, embedding=[0.0, 1.0])
    save_memory(system, "neighbor", "connected", 1, embedding=[0.0, 1.0])
    save_memory(system, "decoy", "background", 2, embedding=[0.1, math.sqrt(0.99)])
    agent = system.ctx.agent
    agent._get_graph().add_link("match", "neighbor")
    retriever = agent._get_retriever()

    strong = {hit.memory_id: hit for hit in retriever.retrieve("exclusive", top_k=1)}
    assert strong["match"].score_sim == 0.0
    assert strong["match"].score_bm25 == pytest.approx(2 / 3)
    assert strong["neighbor"].graph_hops == 1
    assert strong["neighbor"].score_graph_act == pytest.approx(0.24)

    query = "exclusive amber brass cedar denim elm flax granite hazel ink"
    weak = {hit.memory_id: hit for hit in retriever.retrieve(query, top_k=1)}
    assert 0 < weak["match"].score_bm25 < 0.3
    assert "neighbor" not in weak


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf"), -float("inf")])
def test_bm25_invalid_saturation(value: float) -> None:
    """Reject ratios that do not define a finite positive calibration scale."""
    with pytest.raises(ValueError, match="finite and positive"):
        BM25Scorer(saturation_ratio=value)


def test_groups_preserve_text_order_and_exact_priority_before_paging(system: System) -> None:
    """Keep every original record, including greetings and matches on later pages."""
    save_memory(system, "first", "Alpha", 0)
    save_memory(system, "second", "Beta   Tool", 1, embedding=[0.0, 1.0], tags=["demo"])
    save_memory(system, "similar", "Alfa", 2, embedding=[0.9, math.sqrt(0.19)])
    save_memory(system, "not_transitive", "Distinct", 3, embedding=[0.65, math.sqrt(1 - 0.65 ** 2)])
    save_memory(system, "exact_beta", "  beta\nTOOL  ", 4, tags=["demo"], importance=7)
    save_memory(system, "greet1", "你好", 5, status="archived", layer="semantic", embedding=[])
    save_memory(system, "greet2", "  你好  ", 6, status="archived", layer="semantic", embedding=[])
    save_memory(system, "no_vector", "不同原文", 7, status="archived", layer="semantic", embedding=[])
    client = system.client
    result = client.get("/api/memories/groups", params={"limit": 2}).json()
    assert (result["total_groups"], result["total_memories"], result["limit"], result["offset"], result["threshold"]) == (5, 8, 2, 0, 0.85)
    first, second = result["groups"]
    assert (first["group_id"], first["match_type"], first["count"]) == ("grp_first", "similar", 2)
    assert first["max_similarity"] == pytest.approx(0.9)
    assert first["representative"] == first["members"][0]
    assert [member["id"] for member in first["members"]] == ["first", "similar"]
    assert (second["match_type"], second["count"], second["max_similarity"]) == ("exact", 2, 1.0)
    assert [member["content"] for member in second["members"]] == ["Beta   Tool", "  beta\nTOOL  "]
    archived = client.get("/api/memories/groups", params={"layer": "archived", "q": "你好"}).json()
    assert (archived["total_groups"], archived["total_memories"]) == (1, 2)
    assert [member["content"] for member in archived["groups"][0]["members"]] == ["你好", "  你好  "]
    assert archived["groups"][0]["members"][0]["layer"] == "semantic"
    later = client.get("/api/memories/groups", params={"offset": 2}).json()
    assert [(group["group_id"], group["match_type"]) for group in later["groups"]] == [
        ("grp_not_transitive", "single"), ("grp_greet1", "exact"), ("grp_no_vector", "single"),
    ]
    filtered = client.get("/api/memories/groups", params={
        "layer": "episodic", "q": "BETA", "tag": "demo", "min_importance": 5, "sort": "importance",
    }).json()
    assert filtered["groups"][0]["group_id"] == "grp_exact_beta"
    raw = client.get("/api/memories", params={
        "layer": "episodic", "search": "BETA", "tag": "demo", "min_importance": 5, "sort_by": "importance",
    }).json()
    assert [item["id"] for item in filtered["groups"][0]["members"]] == [item["id"] for item in raw["items"]]
    assert client.get("/api/memories/groups?offset=500&threshold=1").json()["groups"] == []
    strict = client.get("/api/memories/groups?threshold=1").json()
    assert strict["groups"][0]["match_type"] == "single"
    assert not system.embedder.single and not system.embedder.batches


@pytest.mark.parametrize("params", [
    {"offset": -1}, {"limit": 0}, {"limit": 201}, {"threshold": 0.49}, {"threshold": 1.01},
    {"threshold": "nan"}, {"min_importance": 11}, {"layer": "working"}, {"sort": "title"},
])
def test_groups_validate_query_parameters(system: System, params: dict) -> None:
    """Invalid filters fail as standard public validation errors."""
    result = system.client.get("/api/memories/groups", params=params)
    assert result.status_code == 422
    assert result.json()["error"]["code"] == "validation_error"


def test_compare_calls_both_prompts_without_writing(system: System) -> None:
    """No session data, memory metadata, history or graph is changed by a comparison."""
    owner = system.ctx.sessions.create("current")
    elsewhere = system.ctx.sessions.create("different")
    system.ctx.sessions.append_turn(owner.id, "history sentinel", "previous response")
    save_memory(system, "own", "用户偏好 你好", 0, tags=[f"conv:{owner.id}"])
    save_memory(system, "other", "private sentinel", 1, tags=[f"conv:{elsewhere.id}"])
    save_memory(system, "shared", "另一个共同主题", 2)
    before = system.store.get("own").to_dict()
    original_sessions = system.ctx.sessions.path.read_bytes()
    response = system.client.post("/api/chat/compare", json={"message": "你好", "conversation_id": owner.id, "top_k": 1})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["message"] == "你好"
    assert result["baseline"] == {"reply": "base", "tokens_used": 13, "latency_ms": 4.0, "model": "fixture-model"}
    enhanced = result["memory_enhanced"]
    assert enhanced["reply"] == "mem"
    assert [hit["id"] for hit in enhanced["retrieved_memories"]] == ["own"]
    base, memory = sorted(system.llm.calls, key=lambda call: call[1])
    assert base[1].startswith("compare_base_") and memory[1].startswith("compare_mem_")
    assert base[0] == [memory[0][0], {"role": "user", "content": "你好"}]
    assert memory[0][-1] == base[0][-1]
    assert "【用户的长期记忆】" in memory[0][1]["content"]
    assert "用户偏好 你好" in memory[0][1]["content"]
    assert "history sentinel" not in str(system.llm.calls) and "private sentinel" not in str(system.llm.calls)
    assert system.ctx.sessions.path.read_bytes() == original_sessions
    assert system.store.get("own").to_dict() == before
    assert system.ctx.agent._session_history == system.ctx.agent._pending_tasks == {}
    assert not (system.root / "memory_graph.json").exists()


def test_compare_validation_absent_session_and_sanitized_provider_failure(system: System) -> None:
    """Validate bounds and keep provider exceptions out of the API envelope."""
    client = system.client
    for content in ({"message": " "}, {"message": "hello", "top_k": 0}, {"message": "hello", "top_k": 21}):
        assert client.post("/api/chat/compare", json=content).status_code == 422
    missing = client.post("/api/chat/compare", json={"message": "hello", "conversation_id": "missing"})
    assert missing.status_code == 404
    assert not system.llm.calls
    system.llm.fail_baseline = True
    failure = client.post("/api/chat/compare", json={"message": "hello"})
    assert failure.status_code == 502 and failure.json()["error"]["code"] == "chat_failed"
    assert "sensitive upstream error" not in failure.text and len(system.llm.calls) == 2
    assert not system.ctx.sessions.path.exists()


def test_compare_empty_store_keeps_the_same_prompt_for_both_arms(system: System) -> None:
    """An empty store still returns both model results and does not create a session."""
    response = system.client.post("/api/chat/compare", json={"message": "你好"})
    assert response.status_code == 200
    assert response.json()["memory_enhanced"]["retrieved_memories"] == []
    assert system.llm.calls[0][0] == system.llm.calls[1][0]
    assert not system.ctx.sessions.path.exists()


def test_presets_replace_append_and_reset_preserve_layers_and_graph(system: System) -> None:
    """Batch load a preset, remap all collision edges, then clear complete persisted state."""
    assert system.client.get("/api/demo/presets").json() == {"presets": []}
    data = preset_document()
    write_preset(system, data)
    summary = system.client.get("/api/demo/presets").json()["presets"]
    assert summary == [{
        "id": "daily_demo_preset", "name": "日常演示", "description": "隔离测试用例",
        "memory_count": 3, "edge_count": 2, "recommended_queries": ["你好？"],
    }]
    save_memory(system, "previous", "old state", 0, status="archived")
    agent = system.ctx.agent
    # Bind the index before loading so the test observes explicit synchronization.
    scorer = agent._get_retriever()._bm25
    agent._working_memory = [{"role": "user", "content": "legacy memory"}]
    agent._session_history = {"legacy": [{"role": "user", "content": "legacy history"}]}
    system.ctx.sessions.create("discard on replacement")
    response = system.client.post("/api/demo/load-preset", json={})
    assert response.status_code == 200, response.text
    assert response.json() == {
        "preset_id": "daily_demo_preset", "mode": "replace", "loaded_memories": 3,
        "loaded_edges": 2, "recommended_queries": ["你好？"],
    }
    assert system.embedder.batches == [["  你好  ", "用户事实", "旧记录"]]
    assert agent._working_memory == [] and agent._session_history == {}
    assert system.ctx.sessions.list() == []
    assert system.store.count_by_layer() == {"episodic": 1, "semantic": 1, "archived": 1}
    assert system.store.get("previous") is None
    archive = system.store.get("old")
    assert archive.layer == "semantic" and archive.status == "archived"
    assert archive.keywords == ["原文"] and archive.tags == ["demo"] and archive.recall_count == 2
    forgetter = agent._get_forgetter()
    assert archive.stability == pytest.approx(1 + 2 * forgetter.recall_boost_factor)
    assert archive.retrievability == pytest.approx(forgetter.compute_retrievability(3, archive.stability))
    now = datetime.now(timezone.utc)
    assert (now - datetime.fromisoformat(archive.timestamp)).total_seconds() / 86400 == pytest.approx(10, abs=0.01)
    assert (now - datetime.fromisoformat(archive.last_recalled)).total_seconds() / 86400 == pytest.approx(3, abs=0.01)
    assert set(scorer.docs) == {"hello", "fact"}
    assert system.store.get("hello").content == "  你好  "
    kept = system.ctx.sessions.create("keep on append")
    appended = system.client.post("/api/demo/load-preset", json={"mode": "append"})
    assert appended.status_code == 200 and appended.json()["loaded_memories"] == 3
    assert system.ctx.sessions.get(kept.id) is not None
    assert system.store.count_by_layer() == {"episodic": 2, "semantic": 2, "archived": 2}
    graph = agent._get_graph().G
    assert graph["hello"]["fact"] == {"relation": "elaborates", "weight": 0.8}
    assert graph["old"]["fact"] == {"relation": "contradicts", "weight": 0.9}
    new_nodes = {node for node in graph if node.startswith("demo_")}
    assert len(new_nodes) == 3 and graph.subgraph(new_nodes).number_of_edges() == 2
    assert sorted(edge["weight"] for _, _, edge in graph.subgraph(new_nodes).edges(data=True)) == [0.8, 0.9]
    assert set(scorer.docs) == {entry.id for entry in system.store.get_all_active()}
    persisted = json.loads((system.root / "memory_graph.json").read_text(encoding="utf-8"))
    assert len(persisted["nodes"]) == 6 and len(persisted["edges"]) == 4
    reset = system.client.post("/api/demo/reset")
    assert reset.json() == {"cleared_memories": 6, "cleared_conversations": 1}
    assert not any(system.store.count_by_layer().values()) and not graph and not scorer.docs
    assert system.ctx.sessions.list() == []
    assert json.loads((system.root / "working_memory.json").read_text(encoding="utf-8")) == []
    assert json.loads((system.root / "memory_graph.json").read_text(encoding="utf-8"))["nodes"] == []
    assert system.client.post("/api/demo/reset").json() == {"cleared_memories": 0, "cleared_conversations": 0}


def test_preset_rejects_invalid_files_requests_and_bad_embeddings_before_clear(system: System) -> None:
    """Protect existing data when validation, traversal checks or encoding fails."""
    current = system.ctx.sessions.create("existing")
    save_memory(system, "safe", "keep me", 0)
    data = preset_document()
    duplicate = preset_document()
    duplicate["memories"].append(duplicate["memories"][0])
    write_preset(system, duplicate)
    invalid_edge = preset_document()
    invalid_edge["id"] = "invalid_edge"
    invalid_edge["edges"][0]["target"] = "missing"
    write_preset(system, invalid_edge, "invalid_edge.json")
    write_preset(system, data, "wrong_filename.json")
    (system.ctx.presets_dir / "malformed.json").write_text("{", encoding="utf-8")
    client = system.client
    assert client.get("/api/demo/presets").json() == {"presets": []}
    missing = client.post("/api/demo/load-preset")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    for options in ({"preset_id": "../secret"}, {"preset_id": "test/other"}, {"mode": "merge"}):
        assert client.post("/api/demo/load-preset", json=options).status_code == 422
    assert system.embedder.batches == []
    write_preset(system, data)
    system.embedder.fail_batch = True
    assert client.post("/api/demo/load-preset").status_code == 500
    assert system.store.get("safe").content == "keep me"
    assert system.ctx.sessions.get(current.id) is not None


def test_preset_rolls_back_a_failed_store_insert(system: System, monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore prior collections and conversation data after a partial replace fails."""
    current = system.ctx.sessions.create("existing")
    original = system.ctx.agent.create_memory("prior record")
    write_preset(system, preset_document())
    add = system.store.add

    def fail_second(entry: MemoryEntry) -> str:
        """Simulate a failure after the first preset write."""
        if entry.id == "fact":
            raise RuntimeError("storage failure")
        return add(entry)

    monkeypatch.setattr(system.store, "add", fail_second)
    assert system.client.post("/api/demo/load-preset").status_code == 500
    assert system.store.get(original.id).content == "prior record"
    assert system.store.get("hello") is None
    assert set(system.ctx.agent._get_graph().G) == {original.id}
    assert system.ctx.sessions.get(current.id) is not None


def test_reset_waits_for_pending_turn_write(system: System, monkeypatch: pytest.MonkeyPatch) -> None:
    """A queued memory write completes before reset and cannot reappear afterwards."""
    started, release, flushing = Event(), Event(), Event()
    agent = system.ctx.agent
    persist, flush = agent._persist_turn, agent.flush_pending_writes

    def delayed_write(message: str, answer: str, owner: str, recalled: set[str]) -> MemoryWrite:
        """Expose a deterministic point at which a turn is pending."""
        started.set()
        if not release.wait(timeout=8):
            raise TimeoutError("fixture write release timed out")
        return persist(message, answer, owner, recalled)

    async def observe_flush(conversation_id: str | None = None) -> dict[str, int]:
        """Signal when reset begins draining pending writes."""
        flushing.set()
        return await flush(conversation_id)

    monkeypatch.setattr(agent, "_persist_turn", delayed_write)
    monkeypatch.setattr(agent, "flush_pending_writes", observe_flush)
    chat = system.client.post("/api/chat", json={"message": "你好", "async_write": True, "use_react": False})
    assert chat.status_code == 200 and chat.json()["write_pending"] and started.wait(timeout=5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reset = pool.submit(system.client.post, "/api/demo/reset")
        try:
            assert flushing.wait(timeout=5) and not reset.done()
        finally:
            release.set()
        assert reset.result(timeout=10).json() == {"cleared_memories": 1, "cleared_conversations": 1}
    assert system.store.get_all_active() == [] and not agent._pending_tasks
