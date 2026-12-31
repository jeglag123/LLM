"""Lifecycle and API regressions using only injected storage and providers."""

from __future__ import annotations

import asyncio
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np

from src.agent.tools import ReminderTool
from src.memory.forgetting import ForgettingMechanism
from src.memory.storage import MemoryEntry, MemoryStore


@pytest.fixture
def store(tmp_path: Path):
    """Open real Chroma collections in a per-test directory."""
    instance = MemoryStore(str(tmp_path / "chroma"))
    try:
        yield instance
    finally:
        instance.client.close()


def test_archive_restore_and_update_preserve_identity_and_layer(store: MemoryStore) -> None:
    original = MemoryEntry(content="old", layer="semantic", tags=["keep"], embedding=[1.0, 0.0])
    store.add(original)
    store.archive(original.id)
    [archived] = store.get_archived()
    assert archived.id == original.id and archived.layer == "semantic"
    assert archived.last_recalled == original.last_recalled
    assert archived.embedding == original.embedding and archived.tags == ["keep"]
    store.update_metadata(original.id, content="edited", tags=[])
    assert store.count_by_layer() == {"episodic": 0, "semantic": 0, "archived": 1}
    assert store.restore_from_archive(original.id).status == "active"
    updated = store.update_metadata(original.id, layer="episodic", embedding=[0.0, 1.0])
    assert (updated.content, updated.layer, updated.tags, updated.embedding) == ("edited", "episodic", [], [0, 1])
    assert store.count_by_layer() == {"episodic": 1, "semantic": 0, "archived": 0}


def test_failed_collection_move_retains_original(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = MemoryEntry(content="keep", embedding=[1.0, 0.0])
    store.add(entry)
    def reject(**kwargs: object) -> None:
        raise OSError("temporary destination failure")
    monkeypatch.setattr(store.collections["archived"], "upsert", reject)
    with pytest.raises(OSError):
        store.archive(entry.id)
    assert store.get(entry.id).status == "active"
    assert store.count_by_layer()["archived"] == 0


def test_archives_preserve_vectors_of_different_dimensions(store: MemoryStore) -> None:
    first = MemoryEntry(content="two dimensions", embedding=[1, 0])
    second = MemoryEntry(content="three dimensions", layer="semantic", embedding=[0, 0, 1])
    for entry in (first, second):
        store.add(entry)
        store.archive(entry.id)
    assert {entry.id: entry.embedding for entry in store.get_archived()} == {
        first.id: first.embedding, second.id: second.embedding,
    }
    assert store.restore_from_archive(second.id).embedding == second.embedding
    assert store.count_by_layer() == {"episodic": 0, "semantic": 1, "archived": 1}


@pytest.mark.parametrize("reply", [
    '[{"content":"summary","tags":["python"]}]',
    '```json\n{"content":"summary","tags":["python"]}\n```',
])
def test_distillation_decodes_structured_active_memories(reply: str) -> None:
    calls = []
    class Provider:
        async def chat(self, messages: list[dict], **kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(text=reply)
    seeds = [MemoryEntry(content="python", timestamp="2000-01-01T00:00:00+00:00")]
    [entry] = asyncio.run(ForgettingMechanism().distill_memories(
        seeds, Provider(), min_cluster_size=1, session_id="conv-1",
    ))
    assert (entry.layer, entry.status, entry.content) == ("semantic", "active", "summary")
    assert entry.tags == ["python", "distilled"] and calls[0]["session_id"] == "conv-1"


def test_reminders_reload_delete_and_preserve_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "reminders.json"
    one = ReminderTool(path)
    result = one.execute("local reminder")
    two = ReminderTool(path)
    assert two.list_reminders().data["reminders"][0]["text"] == "local reminder"
    assert two.delete_reminder(result.data["id"]).success
    assert ReminderTool(path).list_reminders().data["reminders"] == []
    path.write_text("{invalid", encoding="utf-8")
    assert not ReminderTool(path).execute("do not overwrite").success
    assert path.read_text(encoding="utf-8") == "{invalid"


def test_session_store_concurrent_restart_and_delete(tmp_path: Path) -> None:
    from src.agent.session_store import SessionStore
    path = tmp_path / "sessions.json"
    first, second = SessionStore(path), SessionStore(path)
    a = first.create("first")
    b = second.create("second")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: (first if i % 2 else second).append_turn(a.id, f"question {i}", "answer"), range(12)))
    restarted = SessionStore(path)
    assert restarted.get(a.id).message_count == 24
    assert restarted.get(b.id).messages == []
    assert restarted.get(a.id).updated_at >= a.created_at
    assert restarted.update(a.id, title="renamed").message_count == 24
    assert first.get(a.id).title == "renamed"
    assert restarted.delete(a.id)
    assert SessionStore(path).get(a.id) is None and SessionStore(path).get(b.id) is not None

class FakeEmbedder:
    """Give related and unrelated fixture phrases different directions."""

    def encode(self, text: str) -> np.ndarray:
        if "unrelated" in text:
            return np.array([0.0, 0.0, 1.0])
        if "不喜欢" in text:
            return np.array([0.8, 0.6, 0.0])
        return np.array([1.0, 0.0, 0.0])


class FakeProvider:
    """Return deterministic test responses while capturing provider sessions."""

    active_provider = "mock"
    providers = {"mock": {"model": "fixture"}}

    def __init__(self) -> None:
        self.calls = []
        self.reply = "ok"

    async def chat(self, messages: list[dict], **kwargs: object) -> SimpleNamespace:
        self.calls.append((messages, kwargs))
        return SimpleNamespace(text=self.reply, total_tokens=8)

    async def chat_stream(self, messages: list[dict], **kwargs: object):
        self.calls.append((messages, kwargs))
        yield {"type": "reasoning", "content": "thinking"}
        yield {"type": "token", "content": "ok"}
        yield {"type": "done", "text": "ok", "usage": {"total_tokens": 8}, "latency_ms": 1}


@pytest.fixture
def agent(tmp_path: Path, store: MemoryStore):
    """Bind a temporary store, graph and deterministic provider/embeddings."""
    from src.agent.conversation import ConversationAgent
    return ConversationAgent(data_dir=tmp_path, store=store, embedder=FakeEmbedder(), llm_client=FakeProvider())


@pytest.mark.asyncio
async def test_agent_turn_persists_unique_reinforcement_and_keeps_sessions_apart(agent, store, monkeypatch):
    first = MemoryEntry(content="shared", embedding=[1.0, 0.0, 0.0])
    store.add(first)
    store.add(MemoryEntry(content="other private", embedding=[1.0, 0.0, 0.0], tags=["conv:other"]))
    retriever = agent._get_retriever()
    retrieve = retriever.retrieve
    def repeated(*args, **kwargs):
        hits = retrieve(*args, **kwargs)
        return hits + hits
    monkeypatch.setattr(retriever, "retrieve", repeated)
    result = await agent.turn("first private message", conversation_id="first", use_react=False)
    assert not result.error
    entry = store.get(first.id)
    assert entry.recall_count == 1 and entry.stability == pytest.approx(1.3)
    assert entry.retrievability == 1 and entry.last_recalled != first.last_recalled
    assert {row["content"] for row in result.retrieved_memories} == {"shared"}
    assert {"bm25", "graph_hops", "days_since_recall", "retrievability", "layer"} <= result.retrieved_memories[0].keys()
    again = await agent.turn("unrelated question", conversation_id="other", use_react=False)
    assert not again.error
    messages, options = agent._get_llm().calls[-1]
    assert options["session_id"] == "other"
    assert all("first private message" not in m["content"] for m in messages)
    assert store.get(first.id).recall_count == 2


@pytest.mark.asyncio
async def test_agent_background_write_and_stream_order(agent, monkeypatch):
    from threading import Event
    started, finish = Event(), Event()
    original = agent._persist_turn
    def slow(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(agent, "_persist_turn", slow)
    result = await asyncio.wait_for(agent.turn("a long plain message with words and no tool intent", async_write=True), 2)
    assert result.write_pending and not result.written_memory_ids
    assert await asyncio.to_thread(started.wait, 2)
    assert agent._pending_tasks
    finish.set()
    assert (await agent.flush_pending_writes())["failures"] == 0
    stream = [event async for event in agent.turn_stream("stream search", conversation_id="stream", use_react=False, async_write=True)]
    assert [event["type"] for event in stream] == ["retrieval", "reasoning", "token", "memory_written", "done"]
    assert stream[3]["written_ids"] and stream[-1]["tokens_used"] == 8
    assert agent._get_llm().calls[-1][1]["session_id"] == "stream"


@pytest.mark.asyncio
async def test_agent_deduplicates_and_links_similar_contradictions(agent, store):
    related = MemoryEntry(content="喜欢 Python", embedding=[1.0, 0.0, 0.0])
    unrelated = MemoryEntry(content="喜欢 unrelated", embedding=[0.0, 0.0, 1.0])
    for entry in (related, unrelated):
        store.add(entry)
    result = await agent.turn("不喜欢 Python", use_react=False)
    assert not result.error and result.contradictions == [related.id]
    new_id = result.written_memory_ids[0]
    assert agent._get_graph().G[new_id][related.id]["relation"] == "contradicts"
    repeat = await agent.turn("不喜欢 Python", use_react=False)
    assert repeat.deduplicated and repeat.written_memory_ids == [new_id]
    assert store.count_by_layer()["episodic"] == 3
    assert store.get(new_id).recall_count == 1


@pytest.mark.asyncio
async def test_agent_distillation_and_archive_live_store(agent, store):
    for i in range(2):
        store.add(MemoryEntry(content=f"python fact {i}", embedding=[1, 0, 0],
                              timestamp="2000-01-01T00:00:00+00:00"))
    agent._get_llm().reply = '```json\n[{"content":"summary","tags":["python"]}]\n```'
    stats = await agent.run_distillation(min_age_days=0, min_cluster_size=2)
    [item] = stats["memories"]
    semantic_id = item["id"]
    assert store.get(semantic_id).status == "active" and "distilled" in item["tags"]
    assert len(list(agent._get_graph().G.out_edges(semantic_id))) == 2
    assert semantic_id in agent._get_retriever()._bm25.score("summary")
    archived = agent.run_archive_scan(0.95)
    assert archived["archived"] == 2
    assert store.get(semantic_id).status == "active"
    assert store.count_by_layer() == {"episodic": 0, "semantic": 1, "archived": 2}


@pytest.mark.asyncio
async def test_react_passes_session_through_all_steps(tmp_path: Path):
    from src.agent.react import ReActEngine
    from src.agent.tools import create_default_registry
    provider = FakeProvider()
    replies = iter(["Action: calculator\nAction Input: 2+3", "Final Answer: 5"])
    async def chat(messages, **kwargs):
        provider.calls.append(kwargs)
        return SimpleNamespace(text=next(replies), total_tokens=3)
    provider.chat = chat
    engine = ReActEngine(provider, create_default_registry(reminder_path=tmp_path / "reminders.json"))
    result = await engine.run("2+3", session_id="react-conv")
    assert result.final_answer == "5"
    assert [call["session_id"] for call in provider.calls] == ["react-conv", "react-conv"]

@pytest.fixture
def api_client(agent, tmp_path: Path):
    """Exercise actual routing with dependency-injected isolated state."""
    from fastapi.testclient import TestClient
    from src.agent.session_store import SessionStore
    from src.api.app import create_app
    sessions = SessionStore(tmp_path / "sessions.json")
    with TestClient(create_app(agent=agent, session_store=sessions, eval_dir=tmp_path / "reports")) as client:
        yield client


def test_api_conversations_chat_stream_and_scoped_delete(api_client):
    api = api_client
    health = api.get("/api/health").json()
    assert health["provider"] == "mock" and health["counts"]["working"] == 0
    assert api.get("/api/conversations").json() == []
    reply = api.post("/api/chat", json={"message": "hello world", "use_react": False})
    assert reply.status_code == 200
    conv = reply.json()["conversation_id"]
    assert api.get(f"/api/conversations/{conv}").json()["message_count"] == 2
    streamed = api.post("/api/chat/stream", json={"message": "stream example", "use_react": False})
    assert streamed.headers["content-type"].startswith("text/event-stream")
    frames = [json.loads(line[6:]) for line in streamed.text.splitlines() if line.startswith("data: ")]
    assert [frame["type"] for frame in frames] == ["retrieval", "reasoning", "token", "memory_written", "done"]
    other = frames[-1]["conversation_id"]
    assert other != conv and streamed.headers["X-Conversation-ID"] == other
    assert api.get(f"/api/conversations/{other}").json()["message_count"] == 2
    assert api.delete(f"/api/conversations/{conv}?delete_memories=true").status_code == 200
    assert api.get(f"/api/conversations/{conv}").status_code == 404
    assert api.get(f"/api/conversations/{other}").status_code == 200
    assert [item["content"] for item in api.get("/api/memories").json()["items"]] == ["stream example"]
    assert api.delete(f"/api/conversations/{other}").status_code == 200
    assert api.get("/api/memories").json()["total"] == 1


def test_api_memory_mutation_pagination_and_graph(api_client, store):
    api = api_client
    conv = api.post("/api/conversations", json={"title": "example"}).json()["id"]
    first = api.post("/api/memories", json={"content": "first python note", "importance": 9, "tags": ["tag"],
                                            "conversation_id": conv}).json()
    second = api.post("/api/memories", json={"content": "second python note", "importance": 4}).json()
    listed = api.get("/api/memories?search=python&min_importance=3&sort_by=importance&offset=1&limit=1").json()
    assert listed["total"] == 2 and listed["items"][0]["id"] == second["id"]
    assert api.get("/api/memories?tag=tag").json()["total"] == 1
    mid = first["id"]
    updated = api.patch(f"/api/memories/{mid}", json={"content": "unrelated edited", "layer": "semantic", "tags": []})
    assert updated.status_code == 200 and updated.json()["layer"] == "semantic"
    assert updated.json()["tags"] == [f"conv:{conv}"]
    assert store.get(mid).embedding == [0.0, 0.0, 1.0]
    graph = api.get("/api/graph").json()
    assert next(node for node in graph["nodes"] if node["id"] == mid)["content"] == "unrelated edited"
    assert api.post("/api/graph/activate", json={"seed_ids": [mid], "max_hops": 1, "decay": 0.5}).json()["min_hops"][mid] == 0
    assert api.post("/api/graph/rebuild").json()["nodes"] == 2
    assert api.delete(f"/api/memories/{mid}").status_code == 200
    assert api.get("/api/memories?layer=archived").json()["items"][0]["id"] == mid
    assert api.post(f"/api/memories/{mid}/restore").json()["status"] == "active"
    assert api.delete(f"/api/memories/{mid}?hard=true").status_code == 200
    assert api.delete(f"/api/memories/{mid}").status_code == 404
    assert api.post("/api/memories/archive-scan", json={"threshold": 0}).json()["archived"] == 0
    assert api.post("/api/memories/distill", json={"min_cluster_size": 2, "min_age_days": 0}).status_code == 200


def test_api_retrieval_overrides_in_parallel_and_configs(api_client):
    api = api_client
    api.post("/api/memories", json={"content": "python fixture"})
    original = api.get("/api/config/retrieval").json()
    def lookup(alpha: float) -> float:
        response = api.post("/api/retrieval/search", json={"query": "python", "weights": {
            "alpha": alpha, "beta": 0, "gamma": 0, "delta": 0, "epsilon": 1,
        }})
        assert response.status_code == 200
        assert response.json()["results"][0]["bm25"] == pytest.approx(2 / 3)
        return response.json()["effective_weights"]["alpha"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(lookup, alpha) for alpha in (1.0, 3.0)]
        chat = pool.submit(api.post, "/api/chat", json={"message": "normal request", "use_react": False})
        assert [item.result() for item in pending] == [0.5, 0.75]
        assert chat.result().status_code == 200
    assert api.get("/api/config/retrieval").json() == original
    update = api.patch("/api/config/retrieval", json={"forgetting": {"tau_days": 10}, "weights": {"alpha": 1}}).json()
    assert update["forgetting"]["tau_days"] == 10
    curve = api.get("/api/forgetting/simulate?days=10&recall_counts=0,3").json()
    assert curve["tau_days"] == 10
    assert curve["curves"][0]["points"][-1]["retrievability"] == pytest.approx(math.exp(-1))
    assert api.get("/api/forgetting/simulate?recall_counts=bad").status_code == 422
    assert api.get("/api/memories?limit=-1").status_code == 422
    assert api.post("/api/retrieval/search", json={"query": "x", "top_k": 0}).json()["error"]["code"] == "validation_error"
    assert api.options("/api/chat", headers={
        "Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST",
    }).headers["access-control-allow-origin"] == "http://127.0.0.1:5173"


def test_api_evaluation_isolated_and_safe_validation(api_client, tmp_path, store, monkeypatch):
    api = api_client
    assert api.get("/api/evaluation/reports").json()["reports"] == []
    assert api.post("/api/evaluation/run", json={"dataset": "../private"}).status_code == 422
    done = api.post("/api/evaluation/run", json={"dataset": "builtin", "ablation": True})
    assert done.status_code == 200
    assert done.json()["metrics"]["total_queries"] == 8
    assert len(done.json()["ablations"]) == 7 and not store.get_all_active()
    reports = api.get("/api/evaluation/reports").json()["reports"]
    assert len(reports) == 1 and reports[0]["status"] == "ok"
    (tmp_path / "reports" / "bad.json").write_text("{invalid", encoding="utf-8")
    assert any(item["status"] == "invalid" for item in api.get("/api/evaluation/reports").json()["reports"])
    from src.evaluation.benchmark import BenchmarkRunner
    def fail(*args, **kwargs):
        raise RuntimeError("private internal detail")
    monkeypatch.setattr(BenchmarkRunner, "run_benchmark", fail)
    failed = api.post("/api/evaluation/run", json={"dataset": "builtin"})
    assert failed.status_code == 500 and "private internal detail" not in failed.text
    assert not store.get_all_active()


def test_api_sse_failure_does_not_persist_completed_messages(api_client, agent):
    async def broken(*args, **kwargs):
        yield {"type": "token", "content": "partial"}
        raise RuntimeError("private internal detail")
    agent._get_llm().chat_stream = broken
    result = api_client.post("/api/chat/stream", json={"message": "please reply", "use_react": False})
    assert "event: error" in result.text and "event: done" not in result.text
    assert "private internal detail" not in result.text
    conv = result.headers["X-Conversation-ID"]
    assert api_client.get(f"/api/conversations/{conv}").json()["messages"] == []

@pytest.mark.asyncio
async def test_agent_reports_background_failure_and_stream_does_not_finish(agent, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("private path")
    monkeypatch.setattr(agent, "_persist_turn", fail)
    result = await agent.turn("pending failure", async_write=True, use_react=False)
    assert result.write_pending and not result.written_memory_ids
    assert (await agent.flush_pending_writes())["failures"] == 1
    events = []
    with pytest.raises(OSError):
        async for event in agent.turn_stream("stream failure", use_react=False):
            events.append(event)
    assert [event["type"] for event in events] == ["retrieval", "reasoning", "token"]
    assert (await agent.flush_pending_writes())["failures"] == 2


@pytest.mark.asyncio
async def test_real_asgi_disconnect_closes_upstream_without_done(agent, tmp_path):
    from src.agent.session_store import SessionStore
    from src.api.app import create_app
    closed = asyncio.Event()
    token_sent = asyncio.Event()
    sessions = SessionStore(tmp_path / "sessions.json")
    async def upstream(*args, **kwargs):
        try:
            yield {"type": "token", "content": "partial"}
            await asyncio.Event().wait()
        finally:
            closed.set()
    agent._get_llm().chat_stream = upstream
    app = create_app(agent=agent, session_store=sessions, eval_dir=tmp_path / "reports")
    body = json.dumps({"message": "do not save this", "use_react": False}).encode()
    sent = []
    requests = 0
    async def receive():
        nonlocal requests
        requests += 1
        if requests == 1:
            return {"type": "http.request", "body": body, "more_body": False}
        await token_sent.wait()
        return {"type": "http.disconnect"}
    async def send(event):
        sent.append(event)
        if b"event: token" in event.get("body", b""):
            token_sent.set()
    scope = {
        "type": "http", "http_version": "1.1", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST", "scheme": "http", "path": "/api/chat/stream", "root_path": "", "query_string": b"",
        "headers": [(b"content-type", b"application/json")], "client": ("local", 123), "server": ("local", 80),
    }
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app(scope, receive, send), timeout=3)
    assert closed.is_set() and not agent._pending_tasks
    assert all(b"event: done" not in event.get("body", b"") for event in sent)
    assert sessions.list()[0].message_count == 0 and not agent._get_store().get_all_active()


def test_graph_rebuild_preserves_explicit_source_and_contradiction_edges(agent, store):
    source = agent.create_memory("source")
    summary = agent.create_memory("summary", layer="semantic")
    other = agent.create_memory("other")
    graph = agent._get_graph()
    graph.add_link(summary.id, source.id, graph.EDGE_ELABORATES)
    graph.add_link(other.id, source.id, graph.EDGE_CONTRADICTS)
    assert agent.rebuild_graph_from_store() == 3
    assert graph.G[summary.id][source.id]["relation"] == graph.EDGE_ELABORATES
    assert graph.G[other.id][source.id]["relation"] == graph.EDGE_CONTRADICTS


@pytest.mark.asyncio
async def test_api_delete_waits_for_writes_owned_by_that_session(agent, tmp_path, monkeypatch):
    import httpx
    from threading import Event
    from src.agent.session_store import SessionStore
    from src.api.app import create_app

    started, release = Event(), Event()
    persist = agent._persist_turn
    def pending(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return persist(*args, **kwargs)
    monkeypatch.setattr(agent, "_persist_turn", pending)
    app = create_app(agent=agent, session_store=SessionStore(tmp_path / "sessions.json"))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as client:
        response = await client.post("/api/chat", json={"message": "in flight", "async_write": True, "use_react": False})
        assert response.json()["write_pending"]
        conv = response.json()["conversation_id"]
        assert await asyncio.to_thread(started.wait, 2)
        deleted = asyncio.create_task(client.delete(f"/api/conversations/{conv}?delete_memories=true"))
        try:
            await asyncio.sleep(0.05)
            assert not deleted.done()
            assert (await client.get("/api/conversations")).status_code == 200
        finally:
            release.set()
        assert (await asyncio.wait_for(deleted, 2)).json()["deleted_memories"] == 1
        assert not agent._get_store().get_all_active()

def test_api_evaluation_first_request_never_opens_agent_store(agent, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.agent.session_store import SessionStore
    from src.api.app import create_app

    def reject_store():
        raise AssertionError("evaluation tried to access the agent store")
    monkeypatch.setattr(agent, "_get_store", reject_store)
    assert agent._retriever is None
    app = create_app(agent=agent, session_store=SessionStore(tmp_path / "empty.json"), eval_dir=tmp_path / "reports")
    with TestClient(app) as client:
        result = client.post("/api/evaluation/run", json={"dataset": "builtin"})
        assert result.status_code == 200 and result.json()["metrics"]["total_queries"] == 8
    assert agent._retriever is None
