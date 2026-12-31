"""Regression tests for Step 1 provider integration and retrieval."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml

from src.evaluation.benchmark import BenchmarkMetrics, BenchmarkRunner
from src.llm import client as llm_module
from src.llm.client import LLMClient
from src.memory.graph import MemoryGraph
from src.memory.storage import MemoryEntry, MemoryStore
from src.retrieval.bm25 import BM25Scorer
from src.retrieval.hybrid import HybridRetriever


@pytest.fixture
def llm_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate dotenv loading, provider settings and SQLite from the local project."""
    monkeypatch.setattr(llm_module, "__file__", str(tmp_path / "src/llm/client.py"))
    monkeypatch.setenv("STEP1_TEST_KEY", "")
    monkeypatch.delenv("STEP1_TEST_KEY", raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    (tmp_path / ".env").write_text("STEP1_TEST_KEY=dotenv-test-value\n", encoding="utf-8")
    path = tmp_path / "llm.yaml"
    path.write_text(yaml.safe_dump({
        "active": "primary",
        "defaults": {"temperature": 0.1, "max_tokens": 32, "max_retries": 1},
        "providers": {
            "primary": {
                "base_url": "https://opencode.ai/zen/go/v1",
                "model": "primary-model",
                "api_key_env": "STEP1_TEST_KEY",
            },
            "fallback": {
                "base_url": "https://fallback.test/v1",
                "model": "fallback-model",
                "require_session_header": True,
                "temperature": 0.7,
                "max_tokens": 96,
                "timeout_seconds": 12,
            },
            "plain": {"base_url": "https://plain.test/v1", "model": "plain-model"},
        },
    }), encoding="utf-8")
    return path


def use_http_transport(monkeypatch: pytest.MonkeyPatch, transport: httpx.MockTransport) -> None:
    """Use httpx serialization and response handling without making network calls."""
    real_client = httpx.AsyncClient

    def create_client(**kwargs: object) -> httpx.AsyncClient:
        """Attach a local HTTP transport."""
        return real_client(transport=transport, **kwargs)

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", create_client)


def completion() -> httpx.Response:
    """Return an OpenAI-compatible response with text separate from reasoning."""
    return httpx.Response(200, json={
        "id": "test-response",
        "choices": [{
            "message": {"role": "assistant", "content": "answer", "reasoning_content": "analysis"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    })


@pytest.mark.parametrize("stream_outcome", ["stop", "http_error", "length"])
def test_llm_tool_default_uses_active_provider_and_isolated_sqlite(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, stream_outcome: str,
) -> None:
    """The default CLI exercises both calls without initializing a memory store."""
    from tools import test_llm as tool

    db_paths = []
    requests = []
    answer = "连接成功 provider-only-output"

    def make_client(*, db_path: Path) -> LLMClient:
        """Connect the CLI to the temporary provider config and SQLite path."""
        db_paths.append(db_path)
        return LLMClient(str(llm_config), db_path=db_path)

    def disallow_store(*args: object, **kwargs: object) -> None:
        """Fail immediately if the default CLI enters the memory path."""
        pytest.fail("default CLI initialized a memory store")

    def respond(request: httpx.Request) -> httpx.Response:
        """Exercise real request serialization and SSE parsing with fake credentials."""
        body = json.loads(request.content)
        requests.append((body["model"], body.get("stream", False)))
        assert request.headers.get("authorization") == "Bearer dotenv-test-value"
        if not body.get("stream"):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": answer}}],
                "usage": {"total_tokens": 5},
            })
        if stream_outcome == "http_error":
            return httpx.Response(503, json={"error": "provider-only-output"})
        chunk = json.dumps({"choices": [{"delta": {"content": answer}, "finish_reason": stream_outcome}]})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
            f"data: {chunk}\n\ndata: {{\"choices\":[],\"usage\":{{\"total_tokens\":6}}}}\n\n"
            "data: [DONE]\n\n"
        ))

    monkeypatch.setattr(tool, "LLMClient", make_client)
    monkeypatch.setattr(MemoryStore, "__init__", disallow_store)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    caplog.set_level(logging.INFO)
    use_http_transport(monkeypatch, httpx.MockTransport(respond))

    assert tool.main([]) == (0 if stream_outcome == "stop" else 1)
    assert requests == [("primary-model", False), ("primary-model", True)]
    assert len(db_paths) == 1
    assert db_paths[0].is_relative_to(tmp_path)
    assert not db_paths[0].exists()
    assert "provider=primary model=primary-model" in caplog.text
    assert {
        "stop": "sqlite successful_rows=2",
        "http_error": "error=HTTP 503",
        "length": "error=stream exceeded the output token limit",
    }[stream_outcome] in caplog.text
    assert "provider-only-output" not in caplog.text
    assert "dotenv-test-value" not in caplog.text


def test_sync_opencode_session_and_dotenv(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sync and async requests share the instance session and keep reasoning separate."""
    headers = []
    used_file_key = []

    def respond(request: httpx.Request) -> httpx.Response:
        """Observe only fake authentication and session behavior."""
        headers.append(request.headers.get("x-opencode-session"))
        used_file_key.append(request.headers.get("authorization") == "Bearer dotenv-test-value")
        return completion()

    use_http_transport(monkeypatch, httpx.MockTransport(respond))
    messages = [{"role": "user", "content": "hello"}]
    client = LLMClient(str(llm_config), db_path=tmp_path / "first.sqlite")
    result = client.chat_sync(messages)
    asyncio.run(client.chat(messages))
    client.chat_sync(messages, session_id="conversation")
    client.chat_sync(messages, session_id="ses_existing")

    monkeypatch.setenv("STEP1_TEST_KEY", "environment-test-value")
    second = LLMClient(str(llm_config), db_path=tmp_path / "second.sqlite")
    second.chat_sync(messages)
    second.switch_provider("plain")
    second.chat_sync(messages)
    assert re.fullmatch(r"ses_[0-9a-f]{12}", headers[0])
    assert headers[0] == headers[1]
    assert headers[2:4] == ["ses_conversation", "ses_existing"]
    assert re.fullmatch(r"ses_[0-9a-f]{12}", headers[4])
    assert headers[0] != headers[4]
    assert headers[5] is None
    assert used_file_key == [True, True, True, True, False, False]
    assert (result.text, result.reasoning_content, result.total_tokens) == ("answer", "analysis", 5)
    assert result.raw["id"] == "test-response"
    assert "choices" not in result.raw


def test_concurrent_fallback_uses_provider_defaults_without_switching(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """While fallback is busy, another request still uses the active provider."""
    client = LLMClient(str(llm_config), db_path=tmp_path / "concurrent-fallback.sqlite")
    requests = {}

    async def run_calls() -> None:
        """Force the second request to begin inside the first request's fallback."""
        fallback_started = asyncio.Event()
        release_fallback = asyncio.Event()

        async def respond(request: httpx.Request) -> httpx.Response:
            """Fail only request A on primary and hold only its fallback."""
            body = json.loads(request.content)
            message = body["messages"][0]["content"]
            requests[(request.url.host, message)] = (
                body["temperature"], body["max_tokens"], request.extensions["timeout"]["read"],
                request.headers.get("x-opencode-session"),
            )
            if request.url.host == "opencode.ai" and message == "A":
                return httpx.Response(503, json={"error": "provider-only-detail"})
            if request.url.host == "fallback.test" and message == "A":
                fallback_started.set()
                await release_fallback.wait()
            return completion()

        use_http_transport(monkeypatch, httpx.MockTransport(respond))
        first = asyncio.create_task(client.chat(
            [{"role": "user", "content": "A"}],
            fallback_providers=["unknown", "fallback"],
            session_id="explicit",
        ))
        await asyncio.wait_for(fallback_started.wait(), timeout=3)
        try:
            second = await client.chat(
                [{"role": "user", "content": "B"}], temperature=0, max_tokens=7,
            )
            assert second.provider == "primary"
        finally:
            release_fallback.set()
        assert (await first).provider == "fallback"

    asyncio.run(run_calls())
    assert requests[("opencode.ai", "A")] == (0.1, 32, 60, "ses_explicit")
    assert requests[("fallback.test", "A")] == (0.7, 96, 12, "ses_explicit")
    assert requests[("opencode.ai", "B")][:3] == (0, 7, 60)
    assert client.active_provider == "primary"
    assert "provider-only-detail" not in caplog.text


@pytest.mark.parametrize("done_marker", ["data: [DONE]\n\n", ""])
def test_stream_keeps_last_usage_and_logs_completion(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, done_marker: str,
) -> None:
    """Terminal usage can arrive after the finish reason, before DONE or clean EOF."""
    db_path = tmp_path / "stream.sqlite"
    client = LLMClient(str(llm_config), db_path=db_path)

    def respond(request: httpx.Request) -> httpx.Response:
        """Return streamed reasoning, two text deltas and final usage."""
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["stream_options"]["include_usage"] is True
        assert request.headers["x-opencode-session"] == "ses_stream"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
            ': keep-alive\n\n'
            'data: {"choices":[{"delta":{"reasoning_content":"why"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"hel"}}],"usage":null}\n\n'
            'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":8,"total_tokens":11}}'
            + ("\n\n" + done_marker if done_marker else "")
        ))

    use_http_transport(monkeypatch, httpx.MockTransport(respond))

    async def receive() -> list[dict]:
        """Collect the public streaming events."""
        return [event async for event in client.chat_stream(
            [{"role": "user", "content": "hello"}], session_id="stream", experiment_tag="smoke",
        )]

    events = asyncio.run(receive())
    assert events[:-1] == [
        {"type": "reasoning", "content": "why"},
        {"type": "token", "content": "hel"},
        {"type": "token", "content": "lo"},
    ]
    assert events[-1]["type"] == "done"
    assert events[-1]["text"] == "hello"
    assert events[-1]["latency_ms"] >= 0
    assert events[-1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 8, "total_tokens": 11}
    with sqlite3.connect(db_path) as db:
        assert db.execute(
            "SELECT provider, model, total_tokens, experiment_tag FROM call_logs",
        ).fetchall() == [("primary", "primary-model", 11, "smoke")]


@pytest.mark.parametrize("end", [
    'data: {"error":{"message":"provider-only-detail"}}\n\ndata: [DONE]\n',
    'event: error\ndata: {"message":"provider-only-detail"}\n\ndata: [DONE]\n',
    'data: {"choices":[{"delta":{},"finish_reason":"error"}]}\n\ndata: [DONE]\n',
    "data: {malformed\n",
    "",
])
def test_failed_or_truncated_stream_does_not_finish_successfully(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An error after a token must raise without emitting or logging a success."""
    db_path = tmp_path / "failed-stream.sqlite"
    client = LLMClient(str(llm_config), db_path=db_path)

    def respond(request: httpx.Request) -> httpx.Response:
        """Send a token followed by the parametrized failure."""
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
            'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n' + end
        ))

    use_http_transport(monkeypatch, httpx.MockTransport(respond))
    events = []

    async def receive() -> None:
        """Retain events emitted before a stream fails."""
        async for event in client.chat_stream([{"role": "user", "content": "hello"}]):
            events.append(event)

    with pytest.raises(RuntimeError) as error:
        asyncio.run(receive())
    assert events == [{"type": "token", "content": "partial"}]
    assert "provider-only-detail" not in str(error.value)
    assert "provider-only-detail" not in caplog.text
    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT count(*) FROM call_logs").fetchone() == (0,)


@pytest.mark.parametrize(("delta", "finish_reason", "reason"), [
    ({"content": "连接成功"}, "length", "stream exceeded the output token limit"),
    ({}, "content_filter", "stream content was filtered"),
    ({"tool_calls": [{"index": 0}]}, "tool_calls", "stream requested unsupported tool calls"),
    ({"role": "assistant"}, None, "stream completed without text"),
    ({"reasoning_content": "considered"}, "stop", "stream completed without text"),
])
def test_stream_rejects_non_text_terminal_states(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    delta: dict, finish_reason: str | None, reason: str,
) -> None:
    """A terminal marker alone cannot turn a non-text result into a success."""
    db_path = tmp_path / "terminal.sqlite"
    client = LLMClient(str(llm_config), db_path=db_path)
    chunk = json.dumps({"choices": [{"delta": delta, "finish_reason": finish_reason}]})
    use_http_transport(monkeypatch, httpx.MockTransport(lambda req: httpx.Response(
        200, text=f"data: {chunk}\n\ndata: [DONE]\n\n",
    )))
    observed = []

    async def consume() -> None:
        """Keep the public events available even after a streaming error."""
        async for event in client.chat_stream([{"role": "user", "content": "hello"}]):
            observed.append(event)

    with pytest.raises(RuntimeError, match=reason):
        asyncio.run(consume())
    assert all(event["type"] != "done" for event in observed)
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT count(*) FROM call_logs").fetchone() == (0,)


def test_stream_joins_sse_data_lines_and_preserves_eof_done(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode a CRLF frame with multiple data fields and a final unframed DONE."""
    db_path = tmp_path / "multiline.sqlite"
    client = LLMClient(str(llm_config), db_path=db_path)
    payload = (
        ': keep-alive\r\n\r\n'
        'data: {"choices":[{"delta":{\r\n'
        ': comment in the same event\r\n'
        'data: "reasoning_content":"why","content":"ok"}}]}\r\n\r\n'
        'data:\r\n\r\n'
        'data: {"choices":[],\r\ndata: "usage":{"total_tokens":5}}\r\n\r\n'
        'data: [DONE]'
    )
    use_http_transport(monkeypatch, httpx.MockTransport(lambda req: httpx.Response(200, text=payload)))

    async def consume() -> list[dict]:
        """Collect the events for the real stream parser."""
        return [event async for event in client.chat_stream([{"role": "user", "content": "hello"}])]

    events = asyncio.run(consume())
    assert events[:2] == [{"type": "reasoning", "content": "why"}, {"type": "token", "content": "ok"}]
    assert events[2]["type"] == "done" and events[2]["text"] == "ok"
    assert len(events) == 3 and events[2]["usage"] == {"total_tokens": 5}
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT total_tokens FROM call_logs").fetchall() == [(5,)]


def test_stream_cancellation_closes_transport_without_success(
    llm_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve cancellation and close a transport blocked on its next frame."""
    db_path = tmp_path / "cancel.sqlite"
    client = LLMClient(str(llm_config), db_path=db_path)

    async def cancel() -> None:
        """Cancel after the reader requests another frame."""
        blocked = asyncio.Event()
        observed = []

        class PausedResponse(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self) -> AsyncIterator[bytes]:
                """Emit one token and pause until the consumer cancels."""
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                blocked.set()
                await asyncio.Event().wait()

            async def aclose(self) -> None:
                """Observe when httpx closes the response body."""
                self.closed = True

        response = PausedResponse()
        use_http_transport(monkeypatch, httpx.MockTransport(lambda req: httpx.Response(200, stream=response)))

        async def consume() -> None:
            """Collect events until cancellation interrupts the stream."""
            async for event in client.chat_stream([{"role": "user", "content": "hello"}]):
                observed.append(event)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(blocked.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert response.closed and observed == [{"type": "token", "content": "partial"}]

    asyncio.run(cancel())
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT count(*) FROM call_logs").fetchone() == (0,)


def test_graph_uses_strongest_shortest_path_per_seed_in_both_directions() -> None:
    """A diamond and reciprocal edges produce the same bounded scores in either order."""
    edges = [
        ("A", "L", 0.4), ("R", "A", 2.0), ("L", "T", 1.0), ("T", "R", 0.8),
        ("P", "T", 1.0), ("R", "T", 0.1), ("A", "Z", -1.0), ("T", "U", 1.0),
    ]
    seeds = {"A": 1.0, "P": 0.5, "missing": 0.9, "R": 0.0, "U": 1.5, "Z": float("nan")}
    graph = MemoryGraph()
    reversed_graph = MemoryGraph()
    for source, target, weight in edges:
        graph.add_link(source, target, weight=weight)
    for source, target, weight in reversed(edges):
        reversed_graph.add_link(source, target, weight=weight)

    activations, hops = graph.bfs_activate_multi(seeds, max_hops=3, decay=0.5)
    assert (activations, hops) == reversed_graph.bfs_activate_multi(
        dict(reversed(seeds.items())), max_hops=3, decay=0.5,
    )
    assert activations == pytest.approx({
        "L": 0.325, "R": 0.6, "T": 0.45, "P": 0.1, "U": 0.225, "A": 0.05,
    })
    assert hops == {"A": 0, "P": 0, "L": 1, "R": 1, "Z": 1, "T": 1, "U": 2}
    solo_activations, solo_hops = graph.bfs_activate_multi({"A": 1}, max_hops=1)
    assert "A" not in solo_activations and solo_hops["A"] == 0
    assert "T" not in solo_hops

    for source in ("X", "Y", "W"):
        graph.add_link(source, "target")
    assert graph.bfs_activate_multi({"X": 1, "Y": 1, "W": 1})[0]["target"] == 1.0


def test_bm25_keeps_terms_and_replacing_document_removes_old_postings() -> None:
    """English compounds, numeric terms and Han bigrams survive tokenization."""
    scorer = BM25Scorer()
    scorer.add_document("study", "我的Python BGE-M3 2027 211 人大")
    scorer.add_document("other", "C.1 2110 20270 BGE-M30")
    assert {"python", "bge-m3", "2027", "211", "人大"} <= set(scorer.docs["study"])
    assert "的" not in scorer.docs["study"]
    for term in ["python", "bge-m3", "2027", "211", "人大"]:
        assert set(scorer.score(term)) == {"study"}
    scorer.add_document("study", "database")
    assert scorer.N == 2
    assert "python" not in scorer.df and not scorer.score("python")
    assert scorer.df["database"] == 1
    assert scorer.avg_dl == 2.5


def test_bm25_rebuild_replaces_index_and_normalizes_deterministically() -> None:
    """A rebuilt index contains the new corpus and max-normalized scores."""
    scorer = BM25Scorer()
    scorer.add_document("deleted", "python")
    scorer.rebuild_from_entries([
        MemoryEntry(id="b", content="golang"),
        MemoryEntry(id="a", content="golang"),
        MemoryEntry(id="z", content="golang extra words"),
    ])
    assert scorer.N == 3
    assert scorer.score("python") == {}
    scores = scorer.score("golang")
    assert list(scores) == ["a", "b", "z"]
    assert scores["a"] == scores["b"] == pytest.approx(100 / 141)
    assert 0 < scores["z"] < 1


def test_retrieve_rebuilds_from_chroma_and_recalls_bm25_only_hit(tmp_path: Path) -> None:
    """An exact lexical match can be found outside vector top-k after rebinding."""
    store = MemoryStore(persist_dir=str(tmp_path / "chroma"))
    store.add(MemoryEntry(id="vector", content="天气不错", embedding=[1.0, 0.0]))
    store.add(MemoryEntry(id="lexical", content="BGE-M3", embedding=[0.0, 1.0]))
    store.add(MemoryEntry(id="archive", content="BGE-M3", embedding=[0.0, 1.0], status="archived"))
    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object())
    assert retriever._bm25.N == 2
    retriever._bm25 = BM25Scorer()  # An index cleared while the same store is still bound.
    results = retriever.retrieve("BGE-M3", query_embedding=[1.0, 0.0], top_k=1)
    assert [result.memory_id for result in results] == ["vector", "lexical"]
    assert results[1].score_bm25 == pytest.approx(56 / 75)
    assert results[1].score_sim == 0.0


class CandidateStore:
    """Return controlled vector candidates while keeping the real ranking path."""

    def __init__(self, entries: list[MemoryEntry], vector_ids: list[str]) -> None:
        """Set active and stale persisted entries plus the vector result list."""
        self.entries = {entry.id: entry for entry in entries}
        self.vector_ids = vector_ids

    def search(self, *, query_embedding: list[float], n_results: int, where_filter: dict) -> list[MemoryEntry]:
        """Return the controlled vector results and verify the active filter."""
        assert query_embedding == [1.0, 0.0]
        assert where_filter == {"status": "active"}
        return [self.entries[doc_id] for doc_id in self.vector_ids[:n_results]]

    def get(self, doc_id: str) -> MemoryEntry | None:
        """Read a single persisted entry regardless of status."""
        return self.entries.get(doc_id)

    def get_all_active(self) -> list[MemoryEntry]:
        """Return the persisted active corpus for index reconstruction."""
        return [entry for entry in self.entries.values() if entry.status == "active"]


def test_retrieve_expands_from_vector_and_lexical_seeds_and_rescores() -> None:
    """Both initial candidate channels can activate a new memory by weighted paths."""
    store = CandidateStore([
        MemoryEntry(id="vec", content="vector", embedding=[1.0, 0.0]),
        MemoryEntry(id="word", content="exactterm", embedding=[-1.0, 0.0]),
        MemoryEntry(id="mid", content="link", embedding=[0.0, 1.0]),
        MemoryEntry(id="far", content="exactterm in longer text", embedding=[0.0, 1.0]),
        MemoryEntry(id="archive", status="archived", embedding=[0.0, 1.0]),
    ], ["vec", "vec"])
    graph = MemoryGraph()
    graph.add_link("mid", "vec", weight=0.4)
    graph.add_link("far", "mid")
    graph.add_link("far", "word")
    graph.add_link("archive", "vec")

    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object(), graph=graph)
    result = retriever.retrieve("exactterm", query_embedding=[1.0, 0.0], top_k=1)
    by_id = {item.memory_id: item for item in result}
    assert len(result) == len(by_id) == 3
    assert set(by_id) == {"vec", "word", "far"}
    assert by_id["vec"].score_graph_act == pytest.approx(0.03456)
    assert by_id["vec"].graph_hops == 0
    assert by_id["far"].score_graph_act == pytest.approx(0.3264)
    assert by_id["far"].graph_hops == 1
    assert 0 < by_id["far"].score_bm25 < 1
    assert by_id["far"].score_sim == 0.0
    far_gate = max(by_id["far"].score_bm25, by_id["far"].score_graph_act)
    assert by_id["far"].final_score == pytest.approx(
        0.15 * 0.3264 + 0.20 * by_id["far"].score_bm25 + far_gate * (0.20 * 0.5 + 0.15 * (4 / 9))
    )
    assert [item.final_score for item in result] == sorted(
        (item.final_score for item in result), reverse=True,
    )


def test_bm25_recall_does_not_require_any_vector_hits() -> None:
    """Lexical-only recall works even when vector search returns nothing."""
    store = CandidateStore([MemoryEntry(id="word", content="BGE-M3")], [])
    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object())
    [result] = retriever.retrieve("BGE-M3", query_embedding=[1.0, 0.0], top_k=1)
    assert result.memory_id == "word" and result.score_bm25 == pytest.approx(2 / 3)


def test_retrieve_resolves_two_hop_graph_hit_and_omits_inactive_bridge() -> None:
    """An inactive intermediate node can carry activation without appearing in results."""
    store = CandidateStore([
        MemoryEntry(id="seed", embedding=[1.0, 0.0]),
        MemoryEntry(id="bridge", status="archived", embedding=[0.0, 1.0]),
        MemoryEntry(id="far", embedding=[0.0, 1.0]),
    ], ["seed"])
    graph = MemoryGraph()
    graph.add_link("seed", "bridge")
    graph.add_link("far", "bridge")
    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object(), graph=graph)
    results = retriever.retrieve("query", query_embedding=[1.0, 0.0], top_k=1)
    assert [result.memory_id for result in results] == ["seed", "far"]
    assert results[1].graph_hops == 2
    assert results[1].score_graph_act == pytest.approx(0.216)


@pytest.mark.parametrize("mutation", ["archive", "import", "update"])
def test_lexical_top_k_uses_current_active_chroma_snapshot(tmp_path: Path, mutation: str) -> None:
    """A populated lexical index tracks persisted changes before applying its cap."""
    store = MemoryStore(str(tmp_path / "chroma"))
    for entry in (
        MemoryEntry(id="vector", content="weather", embedding=[1.0, 0.0]),
        MemoryEntry(id="first", content="python", embedding=[0.0, 1.0]),
        MemoryEntry(id="second", content="python notes and examples", embedding=[0.0, 1.0]),
    ):
        store.add(entry)
    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object())
    assert list(retriever._bm25.score("python", top_k=1)) == ["first"]
    query = "python"
    if mutation == "archive":
        store.archive("first")
        expected = "python notes and examples"
    elif mutation == "import":
        query = expected = "importunique"
        source = tmp_path / "import.json"
        source.write_text(json.dumps([{"content": expected, "embedding": [0.0, 1.0]}]), encoding="utf-8")
        assert store.import_from_json(str(source)) == 1
    else:
        query = expected = "updatedunique"
        store.update_metadata("first", content=expected)

    results = retriever.retrieve(query, query_embedding=[1.0, 0.0], top_k=1)
    assert {result.content for result in results} == {"weather", expected}
    [lexical] = [result for result in results if result.score_bm25 > 0]
    expected_bm25 = {"archive": 200 / 327, "import": 280 / 393, "update": 80 / 111}
    assert lexical.content == expected and lexical.score_bm25 == pytest.approx(expected_bm25[mutation])
    if mutation != "import":
        assert list(retriever._bm25.score("python")) == ["second"]


@pytest.mark.parametrize("channel", ["lexical", "graph"])
def test_retrieve_keeps_imported_vectors_from_another_dimension(tmp_path: Path, channel: str) -> None:
    """Both expansion paths keep their own evidence when an imported vector cannot be compared."""
    store = MemoryStore(str(tmp_path / "chroma"))
    store.add(MemoryEntry(id="current", content="current", embedding=[1.0, 0.0]))
    source = tmp_path / "legacy.json"
    source.write_text(json.dumps([{
        "layer": "semantic", "content": "legacyterm", "embedding": [1.0, 0.0, 0.0],
    }]), encoding="utf-8")
    assert store.import_from_json(str(source)) == 1
    [legacy] = store.get_all_active(layer="semantic")
    graph = MemoryGraph()
    if channel == "graph":
        graph.add_link("current", legacy.id)
    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object(), graph=graph)

    query = "legacyterm" if channel == "lexical" else "unmatched"
    results = retriever.retrieve(query, query_embedding=[1.0, 0.0], top_k=1)
    by_id = {result.memory_id: result for result in results}
    assert set(by_id) == {"current", legacy.id}
    assert by_id["current"].score_sim == 1.0
    assert by_id[legacy.id].score_sim == 0.0
    if channel == "lexical":
        assert by_id[legacy.id].score_bm25 == pytest.approx(2 / 3)
    else:
        assert by_id[legacy.id].score_graph_act == pytest.approx(0.36)
        assert by_id[legacy.id].graph_hops == 1


@pytest.mark.parametrize("embedding", [[], ["bad", "vector"], [float("nan"), 0], [[1, 0]], [0, 0]])
def test_incomparable_embedding_has_zero_semantic_score(embedding: list) -> None:
    """Missing, invalid and zero-length vectors contribute no semantic evidence."""
    assert HybridRetriever._semantic_score(MemoryEntry(embedding=embedding), [1.0, 0.0]) == 0.0


def test_vector_seed_uses_bm25_below_lexical_cutoff(tmp_path: Path) -> None:
    """The top lexical hit must not erase matching terms from a vector candidate."""
    store = MemoryStore(str(tmp_path / "chroma"))
    for entry in (
        MemoryEntry(id="vector", content="python notes more", embedding=[0.5, math.sqrt(0.75)]),
        MemoryEntry(id="lexical", content="python", embedding=[0.0, 1.0]),
        MemoryEntry(id="graph-only", content="reachable", embedding=[0.0, 1.0]),
    ):
        store.add(entry)
    graph = MemoryGraph()
    graph.add_link("vector", "graph-only")
    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=object(), graph=graph)

    assert list(retriever._bm25.score("python", top_k=1)) == ["lexical"]
    results = retriever.retrieve("python", query_embedding=[1.0, 0.0], top_k=1)
    by_id = {result.memory_id: result for result in results}
    assert set(by_id) == {"vector", "lexical", "graph-only"}
    assert by_id["vector"].score_sim == pytest.approx(0.5)
    assert by_id["vector"].score_bm25 == pytest.approx(25 / 42)
    assert by_id["graph-only"].score_graph_act == pytest.approx(69 / 175)
    assert by_id["graph-only"].graph_hops == 1


def test_ablation_switches_reset_to_baseline_proportions(tmp_path: Path) -> None:
    """Consecutive runs preserve baseline-disabled switches and relative weights."""
    config = tmp_path / "memory.yaml"
    config.write_text("retrieval:\n  enable_graph_activation: false\n", encoding="utf-8")
    retriever = HybridRetriever(str(config))

    def weights() -> tuple[float, ...]:
        """Observe the five public weights."""
        return retriever.alpha, retriever.beta, retriever.gamma, retriever.delta, retriever.epsilon

    retriever.set_ablation(["bm25"])
    assert weights() == pytest.approx((6 / 13, 4 / 13, 3 / 13, 0, 0))
    assert not retriever.enable_bm25 and not retriever.enable_graph_activation
    retriever.set_ablation(["recency"])
    assert weights() == pytest.approx((6 / 13, 0, 3 / 13, 0, 4 / 13))
    assert retriever.enable_bm25 and not retriever.enable_recency
    retriever.set_ablation(["semantic", "recency", "importance", "graph_activation", "bm25"])
    assert weights() == (0, 0, 0, 0, 0)
    retriever.set_ablation([])
    # A baseline-disabled signal retains its configured weight for later use.
    assert weights() == (0.30, 0.20, 0.15, 0.15, 0.20)
    assert retriever.enable_recency and not retriever.enable_graph_activation


def test_real_benchmark_then_ablation_syncs_new_truth_and_restores_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real evaluator sees the new corpus and keeps caller settings on success."""
    config = tmp_path / "evaluation.yaml"
    config.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "results")}), encoding="utf-8")
    runner = BenchmarkRunner(str(config))
    store = MemoryStore(str(tmp_path / "chroma"))

    class FixedEmbedder:
        def encode(self, query: str) -> np.ndarray:
            """Use repeatable 2D vectors to exercise the evaluator without a model."""
            return np.array([1.0, 0.0])

    retriever = HybridRetriever()
    retriever.bind_components(store=store, embedder=FixedEmbedder(), graph=MemoryGraph())
    assert runner.run_benchmark(retriever, dataset_name="builtin").total_queries == 8
    initial_ids = set(retriever._bm25.docs)
    assert len(initial_ids) == 8
    retriever.enable_graph_activation = False
    baseline = (0.30, 0.20, 0.15, 0.15, 0.20, False)
    observed = {}
    run_benchmark = runner.run_benchmark

    def settings() -> tuple:
        """Read the public weights and graph switch."""
        return (retriever.alpha, retriever.beta, retriever.gamma, retriever.delta,
                retriever.epsilon, retriever.enable_graph_activation)

    def observe(**kwargs: object) -> BenchmarkMetrics:
        """Record settings and index coverage around real benchmark execution."""
        truth = {doc_id for sample in kwargs["samples"] for doc_id in sample.ground_truth_ids}
        before = settings()
        metrics = run_benchmark(**kwargs)
        observed[kwargs["method_name"]] = (truth, set(retriever._bm25.docs), before)
        return metrics

    monkeypatch.setattr(runner, "run_benchmark", observe)
    results = runner.run_ablation_study(retriever, dataset_name="builtin")
    assert len(results) == 7 and all(result.total_queries == 8 for result in results)
    active = {entry.id for entry in store.get_all_active()}
    assert len(active) == 16
    for truth, index, _ in observed.values():
        assert len(truth) == 8 and not truth & initial_ids
        assert truth <= index == active
    assert observed["ablation_full"][2] == baseline
    assert settings() == baseline
    retriever.enable_graph_activation = True
    assert retriever.enable_graph_activation and retriever.delta == 0.15
    retriever.set_ablation(["bm25"])
    assert retriever.delta == pytest.approx(0.1875)


def test_default_weight_fallback_matches_memory_yaml(tmp_path: Path) -> None:
    """A config without configured weights uses the five project defaults."""
    config = tmp_path / "memory.yaml"
    config.write_text("{}", encoding="utf-8")
    retriever = HybridRetriever(str(config))
    assert (retriever.alpha, retriever.beta, retriever.gamma, retriever.delta, retriever.epsilon) == (
        0.30, 0.20, 0.15, 0.15, 0.20,
    )


def test_benchmark_includes_no_bm25_and_only_semantic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ablation runner uses the intended lexical and semantic-only treatments."""
    config = tmp_path / "evaluation.yaml"
    config.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "results")}), encoding="utf-8")
    runner = BenchmarkRunner(str(config))
    observed = {}

    def evaluate(*, retriever: HybridRetriever, method_name: str, **kwargs: object) -> BenchmarkMetrics:
        """Capture the active signal weights at the evaluation boundary."""
        observed[method_name] = (
            retriever.alpha, retriever.beta, retriever.gamma, retriever.delta, retriever.epsilon,
        )
        return BenchmarkMetrics(method_name=method_name)

    monkeypatch.setattr(runner, "load_dataset", lambda *args, **kwargs: [])
    monkeypatch.setattr(runner, "run_benchmark", evaluate)
    retriever = HybridRetriever()
    runner.run_ablation_study(retriever)
    assert observed["ablation_no_bm25"] == pytest.approx((0.375, 0.25, 0.1875, 0.1875, 0))
    assert observed["ablation_only_semantic"] == (1, 0, 0, 0, 0)
    assert retriever.enable_bm25

