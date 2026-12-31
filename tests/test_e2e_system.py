"""Offline system acceptance tests for the API, demo launcher, and local artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import py_compile
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from httpx import Response

from src.agent.conversation import ConversationAgent
from src.agent.session_store import SessionStore
from src.api.app import create_app
from src.memory.storage import MemoryStore

ROOT = Path(__file__).resolve().parents[1]
API = "/api"
LAUNCHER = ROOT / "tools" / "start_demo.py"
OLD = "2000-01-01T00:00:00+00:00"
EXPECTED_REPLY = "已记录。"


class DeterministicEmbedder:
    """Use explicit directions for fixture topics and hashed bigrams for dataset text."""

    @staticmethod
    def _one(text: str) -> np.ndarray:
        """Return a normalized vector in the same space for both kinds of inputs."""
        vector = np.zeros(64)
        # These unit vectors survive Chroma's float32 round trip exactly.
        chain = {
            "chain-alpha": [1.0, 0.0, 0.0, 0.0, 0.0],
            "chain-bridge": [0.875, 0.375, 0.25, 0.125, 0.125],
            "chain-omega": [0.5, 0.5, 0.5, 0.5, 0.0],
        }
        if text in chain:
            vector[:5] = chain[text]
            return vector
        directions = {
            "不喜欢 Python": 35,
            "Python shared course": -32,
            "Python": 0,
        }
        for token, angle in directions.items():
            if token in text:
                vector[:2] = [math.cos(math.radians(angle)), math.sin(math.radians(angle))]
                return vector

        text = text.casefold().strip()
        bigrams = [text[i:i + 2] for i in range(max(1, len(text) - 1))]
        for bigram in bigrams:
            bucket, sign, *_ = hashlib.sha256(bigram.encode("utf-8")).digest()
            vector[2 + bucket % 62] += 1 if sign % 2 else -1
        norm = np.linalg.norm(vector)
        if norm == 0:
            vector[2] = 1
            return vector
        return vector / norm

    def encode(self, text: str | list[str]) -> np.ndarray:
        """Implement the scalar and batched embedding interface."""
        if isinstance(text, str):
            return self._one(text)
        return np.stack([self._one(item) for item in text])


@dataclass
class FakeLLM:
    """Capture upstream prompts and produce a predictable reply or distillation."""

    active_provider = "fixture"
    providers = {"fixture": {"model": "offline"}}
    calls: list[tuple[list[dict[str, str]], str | None]] = field(default_factory=list)
    reply: str = EXPECTED_REPLY

    async def chat(self, messages: list[dict[str, str]], *, session_id: str | None = None,
                   **options: object) -> SimpleNamespace:
        """Return a complete non-streamed response."""
        self.calls.append((messages, session_id))
        return SimpleNamespace(text=self.reply, total_tokens=8)

    async def chat_stream(self, messages: list[dict[str, str]], *, session_id: str | None = None,
                          **options: object) -> AsyncIterator[dict[str, Any]]:
        """Split the same response across two SSE tokens."""
        self.calls.append((messages, session_id))
        yield {"type": "reasoning", "content": "读取会话上下文"}
        yield {"type": "token", "content": self.reply[:1]}
        yield {"type": "token", "content": self.reply[1:]}
        yield {"type": "done", "text": self.reply, "usage": {"total_tokens": 8}, "latency_ms": 1}


@dataclass
class System:
    """Own the API and inspectable dependencies for one isolated test."""

    client: TestClient
    store: MemoryStore
    llm: FakeLLM
    root: Path


@pytest.fixture
def system(tmp_path: Path) -> Iterator[System]:
    """Run the actual application lifespan with temporary persistent storage."""
    store = MemoryStore(str(tmp_path / "chroma"))
    llm = FakeLLM()
    agent = ConversationAgent(data_dir=tmp_path, store=store, embedder=DeterministicEmbedder(), llm_client=llm)
    app = create_app(agent=agent, session_store=SessionStore(tmp_path / "sessions.json"),
                     eval_dir=tmp_path / "reports")
    try:
        with TestClient(app) as client:
            yield System(client, store, llm, tmp_path)
    finally:
        store.client.close()


def payload(response: Response, status: int = 200) -> Any:
    """Fail at the HTTP call if its status differs from the contract."""
    assert response.status_code == status, response.text
    return response.json()


def add_memory(client: TestClient, content: str, **fields: Any) -> dict[str, Any]:
    """Create a memory through its public API."""
    return payload(client.post(f"{API}/memories", json={"content": content, **fields}), 201)


def chat(client: TestClient, message: str, **fields: Any) -> dict[str, Any]:
    """Submit a direct dialog turn."""
    return payload(client.post(f"{API}/chat", json={"message": message, "use_react": False, **fields}))


def test_sessions_reinforce_visible_context_and_delete_owned_memory(system: System) -> None:
    """Switch sessions over JSON and SSE, and verify the durable effects of deletion."""
    api, llm, store = system.client, system.llm, system.store
    shared = add_memory(api, "Python shared course")
    first = chat(api, "Python private project atlas")
    owner = first["conversation_id"]
    [private_id] = first["written_memory_ids"]
    assert not first["deduplicated"], "A private turn must persist its own memory."
    other = payload(api.post(f"{API}/conversations", json={"title": "Second session"}), 201)["id"]
    second_private = add_memory(api, "Python private project beacon", conversation_id=other)
    assert owner != other

    # Set an old recall timestamp so the test checks an actual durable reinforcement.
    store.update_metadata(private_id, last_recalled=OLD)
    before = store.get(private_id)
    question = "Python private project follow-up"
    response = api.post(f"{API}/chat/stream", json={
        "conversation_id": owner, "message": question, "use_react": False, "async_write": True,
    })
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["X-Conversation-ID"] == owner
    frames = []
    for block in response.text.strip().split("\n\n"):
        event, line = block.splitlines()
        frame = json.loads(line.removeprefix("data: "))
        assert event == f"event: {frame['type']}"
        assert frame["conversation_id"] == owner
        frames.append(frame)
    assert [frame["type"] for frame in frames] == [
        "retrieval", "reasoning", "token", "token", "memory_written", "done",
    ]
    assert {hit["id"] for hit in frames[0]["memories"]} == {private_id, shared["id"]}
    assert "".join(frame["content"] for frame in frames[2:4]) == frames[-1]["response"] == EXPECTED_REPLY
    assert frames[-1]["tokens_used"] == 8
    assert frames[-2]["written_ids"]
    recalled = store.get(private_id)
    assert recalled.recall_count == before.recall_count + 1
    assert recalled.stability > before.stability
    assert recalled.last_recalled > before.last_recalled
    assert store.get(second_private["id"]).recall_count == 0

    other_reply = chat(api, "Python beacon follow-up", conversation_id=other)
    assert {hit["id"] for hit in other_reply["retrieved_memories"]} == {second_private["id"], shared["id"]}
    for (messages, session_id), absent in zip(llm.calls[-2:], ("beacon", "atlas"), strict=True):
        assert all(absent not in message["content"] for message in messages)
        assert session_id == (owner if absent == "beacon" else other)
    persisted = SessionStore(system.root / "sessions.json")
    assert [item.content for item in persisted.get(owner).messages] == [
        "Python private project atlas", EXPECTED_REPLY, question, EXPECTED_REPLY,
    ]
    assert [item.content for item in persisted.get(other).messages] == ["Python beacon follow-up", EXPECTED_REPLY]

    owned = add_memory(api, "archive-only note", conversation_id=owner)
    payload(api.delete(f"{API}/memories/{owned['id']}"))
    pending = chat(api, "meteorology note unique to the first session", conversation_id=owner, async_write=True)
    assert pending["write_pending"] and pending["written_memory_ids"] == []
    deleted = payload(api.delete(f"{API}/conversations/{owner}", params={"delete_memories": True}))
    # The streamed follow-up can deduplicate but the separate pending topic must be cleaned as well.
    assert deleted == {"id": owner, "deleted": True, "deleted_memories": 3}
    payload(api.get(f"{API}/conversations/{owner}"), 404)
    assert SessionStore(system.root / "sessions.json").get(owner) is None
    payload(api.get(f"{API}/conversations/{other}"))
    survivors = payload(api.get(f"{API}/memories"))["items"]
    assert {item["id"] for item in survivors} == {shared["id"], second_private["id"]}
    assert {node["id"] for node in payload(api.get(f"{API}/graph"))["nodes"]} == {
        shared["id"], second_private["id"],
    }
    assert payload(api.get(f"{API}/health"))["bm25"]["num_documents"] == 2


def test_contradiction_and_repeat_keep_identity_and_one_recall(system: System) -> None:
    """Distinguish a reversed preference from a duplicate and preserve the contradiction edge."""
    api = system.client
    positive = chat(api, "我喜欢 Python")
    [old_id] = positive["written_memory_ids"]
    owner = positive["conversation_id"]
    reverse = chat(api, "我不喜欢 Python", conversation_id=owner)
    [new_id] = reverse["written_memory_ids"]
    assert new_id != old_id and reverse["contradictions"] == [old_id] and not reverse["deduplicated"]

    duplicate = chat(api, "我不喜欢 Python", conversation_id=owner)
    assert duplicate["deduplicated"] and duplicate["written_memory_ids"] == [new_id]
    assert duplicate["contradictions"] == [old_id]
    memories = {item["id"]: item for item in payload(api.get(f"{API}/memories"))["items"]}
    assert set(memories) == {old_id, new_id}
    assert memories[new_id]["recall_count"] == 1
    payload(api.post(f"{API}/graph/rebuild"))
    assert (new_id, old_id, "contradicts") in {
        (edge["source"], edge["target"], edge["relation"]) for edge in payload(api.get(f"{API}/graph"))["edges"]
    }


def test_memory_crud_pagination_reserved_tags_archive_and_search(system: System) -> None:
    """Verify collection filters, ownership tags, edited indexing, and archive round trips."""
    api = system.client
    owner = payload(api.post(f"{API}/conversations"), 201)["id"]
    error = payload(api.post(f"{API}/memories", json={"content": "forged", "tags": [f"conv:{owner}"]}), 422)
    assert error["error"]["code"] == "reserved_tag"
    first = add_memory(api, "Python notebook", tags=["research"], importance=9, conversation_id=owner)
    second = add_memory(api, "Python exercise", tags=["practice"], importance=4)
    mid = first["id"]

    for offset, expected in [(0, first), (1, second)]:
        page = payload(api.get(f"{API}/memories", params={
            "search": "PYTHON", "min_importance": 4, "sort_by": "importance", "limit": 1, "offset": offset,
        }))
        assert (page["total"], page["offset"], page["limit"]) == (2, offset, 1)
        assert [item["id"] for item in page["items"]] == [expected["id"]]
    assert payload(api.get(f"{API}/memories", params={"tag": "research"}))["items"][0]["id"] == mid
    rejected = payload(api.patch(f"{API}/memories/{mid}", json={"tags": ["conv:forged"]}), 422)
    assert rejected["error"]["code"] == "reserved_tag"
    updated = payload(api.patch(f"{API}/memories/{mid}", json={
        "content": "quartz replacement", "tags": [], "layer": "semantic",
    }))
    assert (updated["id"], updated["layer"], updated["tags"], updated["importance"]) == (
        mid, "semantic", [f"conv:{owner}"], 9,
    )

    def lexical_hits(query: str) -> list[str]:
        """Get only positive BM25 matches from the diagnostic search."""
        results = payload(api.post(f"{API}/retrieval/search", json={
            "query": query, "weights": {"alpha": 0, "beta": 0, "gamma": 0, "delta": 0, "epsilon": 1},
        }))["results"]
        return [item["id"] for item in results if item["bm25"] > 0]

    assert lexical_hits("notebook") == []
    assert lexical_hits("quartz") == [mid]
    assert payload(api.delete(f"{API}/memories/{mid}")) == {"id": mid, "hard": False}
    [archived] = payload(api.get(f"{API}/memories", params={"layer": "archived"}))["items"]
    assert (archived["id"], archived["status"], archived["layer"]) == (mid, "archived", "semantic")
    assert lexical_hits("quartz") == []
    restored = payload(api.post(f"{API}/memories/{mid}/restore"))
    assert (restored["id"], restored["status"], restored["layer"], restored["tags"]) == (
        mid, "active", "semantic", [f"conv:{owner}"],
    )
    assert lexical_hits("quartz") == [mid]
    assert payload(api.delete(f"{API}/memories/{mid}", params={"hard": True})) == {"id": mid, "hard": True}
    payload(api.post(f"{API}/memories/{mid}/restore"), 404)
    assert lexical_hits("quartz") == []
    assert payload(api.get(f"{API}/memories"))["total"] == 1


def test_distillation_indexes_summary_and_archive_scan_only_ages_sources(system: System) -> None:
    """Drive a real clustered distillation, verify source edges, and retrieve its summary."""
    api = system.client
    owner = payload(api.post(f"{API}/conversations"), 201)["id"]
    sources = {add_memory(api, content, conversation_id=owner)["id"]
               for content in ("Python lecture notes", "Python lab exercise")}
    for mid in sources:
        system.store.update_metadata(mid, timestamp=OLD, last_recalled=OLD)
    summary = "Python quartz study plan"
    system.llm.reply = json.dumps([{"content": summary, "tags": ["study"]}])
    options = {"min_age_days": 30, "min_cluster_size": 2}
    result = payload(api.post(f"{API}/memories/distill", json=options))
    assert (result["candidates"], result["clusters"], result["written"]) == (2, 1, 1)
    [memory] = result["memories"]
    mid = memory["id"]
    assert memory["content"] == summary and set(memory["source_ids"]) == sources
    assert set(memory["tags"]) == {"study", "distilled", f"conv:{owner}"}
    assert system.llm.calls[-1][1] == owner
    assert payload(api.post(f"{API}/memories/distill", json=options))["written"] == 0
    assert {edge["target"] for edge in payload(api.get(f"{API}/graph"))["edges"]
            if edge["source"] == mid and edge["relation"] == "elaborates"} == sources
    scan = payload(api.post(f"{API}/memories/archive-scan", json={"threshold": 0.1}))
    assert scan["archived"] == 2 and set(scan["archived_ids"]) == sources
    [hit] = payload(api.post(f"{API}/retrieval/search", json={"query": "quartz"}))["results"]
    assert (hit["id"], hit["layer"], hit["content"]) == (mid, "semantic", summary)


def test_custom_retrieval_ablation_is_request_scoped(system: System) -> None:
    """Check weight normalization, score wiring, and unchanged live retrieval settings."""
    api = system.client
    memory = add_memory(api, "Python quartz notes")
    endpoint = f"{API}/retrieval/search"
    query = {"query": "Python quartz"}
    baseline = payload(api.get(f"{API}/config/retrieval"))
    default = payload(api.post(endpoint, json=query))
    settings = {"alpha": 3, "beta": 0, "gamma": 0, "delta": 0, "epsilon": 1}

    def run(disabled: str) -> dict[str, Any]:
        """Run opposing requests through the same live app."""
        return payload(api.post(endpoint, json={**query, "weights": settings, "disable_signals": [disabled]}))

    with ThreadPoolExecutor(max_workers=2) as pool:
        semantic, lexical = pool.map(run, ["bm25", "semantic"])
    for result, signal, weight in [(semantic, "sim", "alpha"), (lexical, "bm25", "epsilon")]:
        assert result["effective_weights"] == {key: float(key == weight) for key in settings}
        [hit] = result["results"]
        assert hit["id"] == memory["id"] and hit[signal] > 0
        assert hit["score"] == pytest.approx(hit[signal])
    assert payload(api.get(f"{API}/config/retrieval")) == baseline
    regular = payload(api.post(endpoint, json=query))
    assert regular["effective_weights"] == default["effective_weights"]
    assert [hit["id"] for hit in regular["results"]] == [hit["id"] for hit in default["results"]]
    invalid = payload(api.post(endpoint, json={
        **query, "weights": settings, "disable_signals": ["semantic", "bm25"],
    }), 422)
    assert invalid["error"]["code"] == "empty_effective_weights"


def test_graph_two_hop_activation_survives_rebuild(system: System) -> None:
    """Create a real similarity chain and check hop limits, decay, and persisted reconstruction."""
    api = system.client
    first, bridge, last = (add_memory(api, item)["id"] for item in ("chain-alpha", "chain-bridge", "chain-omega"))
    request = {"seed_ids": [first], "decay": 0.5}
    one = payload(api.post(f"{API}/graph/activate", json={**request, "max_hops": 1}))
    two = payload(api.post(f"{API}/graph/activate", json={**request, "max_hops": 2}))
    assert one["min_hops"] == {first: 0, bridge: 1}
    assert two["min_hops"] == {first: 0, bridge: 1, last: 2}
    assert 0 < two["activations"][last] < two["activations"][bridge] < 1

    assert payload(api.post(f"{API}/graph/rebuild"))["nodes"] == 3
    assert payload(api.post(f"{API}/graph/activate", json={**request, "max_hops": 2})) == two
    snapshot = json.loads((system.root / "memory_graph.json").read_text(encoding="utf-8"))
    assert {frozenset((edge["source"], edge["target"])) for edge in snapshot["edges"]} == {
        frozenset((first, bridge)), frozenset((bridge, last)),
    }


def test_forgetting_curves_and_config_validation(system: System) -> None:
    """Check runtime settings, rejected updates, and temporary simulation parameters."""
    api = system.client
    endpoint = f"{API}/config/retrieval"
    old = payload(api.get(endpoint))
    yaml_path = ROOT / "config" / "memory.yaml"
    yaml_before = yaml_path.read_bytes()
    for patch in [
        {"forgetting": {"tau_days": 0}},
        {"weights": {"alpha": -1}},
        {"weights": dict.fromkeys(old["weights"], 0), "forgetting": {"tau_days": 12}},
    ]:
        payload(api.patch(endpoint, json=patch), 422)
        assert payload(api.get(endpoint)) == old
    updated = payload(api.patch(endpoint, json={
        "forgetting": {"tau_days": 10, "recall_boost_factor": 0.5, "archive_threshold": 0.2},
        "weights": {"alpha": 3},
    }))
    assert sum(updated["weights"].values()) == pytest.approx(1)
    assert updated["weights"]["alpha"] > old["weights"]["alpha"]

    simulation = f"{API}/forgetting/simulate"
    curve = payload(api.get(simulation, params={"days": 10, "recall_counts": "0,2"}))
    plain, recalled = curve["curves"]
    assert (plain["recall_count"], recalled["recall_count"]) == (0, 2)
    for sequence in (plain, recalled):
        assert [point["day"] for point in sequence["points"]] == list(range(11))
        values = [point["retrievability"] for point in sequence["points"]]
        assert values[0] == 1 and all(left > right for left, right in zip(values, values[1:]))
    assert plain["points"][-1]["retrievability"] == pytest.approx(math.exp(-1))
    assert recalled["stability"] > plain["stability"]
    assert recalled["points"][-1]["retrievability"] > plain["points"][-1]["retrievability"]
    assert payload(api.get(simulation, params={"tau_days": 25}))["tau_days"] == 25
    for params in [{"recall_counts": "-1,2"}, {"recall_counts": "bad"}, {"archive_threshold": 1.1}]:
        payload(api.get(simulation, params=params), 422)
    assert payload(api.get(endpoint)) == updated
    assert yaml_path.read_bytes() == yaml_before


def test_benchmark_datasets_keep_live_store_graph_index_and_reports_isolated(system: System) -> None:
    """Run both real datasets and verify independent reports and untouched live state."""
    api = system.client
    conv = chat(api, "Python persistent evaluation seed")["conversation_id"]
    add_memory(api, "Python quartz persistent memory")
    memories = payload(api.get(f"{API}/memories"))
    graph = payload(api.get(f"{API}/graph"))
    config = payload(api.get(f"{API}/config/retrieval"))
    bm25 = payload(api.get(f"{API}/health"))["bm25"]
    history = payload(api.get(f"{API}/conversations/{conv}"))
    before = {entry.id: entry.to_dict() for entry in system.store.get_all_active()}
    graph_file = system.root / "memory_graph.json"
    graph_bytes = graph_file.read_bytes()
    report_url = f"{API}/evaluation/reports"
    assert payload(api.get(report_url)) == {"reports": []}
    methods = {"ablation_full", "ablation_no_semantic", "ablation_no_recency", "ablation_no_importance",
               "ablation_no_graph", "ablation_no_bm25"}
    expectations = {
        "builtin": (8, methods | {"ablation_only_semantic"}),
        "chinese_longmem": (72, methods | {"baseline_vector_only", "baseline_bm25_only"}),
    }
    expected_reports = {}
    for dataset, (queries, expected_methods) in expectations.items():
        report = payload(api.post(f"{API}/evaluation/run", json={"dataset": dataset, "ablation": True}))
        assert report["dataset"] == report["summary"]["dataset"] == dataset
        assert report["summary"]["ablation_count"] == len(report["ablations"]) == len(expected_methods)
        assert {item["method_name"] for item in report["ablations"]} == expected_methods
        for metrics in [report["metrics"], *report["ablations"]]:
            assert metrics["total_queries"] == metrics["num_queries"] == queries
            assert 0 <= metrics["recall_at_1"] <= metrics["recall_at_5"] <= metrics["recall_at_10"] <= 1
            assert 0 <= metrics["mrr"] <= 1 and 0 <= metrics["ndcg_at_5"] <= 1
        if dataset == "chinese_longmem":
            assert set(report["category_breakdown"]) == {
                "semantic", "temporal", "importance", "multi_hop_graph", "lexical_proper_noun",
            }
            assert sum(row["num_queries"] for row in report["category_breakdown"].values()) == queries
        name = f"{report['id']}.json"
        expected_reports[name] = report
        assert json.loads((system.root / "reports" / name).read_text(encoding="utf-8")) == report

        assert {entry.id: entry.to_dict() for entry in system.store.get_all_active()} == before
        assert graph_file.read_bytes() == graph_bytes
        assert payload(api.get(f"{API}/config/retrieval")) == config
        assert payload(api.get(f"{API}/health"))["bm25"] == bm25
        assert payload(api.get(f"{API}/conversations/{conv}")) == history
        assert {item["id"] for item in payload(api.get(f"{API}/memories"))["items"]} == {
            item["id"] for item in memories["items"]
        }
        assert payload(api.get(f"{API}/graph"))["edges"] == graph["edges"]
    reports = payload(api.get(report_url))["reports"]
    assert len(reports) == 2
    assert {item["name"]: item["data"] for item in reports} == expected_reports
    assert all(item["status"] == "ok" and item["summary"] == item["data"]["summary"] for item in reports)


def test_backup_streamlit_frontend_compiles(tmp_path: Path) -> None:
    """Compile the Streamlit fallback without writing a cache into the project."""
    compiled = tmp_path / "streamlit.pyc"
    py_compile.compile(str(ROOT / "frontend" / "app.py"), cfile=str(compiled), doraise=True)
    assert compiled.stat().st_size > 0


def test_demo_help_lists_launch_modes_and_controls() -> None:
    """Expose all three launch paths and diagnostic controls without initializing services."""
    run = subprocess.run([sys.executable, "-B", str(LAUNCHER), "--help"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
    assert run.returncode == 0, run.stderr
    for option in ("web", "api", "streamlit", "--check-only", "--no-browser", "--api-port", "--web-port"):
        assert option in run.stdout


def test_demo_check_only_moves_past_occupied_ports_and_redacts_configuration(tmp_path: Path) -> None:
    """Probe real occupied ports without using project credentials or starting services."""
    fake_key = "fixture-secret-never-print-this"
    launcher = tmp_path / "tools" / LAUNCHER.name
    launcher.parent.mkdir()
    shutil.copyfile(LAUNCHER, launcher)
    config = tmp_path / "config"
    config.mkdir()
    (config / "llm.yaml").write_text(
        "active: fixture\nproviders:\n  fixture:\n    base_url: https://fixture.invalid/v1\n"
        "    model: demo\n    api_key_env: DEMO_E2E_FIXTURE_KEY\n", encoding="utf-8",
    )
    (config / "memory.yaml").write_text("retrieval: {weights: {alpha: 1}}\nforgetting: {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text(f"DEMO_E2E_FIXTURE_KEY={fake_key}\n", encoding="utf-8")
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    child_env.pop("DEMO_E2E_FIXTURE_KEY", None)
    with socket.socket() as api_socket, socket.socket() as web_socket:
        api_socket.bind(("127.0.0.1", 0))
        web_socket.bind(("127.0.0.1", 0))
        api_port, web_port = api_socket.getsockname()[1], web_socket.getsockname()[1]
        run = subprocess.run([
            sys.executable, "-B", str(launcher), "--mode", "web", "--check-only", "--no-browser",
            "--api-port", str(api_port), "--web-port", str(web_port),
        ], cwd=tmp_path, env=child_env, capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
    combined = run.stdout + run.stderr
    assert fake_key not in combined
    assert run.returncode == 0, combined
    matched = dict(re.findall(r"(?m)^(API|Web) http://127\.0\.0\.1:(\d+)", combined))
    assert set(matched) == {"API", "Web"}
    assert int(matched["API"]) > api_port and int(matched["Web"]) > web_port
    assert matched["API"] != matched["Web"]
    assert "已配置当前 LLM 供应商的 API 密钥" in combined
    assert "体检结果 存在待处理项" in combined


SECRET_PATTERNS = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "provider token": re.compile(
        r"\b(?:sk-(?:proj-|ant-api\d+-|[a-z]{2}-)?[A-Za-z0-9_-]{20,}|"
        r"gh[pousr]_[A-Za-z0-9_]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{25,}|"
        r"(?:AKIA|ASIA)[A-Z0-9]{16})\b"
    ),
    "literal credential": re.compile(
        r"""(?ix) (?:^|[\s{,]) ["']? (?:[\w-]+[_-])?
        (?:api[_-]?key|access[_-]?token|client[_-]?secret|secret[_-]?key|password)
        ["']? \s* [=:] \s* ["']? ([A-Za-z0-9_.+/=-]{20,}) (?:["'\s,\x23]|$)"""
    ),
}


def test_tracked_source_does_not_contain_hardcoded_credentials() -> None:
    """Scan Git-tracked text and report file locations and pattern types only."""
    tracked = subprocess.run(["git", "ls-files", "-z", "--cached"], cwd=ROOT,
                             capture_output=True, check=True, timeout=15).stdout
    findings = []
    text_files = 0
    for name in sorted(set(tracked.decode("utf-8").split("\0")) - {""}):
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            continue
        content = path.read_bytes()
        if b"\0" in content:
            continue
        text_files += 1
        for number, line in enumerate(content.decode("utf-8", errors="replace").splitlines(), start=1):
            for label, pattern in SECRET_PATTERNS.items():
                match = pattern.search(line)
                if match and (label != "literal credential" or not match[1].casefold().startswith(
                    ("replace", "placeholder", "your", "example", "fixture", "test", "dummy", "fake")
                )):
                    findings.append(f"{name}:{number} [{label}]")
    assert text_files > 0
    assert not findings, "Possible credentials in tracked files:\n" + "\n".join(findings)
