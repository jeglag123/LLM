"""Application-owned state and isolated local evaluation."""

from __future__ import annotations

import asyncio
import copy
import gc
import json
import math
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import overload
from uuid import uuid4

import numpy as np
from pydantic import ValidationError

from ..agent.conversation import ConversationAgent, MEMORY_CONTEXT_TEMPLATE
from ..agent.session_store import SessionStore, atomic_json
from ..evaluation.benchmark import (
    BenchmarkRunner,
    _close_store_safely,
    collect_evolution_snapshots,
)
from ..memory.graph import MemoryGraph
from ..memory.storage import MemoryEntry, MemoryStore
from ..retrieval.bm25 import BM25Scorer
from ..retrieval.hybrid import HybridRetriever, RetrievalResult
from .schemas import (
    CompareBaseline, DemoLoadResult, DemoPreset, DemoPresetSummary, DemoResetResult,
    EvaluationEvolution, EvaluationRequest, EvaluationResult, PresetMode,
)

SIGNALS = {
    "semantic": "alpha", "recency": "beta", "importance": "gamma",
    "graph_activation": "delta", "bm25": "epsilon",
}
DEFAULT_PRESETS_DIR = Path(__file__).resolve().parents[2] / "data" / "presets"


def copy_retriever(base: HybridRetriever) -> HybridRetriever:
    """Give the request its own lexical index while sharing read-only retrieval inputs."""
    retriever = copy.copy(base)
    scorer = base._bm25
    retriever._bm25 = BM25Scorer(scorer.k1, scorer.b, scorer.saturation_ratio)
    retriever._ablation_baseline = None
    return retriever


@contextmanager
def evaluation_directory() -> Iterator[Path]:
    """Retry cleanup while Windows releases Chroma's SQLite file handles."""
    temporary = TemporaryDirectory(prefix="longmem-evaluation-")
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


def _extract_report_summary(data: object) -> dict | None:
    """Derive a concise report summary from valid JSON evaluation files."""
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("summary"), dict) and data["summary"]:
        return data["summary"]
    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else data
    if "recall_at_1" not in metrics and "mrr" not in metrics:
        return None
    ablations = data.get("ablations") if isinstance(data.get("ablations"), list) else []
    breakdown = metrics.get("category_breakdown") if isinstance(metrics.get("category_breakdown"), dict) else {}
    return {
        "dataset": data.get("dataset") or metrics.get("dataset_name", ""),
        "num_queries": metrics.get("num_queries", metrics.get("total_queries", 0)),
        "ablation_count": len(ablations),
        "best_method": metrics.get("method_name", ""),
        "best_mrr": metrics.get("mrr", 0.0),
        "best_recall_at_1": metrics.get("recall_at_1", 0.0),
        "categories": sorted(breakdown.keys()),
    }


@dataclass
class _Gate:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


@dataclass
class Services:
    """Own request coordination for one application lifespan."""

    agent: ConversationAgent
    sessions: SessionStore
    eval_dir: Path
    gates: dict[str, _Gate] = field(default_factory=dict)
    evaluations: set[asyncio.Task] = field(default_factory=set)
    presets_dir: Path = DEFAULT_PRESETS_DIR
    _activity: asyncio.Condition = field(default_factory=asyncio.Condition, init=False)
    _demo_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _demo_waiting: bool = field(default=False, init=False)
    _active_writers: int = field(default=0, init=False)

    @asynccontextmanager
    async def conversation_activity(self) -> AsyncIterator[None]:
        """Allow concurrent conversation writers while a demo change is absent."""
        async with self._activity:
            await self._activity.wait_for(lambda: not self._demo_waiting)
            self._active_writers += 1
        try:
            yield
        finally:
            async with self._activity:
                self._active_writers -= 1
                self._activity.notify_all()

    @asynccontextmanager
    async def conversation(self, session_id: str) -> AsyncIterator[None]:
        """Serialize requests and deletion for one ID without blocking other sessions."""
        gate = self.gates.setdefault(session_id, _Gate())
        gate.users += 1
        try:
            async with gate.lock:
                yield
        finally:
            gate.users -= 1
            if not gate.users:
                self.gates.pop(session_id, None)

    def comparison_hits(self, message: str, conversation_id: str | None, top_k: int) -> list[RetrievalResult]:
        """Retrieve at most the requested number of visible memories without reinforcing recall."""
        agent = self.agent
        with agent.memory_lock:
            base = agent._get_retriever()
            retriever = copy_retriever(base)
            candidates = max(top_k, base.top_k * 3) if conversation_id else top_k
            hits = retriever.retrieve(message, top_k=candidates, final_k=candidates)
            if conversation_id:
                store = agent._get_store()
                hits = [
                    hit for hit in hits
                    if (entry := store.get(hit.memory_id)) is not None and agent._visible_entry(entry, conversation_id)
                ]
            return hits[:top_k]

    async def compare(self, message: str, hits: list[RetrievalResult]) -> tuple[CompareBaseline, CompareBaseline]:
        """Ask the same provider in parallel, varying only the added memory context."""
        llm = await asyncio.to_thread(self.agent._get_llm)
        system = {"role": "system", "content": "你是一个友好、专业且乐于助人的 AI 助手。"}
        user = {"role": "user", "content": message}
        enhanced = [dict(system)]
        if context := self.agent._memory_context(hits):
            enhanced.append({"role": "system", "content": MEMORY_CONTEXT_TEMPLATE.format(memory_context=context)})
        nonce = uuid4().hex

        async def ask(messages: list[dict[str, str]], session_id: str) -> CompareBaseline:
            """Call the provider and validate a nonempty response."""
            answer = await llm.chat(messages, session_id=session_id)
            if not answer.text.strip():
                raise ValueError("empty comparison response")
            return CompareBaseline(
                reply=answer.text, tokens_used=answer.total_tokens, latency_ms=answer.latency_ms, model=answer.model,
            )

        baseline, memory = await asyncio.gather(
            ask([system, user], f"compare_base_{nonce}"),
            ask([*enhanced, dict(user)], f"compare_mem_{nonce}"),
            return_exceptions=True,
        )
        if isinstance(baseline, BaseException) or isinstance(memory, BaseException):
            raise RuntimeError("chat comparison failed")
        return baseline, memory

    @staticmethod
    def _read_preset(root: Path, candidate: Path) -> DemoPreset | None:
        """Validate one regular JSON file whose ID agrees with its filename."""
        try:
            if candidate.is_symlink() or candidate.resolve().parent != root or not candidate.is_file():
                return None
            preset = DemoPreset.model_validate_json(candidate.read_bytes())
            return preset if preset.id == candidate.stem else None
        except (OSError, RuntimeError, ValidationError):
            return None

    def list_presets(self) -> list[DemoPresetSummary]:
        """Read valid preset summaries from direct children of the configured directory."""
        root = self.presets_dir.resolve()
        presets = [self._read_preset(root, path) for path in sorted(root.glob("*.json"))]
        return [
            DemoPresetSummary(
                id=preset.id, name=preset.name, description=preset.description,
                memory_count=len(preset.memories), edge_count=len(preset.edges),
                recommended_queries=preset.recommended_queries,
            )
            for preset in presets if preset is not None
        ]

    def get_preset(self, preset_id: str) -> DemoPreset | None:
        """Look up a preset without accepting a path in place of an ID."""
        root = self.presets_dir.resolve()
        return self._read_preset(root, root / f"{preset_id}.json")

    @overload
    async def apply_demo(self, preset: DemoPreset, mode: PresetMode) -> DemoLoadResult: ...

    @overload
    async def apply_demo(self) -> DemoResetResult: ...

    async def apply_demo(
        self, preset: DemoPreset | None = None, mode: PresetMode = "replace",
    ) -> DemoLoadResult | DemoResetResult:
        """Drain in-flight API turns and pending writes before applying a demo change."""
        async with self._demo_lock:
            async with self._activity:
                self._demo_waiting = True
            try:
                async with self._activity:
                    await self._activity.wait_for(lambda: not self._active_writers)

                async def drain_and_apply() -> DemoLoadResult | DemoResetResult:
                    """Keep both the write drain and storage transaction shielded."""
                    await self.agent.flush_pending_writes()
                    return await asyncio.to_thread(self._apply_demo, preset, mode)

                task = asyncio.create_task(drain_and_apply())
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise
            finally:
                async with self._activity:
                    self._demo_waiting = False
                    self._activity.notify_all()

    def _preset_entries(self, preset: DemoPreset) -> list[MemoryEntry]:
        """Batch encode and prepare all entry metadata before any destructive work."""
        if not preset.memories:
            return []
        texts = [item.content for item in preset.memories]
        embedder = self.agent._get_embedder()
        # The built-in embedder's encode(list) is its batch interface.
        encode_batch = getattr(embedder, "encode_batch", None) or embedder.encode
        vectors = np.asarray(encode_batch(texts), dtype=float)
        if (
            vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0
            or not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all()
        ):
            raise ValueError("invalid preset embeddings")

        now = datetime.now(timezone.utc)
        forgetter = self.agent._get_forgetter()
        entries = []
        for item, vector in zip(preset.memories, vectors.tolist(), strict=True):
            stability = 1 + forgetter.recall_boost_factor * item.recall_count
            if not math.isfinite(stability):
                raise ValueError("invalid preset stability")
            entries.append(MemoryEntry(
                id=item.id, content=item.content, layer=item.layer, status=item.status,
                importance=item.importance, tags=item.tags, keywords=item.keywords, embedding=vector,
                timestamp=(now - timedelta(days=item.days_ago)).isoformat(),
                last_recalled=(now - timedelta(days=item.last_recalled_days_ago)).isoformat(),
                recall_count=item.recall_count, stability=stability,
                retrievability=forgetter.compute_retrievability(item.last_recalled_days_ago, stability),
            ))
        return entries

    def _apply_demo(self, preset: DemoPreset | None, mode: PresetMode) -> DemoLoadResult | DemoResetResult:
        """Apply the validated change under the memory lock with rollback on storage failure."""
        agent = self.agent
        with agent.memory_lock:
            entries = self._preset_entries(preset) if preset is not None else []
            store, graph = agent._get_store(), agent._get_graph()
            scorer = agent._retriever._bm25 if agent._retriever is not None else None
            clearing = mode == "replace"
            with store._mutation_lock, self.sessions._lock:
                active_layers = {entry.layer for entry in entries if entry.status == "active"}
                for layer in active_layers:
                    dimension = store.collections[layer].get_model().dimension
                    if dimension is not None and dimension != len(entries[0].embedding):
                        raise ValueError("preset embeddings do not match the collection")

                snapshots = {
                    layer: collection.get(include=["documents", "metadatas", "embeddings"] if clearing else [])
                    for layer, collection in store.collections.items()
                }
                existing = {memory_id for snapshot in snapshots.values() for memory_id in snapshot["ids"]}
                reserved = existing | set(graph.G) | {entry.id for entry in entries}
                remap = {}
                for entry in entries:
                    original_id = entry.id
                    if not clearing and (entry.id in existing or entry.id in graph.G):
                        while entry.id in reserved:
                            entry.id = f"demo_{uuid4().hex}"
                        reserved.add(entry.id)
                    remap[original_id] = entry.id

                previous_graph = graph.G.copy()
                previous_sessions = self.sessions._read() if clearing else {}
                previous_working = agent._working_memory
                previous_history = agent._session_history
                working_path = agent._get_data_dir() / "working_memory.json"
                batch = store.client.get_max_batch_size()
                attempted_ids = []
                try:
                    if clearing:
                        for layer, snapshot in snapshots.items():
                            collection = store.collections[layer]
                            ids = snapshot["ids"]
                            for start in range(0, len(ids), batch):
                                collection.delete(ids=ids[start:start + batch])
                        graph.G.clear()
                        agent._save_graph()
                        agent._working_memory = []
                        agent._session_history = {}
                        atomic_json(working_path, [])
                        self.sessions._save({})
                        if scorer is not None:
                            scorer.rebuild_from_entries([])
                    for entry in entries:
                        attempted_ids.append(entry.id)
                        store.add(entry)
                        graph.add_node(entry.id, agent._graph_metadata(entry))
                    if preset is not None:
                        for edge in preset.edges:
                            graph.add_link(remap[edge.source], remap[edge.target], edge.relation, edge.weight)
                        agent._save_graph()
                        if scorer is not None:
                            scorer.sync_from_entries(store.get_all_active())
                except Exception:
                    for start in range(0, len(attempted_ids), batch):
                        batch_ids = attempted_ids[start:start + batch]
                        for collection in store.collections.values():
                            inserted = collection.get(ids=batch_ids, include=[])["ids"]
                            if inserted:
                                collection.delete(ids=inserted)
                    if clearing:
                        for layer, snapshot in snapshots.items():
                            ids = snapshot["ids"]
                            for start in range(0, len(ids), batch):
                                section = slice(start, start + batch)
                                store.collections[layer].upsert(
                                    ids=ids[section], documents=snapshot["documents"][section],
                                    metadatas=snapshot["metadatas"][section], embeddings=snapshot["embeddings"][section],
                                )
                        agent._working_memory = previous_working
                        agent._session_history = previous_history
                        atomic_json(working_path, previous_working)
                        self.sessions._save(previous_sessions)
                    graph.G = previous_graph
                    agent._save_graph()
                    if scorer is not None:
                        scorer.sync_from_entries(store.get_all_active())
                    raise
        if preset is None:
            return DemoResetResult(cleared_memories=len(existing), cleared_conversations=len(previous_sessions))
        return DemoLoadResult(
            preset_id=preset.id, mode=mode, loaded_memories=len(entries), loaded_edges=len(preset.edges),
            recommended_queries=preset.recommended_queries,
        )

    async def evaluate(self, options: EvaluationRequest) -> EvaluationResult:
        """Keep evaluation ownership and cleanup even if the request disconnects."""
        task = asyncio.create_task(asyncio.to_thread(self._evaluate, options))
        self.evaluations.add(task)

        def complete(finished: asyncio.Task) -> None:
            self.evaluations.discard(finished)
            if not finished.cancelled():
                finished.exception()

        task.add_done_callback(complete)
        return await asyncio.shield(task)

    def _evaluate(self, options: EvaluationRequest) -> EvaluationResult:
        """Use isolated Chroma, graph, index and parameters for the real benchmark."""
        agent = self.agent
        with agent.memory_lock:
            forgetting = copy.copy(agent._get_forgetter())
            embedder = agent._get_embedder()
            retrieval = HybridRetriever(agent.memory_config_path)
            if production := agent._retriever:
                for signal, weight in SIGNALS.items():
                    setattr(retrieval, weight, getattr(production, weight))
                    setattr(retrieval, f"enable_{signal}", getattr(production, f"enable_{signal}"))
                for name in ("top_k", "final_k", "graph_bfs_max_hops", "graph_decay"):
                    setattr(retrieval, name, getattr(production, name))

        class SynchronizedEmbedder:
            def encode(self, query: str | list[str]):
                """Share only embedding computation, not evaluation state."""
                with agent.memory_lock:
                    return embedder.encode(query)

        with evaluation_directory() as root:
            store = MemoryStore(str(root / "chroma"))
            try:
                retrieval.bind_components(
                    store=store,
                    embedder=SynchronizedEmbedder(),
                    graph=MemoryGraph(),
                    forgetting=forgetting,
                )
                runner = BenchmarkRunner()
                runner.output_dir = root / "reports"
                samples = runner.load_dataset(options.dataset, retriever=retrieval)
                metrics = runner.run_benchmark(
                    retrieval,
                    dataset_name=options.dataset,
                    method_name="hybrid_full",
                    samples=samples,
                    save_report=False,
                )
                groups = (
                    runner.run_ablation_study(
                        retrieval,
                        dataset_name=options.dataset,
                        samples=samples,
                        save_reports=False,
                    )
                    if options.ablation
                    else []
                )
                metrics_dict = metrics.to_dict()
                summary = BenchmarkRunner.build_summary(options.dataset, metrics, groups)
                result = EvaluationResult(
                    id=f"eval_{uuid4().hex}",
                    dataset=options.dataset,
                    metrics=metrics_dict,
                    ablations=[group.to_dict() for group in groups],
                    category_breakdown=metrics_dict.get("category_breakdown", {}),
                    summary=summary,
                    timestamp=metrics.timestamp,
                )
            finally:
                retrieval.set_ablation(disable_signals=[])
                retrieval._store = None
                _close_store_safely(store)
                store = None
                gc.collect()
        atomic_json(self.eval_dir / f"{result.id}.json", result.model_dump(mode="json"))
        return result

    def read_reports(self) -> list[dict]:
        """Read only direct regular JSON reports and the known ablation summary."""
        reports = []
        root = self.eval_dir.resolve()
        if not root.is_dir():
            return reports
        for candidate in sorted(root.iterdir(), key=lambda child: child.name):
            if candidate.suffix != ".json" and candidate.name != "ablation_comparison.md":
                continue
            if candidate.is_symlink() or not candidate.is_file() or candidate.resolve().parent != root:
                continue
            try:
                if candidate.stat().st_size > 8 * 1024 * 1024:
                    raise ValueError("report too large")
                text = candidate.read_text(encoding="utf-8")

                def reject_constant(value: str) -> None:
                    raise ValueError("invalid JSON constant")

                data = json.loads(text, parse_constant=reject_constant) if candidate.suffix == ".json" else text
                summary = _extract_report_summary(data) if candidate.suffix == ".json" else None
                reports.append({"name": candidate.name, "status": "ok", "data": data, "summary": summary})
            except (OSError, ValueError):
                reports.append({"name": candidate.name, "status": "invalid", "summary": None})
        return reports

    def read_evolution(self) -> EvaluationEvolution:
        """Read cross-stage ablation snapshots in fixed dataset and stage order without side effects."""
        return EvaluationEvolution.model_validate({"datasets": collect_evolution_snapshots(self.eval_dir)})
