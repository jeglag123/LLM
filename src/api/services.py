"""Application-owned state and isolated local evaluation."""

from __future__ import annotations

import asyncio
import copy
import gc
import json
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..agent.conversation import ConversationAgent
from ..agent.session_store import SessionStore, atomic_json
from ..evaluation.benchmark import BenchmarkRunner, _close_store_safely
from ..memory.graph import MemoryGraph
from ..memory.storage import MemoryStore
from ..retrieval.hybrid import HybridRetriever
from .schemas import EvaluationRequest, EvaluationResult

SIGNALS = {
    "semantic": "alpha", "recency": "beta", "importance": "gamma",
    "graph_activation": "delta", "bm25": "epsilon",
}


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
