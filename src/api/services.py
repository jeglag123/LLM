"""Application-owned state and isolated local evaluation."""

from __future__ import annotations

import asyncio
import copy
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
from ..evaluation.benchmark import BenchmarkRunner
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
        for attempt in range(10):
            try:
                temporary.cleanup()
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {32, 33} or attempt == 9:
                    raise
                time.sleep(0.05 * (attempt + 1))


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
            def encode(self, query: str):
                """Share only embedding computation, not evaluation state."""
                with agent.memory_lock:
                    return embedder.encode(query)

        with evaluation_directory() as root:
            store = MemoryStore(str(root / "chroma"))
            try:
                retrieval.bind_components(store=store, embedder=SynchronizedEmbedder(),
                                          graph=MemoryGraph(), forgetting=forgetting)
                runner = BenchmarkRunner()
                runner.output_dir = root / "reports"
                metrics = runner.run_benchmark(retrieval, dataset_name=options.dataset)
                groups = runner.run_ablation_study(retrieval, dataset_name=options.dataset) if options.ablation else []
                result = EvaluationResult(
                    id=f"eval_{uuid4().hex}", dataset=options.dataset, metrics=metrics.to_dict(),
                    ablations=[group.to_dict() for group in groups],
                )
            finally:
                close = getattr(store.client, "close", None)
                if close:
                    close()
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
                reports.append({"name": candidate.name, "status": "ok", "data": data})
            except (OSError, ValueError):
                reports.append({"name": candidate.name, "status": "invalid"})
        return reports
