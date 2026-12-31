"""HTTP endpoints for conversations, memory, retrieval, and evaluation."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter, ValidationError

from ..agent.conversation import ConversationAgent
from ..agent.session_store import Session
from ..memory.forgetting import ForgettingMechanism
from ..memory.storage import MemoryEntry
from ..retrieval.hybrid import HybridRetriever, RetrievalResult
from . import schemas as model
from .services import SIGNALS, Services, copy_retriever

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
stream_frames = TypeAdapter(model.StreamFrame)


def services(request: Request) -> Services:
    """Use the resources initialized in this application's lifespan."""
    return request.app.state.services


Context = Annotated[Services, Depends(services)]


def require_session(ctx: Services, conv_id: str) -> Session:
    """Read a conversation or return the public not-found error."""
    session = ctx.sessions.get(conv_id)
    if session is None:
        raise HTTPException(404, "conversation_not_found")
    return session


def resolve_chat(ctx: Services, data: model.ChatRequest) -> str:
    """Allocate an ID for an omitted session and reject an unknown supplied ID."""
    if data.conversation_id is None:
        return ctx.sessions.create(data.message[:80]).id
    require_session(ctx, data.conversation_id)
    return data.conversation_id


@router.get("/health", response_model=model.Health)
def health(ctx: Context) -> dict:
    """Report provider and current local diagnostics without an inference request."""
    agent = ctx.agent
    with agent.memory_lock:
        if agent._llm_client is None:
            from pathlib import Path
            import yaml

            config = yaml.safe_load(Path(agent.llm_config_path).read_text(encoding="utf-8"))
            provider = config.get("active", "huawei")
            provider_model = config.get("providers", {}).get(provider, {}).get("model", "")
        else:
            client = agent._llm_client
            provider = client.active_provider
            provider_model = client.providers.get(provider, {}).get("model", "")
        stats = agent.get_memory_stats()
        bm25 = agent._get_retriever()._bm25
        bm25.sync_from_entries(agent._get_store().get_all_active())
        working = len(agent._working_memory) + sum(
            min(item.message_count, agent.working_max_turns * 2) for item in ctx.sessions.list()
        )
        counts = {**stats["store_counts"], "working": working}
        return {"status": "ok", "provider": provider, "model": provider_model, "counts": counts,
                "graph": stats["graph_stats"], "bm25": bm25.get_stats()}


@router.get("/conversations", response_model=list[model.ConversationSummary])
def conversations(ctx: Context) -> list[dict]:
    """List conversation metadata."""
    return [session.summary() for session in ctx.sessions.list()]


@router.post("/conversations", response_model=model.ConversationSummary, status_code=201)
async def create_conversation(ctx: Context, data: model.NewConversation | None = None) -> dict:
    """Create an empty conversation with an optional title."""
    async with ctx.conversation_activity():
        return ctx.sessions.create(data.title if data and data.title else "新对话").summary()


@router.get("/conversations/{conv_id}", response_model=model.ConversationDetail)
def conversation(ctx: Context, conv_id: model.ID) -> dict:
    """Return metadata and persisted history."""
    session = require_session(ctx, conv_id)
    return {**session.summary(), "messages": session.messages}


@router.delete("/conversations/{conv_id}", response_model=model.ConversationDeleted)
async def delete_conversation(ctx: Context, conv_id: model.ID, delete_memories: bool = False) -> dict:
    """Wait for the conversation's writes before deleting its history and optional memories."""
    async with ctx.conversation_activity(), ctx.conversation(conv_id):
        await asyncio.to_thread(require_session, ctx, conv_id)
        await asyncio.shield(ctx.agent.flush_pending_writes(conv_id))
        count = await asyncio.to_thread(ctx.agent.delete_conversation_memories, conv_id) if delete_memories else 0
        await asyncio.to_thread(ctx.sessions.delete, conv_id)
    return {"id": conv_id, "deleted": True, "deleted_memories": count}


@router.post("/chat", response_model=model.ChatResponse)
async def chat(ctx: Context, data: model.ChatRequest) -> dict:
    """Persist a complete response. Pending background memory writes have no returned IDs."""
    async with ctx.conversation_activity():
        conv_id = resolve_chat(ctx, data)
        async with ctx.conversation(conv_id):
            session = await asyncio.to_thread(require_session, ctx, conv_id)
            result = await ctx.agent.turn(
                data.message, conversation_id=conv_id, use_react=data.use_react, async_write=data.async_write,
                history=[asdict(message) for message in session.messages],
            )
            if result.error:
                raise HTTPException(502, "chat_failed")
            await asyncio.to_thread(ctx.sessions.append_turn, conv_id, data.message, result.response)
    return {"conversation_id": conv_id, **asdict(result)}


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={200: {
        "description": "SSE retrieval → reasoning/token or trace/token → memory_written → done, or error.",
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
        "headers": {"X-Conversation-ID": {"schema": {"type": "string"}}},
    }},
    openapi_extra={"x-sse-events": {
        "retrieval": ["conversation_id", "memories"],
        "reasoning": ["conversation_id", "content"], "token": ["conversation_id", "content"],
        "trace": ["conversation_id", "reasoning_trace", "tool_calls"],
        "memory_written": ["conversation_id", "written_ids", "contradictions", "deduplicated"],
        "done": ["conversation_id", "response", "tokens_used", "latency_ms", "tool_calls", "reasoning_trace"],
        "error": ["conversation_id", "error"],
    }},
)
async def chat_stream(ctx: Context, data: model.ChatRequest) -> StreamingResponse:
    """Emit the terminal event only after storing the complete reply and memory result."""
    async with ctx.conversation_activity():
        conv_id = resolve_chat(ctx, data)

    async def generate() -> AsyncIterator[str]:
        """Hold the session gate while streaming and close the Agent on disconnect."""
        try:
            async with ctx.conversation_activity(), ctx.conversation(conv_id):
                session = await asyncio.to_thread(require_session, ctx, conv_id)
                async with aclosing(ctx.agent.turn_stream(
                    data.message, conversation_id=conv_id, use_react=data.use_react, async_write=data.async_write,
                    history=[asdict(message) for message in session.messages],
                )) as events:
                    async for event in events:
                        encoded = sse(conv_id, event)
                        if event["type"] == "done":
                            await asyncio.to_thread(ctx.sessions.append_turn, conv_id, data.message, event["response"])
                        yield encoded
        except Exception as error:
            logger.warning("SSE 请求失败 (%s)", type(error).__name__)
            yield sse(conv_id, {"type": "error", "error": {"code": "stream_failed", "message": "流式对话失败"}})

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "X-Conversation-ID": conv_id, "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


@router.post("/chat/compare", response_model=model.CompareResponse)
async def compare_chat(ctx: Context, data: model.CompareRequest) -> model.CompareResponse:
    """Compare the two prompts without saving a chat or updating recall metadata."""
    if data.conversation_id is not None:
        await asyncio.to_thread(require_session, ctx, data.conversation_id)
    try:
        hits = await asyncio.to_thread(ctx.comparison_hits, data.message, data.conversation_id, data.top_k)
        baseline, enhanced = await ctx.compare(data.message, hits)
    except Exception as error:
        logger.warning("对话对比失败 (%s)", type(error).__name__)
        raise HTTPException(502, "chat_failed") from None
    return model.CompareResponse(
        message=data.message, baseline=baseline,
        memory_enhanced=model.CompareEnhanced(
            **enhanced.model_dump(), retrieved_memories=[model.Hit(**hit_view(hit)) for hit in hits],
        ),
    )


def sse(conv_id: str, event: dict) -> str:
    """Encode one JSON data event and its explicit event name."""
    frame = stream_frames.validate_python({**event, "conversation_id": conv_id})
    payload = frame.model_dump_json()
    return f"event: {event['type']}\ndata: {payload}\n\n"


def memory_view(agent: ConversationAgent, entry: MemoryEntry) -> dict:
    """Derive current retention from persisted attributes and current parameters."""
    days = agent._get_forgetter().days_since(entry.last_recalled)
    return {
        "id": entry.id, "content": entry.content, "layer": entry.layer, "status": entry.status,
        "timestamp": entry.timestamp, "last_recalled": entry.last_recalled, "importance": entry.importance,
        "tags": entry.tags, "keywords": entry.keywords, "stability": entry.stability,
        "recall_count": entry.recall_count, "days_since_recall": days,
        "retrievability": agent._get_forgetter().compute_retrievability(days, entry.stability),
    }


def filtered_memories(
    agent: ConversationAgent, layer: model.FilterLayer, search: str | None, tag: str | None,
    min_importance: float | None, sort_by: model.SortField,
) -> list[tuple[MemoryEntry, dict]]:
    """Read and order the complete set of memories matching the shared list filters."""
    with agent.memory_lock:
        store = agent._get_store()
        entries = [] if layer == "archived" else store.get_all_active(None if layer == "all" else layer)
        if layer in {"all", "archived"}:
            entries.extend(store.get_archived())
        items = [
            (entry, memory_view(agent, entry)) for entry in entries
            if (not search or search.casefold() in entry.content.casefold())
            and (not tag or tag in entry.tags)
            and (min_importance is None or entry.importance >= min_importance)
        ]
        items.sort(key=lambda item: item[0].id)
        items.sort(key=lambda item: item[1][sort_by], reverse=True)
        return items


@router.get("/memories", response_model=model.MemoryPage)
def memories(
    ctx: Context, layer: model.FilterLayer = "all",
    search: Annotated[str | None, Query(max_length=8000)] = None,
    tag: Annotated[str | None, Query(max_length=80)] = None,
    min_importance: model.Importance | None = None,
    sort_by: model.SortField = "timestamp", limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict:
    """Filter by layer, content, tag and importance, then sort and page."""
    items = filtered_memories(ctx.agent, layer, search, tag, min_importance, sort_by)
    return {"items": [view for _, view in items[offset:offset + limit]],
            "total": len(items), "limit": limit, "offset": offset}


@router.get("/memories/groups", response_model=model.MemoryGroupPage)
def memory_groups(
    ctx: Context, layer: model.FilterLayer = "all",
    q: Annotated[str | None, Query(max_length=8000)] = None,
    tag: Annotated[str | None, Query(max_length=80)] = None,
    min_importance: model.Importance | None = None,
    sort: model.SortField = "timestamp",
    threshold: Annotated[float, Query(ge=0.5, le=1, allow_inf_nan=False)] = 0.85,
    limit: Annotated[int, Query(ge=1, le=200)] = 50, offset: Annotated[int, Query(ge=0)] = 0,
) -> dict:
    """Group the full filtered result and paginate groups with all their original members."""
    items = filtered_memories(ctx.agent, layer, q, tag, min_importance, sort)
    groups: list[list[tuple[MemoryEntry, dict, str]]] = []
    exact_groups: dict[str, list[tuple[MemoryEntry, dict, str]]] = {}
    for entry, view in items:
        normalized = " ".join(entry.content.split()).lower()
        group = exact_groups.get(normalized)
        if group is None:
            group = next((
                candidate for candidate in groups
                if HybridRetriever._semantic_score(candidate[0][0], entry.embedding) >= threshold
            ), None)
        if group is None:
            group = []
            groups.append(group)
        group.append((entry, view, normalized))
        exact_groups[normalized] = group

    page = []
    for group in groups[offset:offset + limit]:
        first, representative, normalized = group[0]
        match_type = "single"
        similarity = 1.0
        if len(group) > 1:
            match_type = "exact"
            if any(text != normalized for _, _, text in group[1:]):
                match_type = "similar"
                similarity = max(HybridRetriever._semantic_score(first, entry.embedding) for entry, _, _ in group[1:])
        page.append({
            "group_id": f"grp_{first.id}", "match_type": match_type, "representative": representative,
            "members": [view for _, view, _ in group], "count": len(group), "max_similarity": similarity,
        })
    return {"groups": page, "total_groups": len(groups), "total_memories": len(items),
            "limit": limit, "offset": offset, "threshold": threshold}


def validate_tags(tags: list[str]) -> None:
    """Reserve owner tags for the validated conversation field."""
    if any(tag.startswith("conv:") for tag in tags):
        raise HTTPException(422, "reserved_tag")


@router.post("/memories", response_model=model.MemoryView, status_code=201)
async def create_memory(ctx: Context, data: model.MemoryCreate) -> dict:
    """Encode and index a memory, optionally owned by an existing conversation."""
    validate_tags(data.tags)
    def save() -> dict:
        with ctx.agent.memory_lock:
            if data.conversation_id:
                require_session(ctx, data.conversation_id)
            item = ctx.agent.create_memory(**data.model_dump(exclude={"conversation_id"}),
                                           conversation_id=data.conversation_id or "")
            return memory_view(ctx.agent, item)

    if data.conversation_id:
        async with ctx.conversation(data.conversation_id):
            return await asyncio.to_thread(save)
    return await asyncio.to_thread(save)


@router.post("/memories/archive-scan", response_model=model.ArchiveResult)
def archive_scan(ctx: Context, data: model.ArchiveRequest | None = None) -> dict:
    """Archive low-retention episodic memories."""
    return ctx.agent.run_archive_scan(data.threshold if data else None)


@router.post("/memories/distill", response_model=model.DistillResult)
async def distill(ctx: Context, data: model.DistillRequest | None = None) -> dict:
    """Summarize eligible memory clusters and persist their semantic records."""
    try:
        return await ctx.agent.run_distillation(**(data or model.DistillRequest()).model_dump())
    except ValueError:
        raise HTTPException(502, "distill_failed") from None


@router.patch("/memories/{memory_id}", response_model=model.MemoryView)
def update_memory(ctx: Context, memory_id: model.ID, data: model.MemoryPatch) -> dict:
    """Apply supplied fields only, including explicit empty tags."""
    validate_tags(data.tags or [])
    with ctx.agent.memory_lock:
        entry = ctx.agent.update_memory(memory_id, **data.model_dump(exclude_unset=True))
        if entry is None:
            raise HTTPException(404, "memory_not_found")
        return memory_view(ctx.agent, entry)


@router.delete("/memories/{memory_id}", response_model=model.MemoryDeleted)
def delete_memory(ctx: Context, memory_id: model.ID, hard: bool = False) -> dict:
    """Archive by default and hard-delete only when requested."""
    if not ctx.agent.delete_memory(memory_id, hard):
        raise HTTPException(404, "memory_not_found")
    return {"id": memory_id, "hard": hard}


@router.post("/memories/{memory_id}/restore", response_model=model.MemoryView)
def restore_memory(ctx: Context, memory_id: model.ID) -> dict:
    """Restore an archived ID to its logical layer."""
    with ctx.agent.memory_lock:
        entry = ctx.agent.restore_memory(memory_id)
        if entry is None:
            raise HTTPException(404, "archived_memory_not_found")
        return memory_view(ctx.agent, entry)


def weights(retriever: HybridRetriever) -> dict[str, float]:
    """Read the current five weight attributes."""
    return {name: getattr(retriever, name) for name in SIGNALS.values()}


def hit_view(hit: RetrievalResult) -> dict:
    """Serialize a result using the same signal names as chat."""
    return {
        "id": hit.memory_id, "content": hit.content, "layer": hit.layer, "score": hit.final_score,
        "sim": hit.score_sim, "recency": hit.score_recency, "imp": hit.score_importance,
        "act": hit.score_graph_act, "bm25": hit.score_bm25, "graph_hops": hit.graph_hops,
        "days_since_recall": max(0.0, hit.days_since_recall), "retrievability": hit.retrievability,
    }


@router.post("/retrieval/search", response_model=model.RetrievalResponse)
def retrieval_search(ctx: Context, data: model.RetrievalRequest) -> dict:
    """Score with a request-owned index and scale weights across enabled signals."""
    agent = ctx.agent
    with agent.memory_lock:
        base = agent._get_retriever()
        retriever = copy_retriever(base)
        effective = data.weights.model_dump() if data.weights else weights(base)
        for signal, weight in SIGNALS.items():
            enabled = getattr(base, f"enable_{signal}") and signal not in data.disable_signals
            setattr(retriever, f"enable_{signal}", enabled)
            if not enabled:
                effective[weight] = 0.0
        try:
            effective = model.Weights(**effective).normalized()
        except ValidationError:
            raise HTTPException(422, "empty_effective_weights") from None
        for name, value in effective.items():
            setattr(retriever, name, value)
        results = retriever.retrieve(data.query, top_k=data.top_k, final_k=data.final_k)
        return {"results": [hit_view(hit) for hit in results], "effective_weights": effective}


@router.get("/graph", response_model=model.GraphView)
def graph(ctx: Context) -> dict:
    """Return actual memory nodes and stored edges."""
    agent = ctx.agent
    with agent.memory_lock:
        store = agent._get_store()
        graph = agent._get_graph()
        nodes = {entry.id: memory_view(agent, entry) for entry in store.get_all_active() + store.get_archived()}
        edges = [
            {"source": source, "target": target, "relation": edge.get("relation", graph.EDGE_RELATED),
             "weight": edge.get("weight", 1.0)}
            for source, target, edge in graph.G.edges(data=True) if source in nodes and target in nodes
        ]
        return {"nodes": list(nodes.values()), "edges": edges, "statistics": graph.get_graph_stats()}


@router.post("/graph/activate", response_model=model.ActivationResult)
def activate_graph(ctx: Context, data: model.ActivationRequest) -> dict:
    """Run read-only graph propagation using real persisted links."""
    with ctx.agent.memory_lock:
        retriever = ctx.agent._get_retriever()
        seeds = list(dict.fromkeys(data.seed_ids))
        activations, hops = ctx.agent._get_graph().bfs_activate_multi(
            dict.fromkeys(seeds, 1.0),
            max_hops=retriever.graph_bfs_max_hops if data.max_hops is None else data.max_hops,
            decay=retriever.graph_decay if data.decay is None else data.decay,
        )
        return {"seed_ids": seeds, "activations": activations, "min_hops": hops}


@router.post("/graph/rebuild", response_model=model.RebuildResult)
def rebuild_graph(ctx: Context) -> dict:
    """Rebuild the local memory graph and persist it."""
    with ctx.agent.memory_lock:
        return {"nodes": ctx.agent.rebuild_graph_from_store()}


@router.get("/demo/presets", response_model=model.DemoPresetList)
def demo_presets(ctx: Context) -> model.DemoPresetList:
    """List the available local presets."""
    return model.DemoPresetList(presets=ctx.list_presets())


@router.post("/demo/load-preset", response_model=model.DemoLoadResult)
async def load_demo_preset(ctx: Context, data: model.DemoLoadRequest | None = None) -> model.DemoLoadResult:
    """Load a validated preset and apply its selected write mode."""
    options = data or model.DemoLoadRequest()
    preset = await asyncio.to_thread(ctx.get_preset, options.preset_id)
    if preset is None:
        raise HTTPException(404, "not_found")
    return await ctx.apply_demo(preset, options.mode)


@router.post("/demo/reset", response_model=model.DemoResetResult)
async def reset_demo(ctx: Context) -> model.DemoResetResult:
    """Clear memory and conversation state after draining pending writes."""
    return await ctx.apply_demo()


def forgetting_config(mechanism: ForgettingMechanism) -> dict:
    """Serialize the current forgetting parameters."""
    return {"tau_days": mechanism.tau_days, "recall_boost_factor": mechanism.recall_boost_factor,
            "archive_threshold": mechanism.archive_threshold}


@router.get("/forgetting/simulate", response_model=model.Simulation)
def simulate(
    ctx: Context, tau_days: model.Tau | None = None, recall_boost_factor: model.Boost | None = None,
    archive_threshold: model.Unit | None = None,
    days: Annotated[int, Query(ge=0, le=3650)] = 60,
    recall_counts: Annotated[str, Query(max_length=100)] = "0,1,3,5",
) -> dict:
    """Calculate isolated retention curves with optional parameter overrides."""
    try:
        counts = list(dict.fromkeys(int(value) for value in recall_counts.split(",")))
        if len(counts) > 20 or any(count < 0 or count > 10000 for count in counts):
            raise ValueError
    except ValueError:
        raise HTTPException(422, "invalid_recall_counts") from None
    with ctx.agent.memory_lock:
        params = forgetting_config(ctx.agent._get_forgetter())
    for key, value in (("tau_days", tau_days), ("recall_boost_factor", recall_boost_factor),
                       ("archive_threshold", archive_threshold)):
        if value is not None:
            params[key] = value
    mechanism = ForgettingMechanism(**params)
    curves = []
    for count in counts:
        stability = mechanism.apply_recall_boost(1, count)
        curves.append({
            "recall_count": count, "stability": stability,
            "points": [{"day": day, "retrievability": mechanism.compute_retrievability(day, stability)}
                       for day in range(days + 1)],
        })
    return {**params, "days": days, "curves": curves}


@router.get("/config/retrieval", response_model=model.RetrievalConfig)
def retrieval_config(ctx: Context) -> dict:
    """Read the live retrieval and forgetting configuration."""
    with ctx.agent.memory_lock:
        retriever = ctx.agent._get_retriever()
        return {"weights": weights(retriever),
                "enabled_signals": [signal for signal in SIGNALS if getattr(retriever, f"enable_{signal}")],
                "forgetting": forgetting_config(ctx.agent._get_forgetter())}


@router.patch("/config/retrieval", response_model=model.RetrievalConfig)
def patch_config(ctx: Context, data: model.ConfigPatch) -> dict:
    """Apply validated in-memory configuration without editing YAML."""
    with ctx.agent.memory_lock:
        if data.weights:
            retriever = ctx.agent._get_retriever()
            proposed = {**weights(retriever), **data.weights.model_dump(exclude_none=True)}
            try:
                proposed = model.Weights(**proposed).normalized()
            except ValidationError:
                raise HTTPException(422, "empty_effective_weights") from None
            if not any(proposed[name] for signal, name in SIGNALS.items() if getattr(retriever, f"enable_{signal}")):
                raise HTTPException(422, "empty_effective_weights")
            for key, value in proposed.items():
                setattr(retriever, key, value)
        if data.forgetting:
            runtime = ctx.agent._get_forgetter()
            for key, value in data.forgetting.model_dump(exclude_none=True).items():
                setattr(runtime, key, value)
        return retrieval_config(ctx)


@router.get("/evaluation/reports", response_model=model.EvaluationReports)
def reports(ctx: Context) -> dict:
    """Read local evaluation JSON and the existing ablation summary."""
    return {"reports": ctx.read_reports()}


@router.get("/evaluation/evolution", response_model=model.EvaluationEvolution)
def evaluation_evolution(ctx: Context) -> model.EvaluationEvolution:
    """Read cross-stage retrieval calibration evolution metrics."""
    return ctx.read_evolution()


@router.post("/evaluation/run", response_model=model.EvaluationResult)
async def evaluate(ctx: Context, data: model.EvaluationRequest) -> model.EvaluationResult:
    """Run a known benchmark dataset in isolated storage."""
    try:
        return await ctx.evaluate(data)
    except Exception as error:
        logger.warning("评测失败 (%s)", type(error).__name__)
        raise HTTPException(500, "evaluation_failed") from None
