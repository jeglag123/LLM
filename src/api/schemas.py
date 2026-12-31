"""Typed requests and results for the LongMem HTTP service."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
ID = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")]
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[^|]+$")]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Importance = Annotated[float, Field(ge=1, le=10, allow_inf_nan=False)]
Weight = Annotated[float, Field(ge=0, allow_inf_nan=False)]
BoundedCount = Annotated[int, Field(ge=1, le=200)]
Layer = Literal["episodic", "semantic"]
FilterLayer = Literal["all", "episodic", "semantic", "archived"]
SortField = Literal["timestamp", "importance", "retrievability", "recall_count"]
Signal = Literal["semantic", "recency", "importance", "graph_activation", "bm25"]
Dataset = Literal["builtin", "extended", "chinese_longmem", "locomo_subset", "locomo_official"]
Tau = Annotated[float, Field(gt=0, le=36500, allow_inf_nan=False)]
Boost = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]


class Input(BaseModel):
    """Reject unknown input fields to surface misspelled client parameters."""
    model_config = ConfigDict(extra="forbid")


class ErrorInfo(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorInfo


class Health(BaseModel):
    status: Literal["ok"]
    provider: str
    model: str
    counts: dict[str, int]
    graph: dict[str, JsonValue]
    bm25: dict[str, JsonValue]


class NewConversation(Input):
    title: Title | None = None


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    timestamp: str


class ConversationDetail(ConversationSummary):
    messages: list[Message]


class ConversationDeleted(BaseModel):
    id: str
    deleted: bool
    deleted_memories: int


class ChatRequest(Input):
    message: Text
    conversation_id: ID | None = None
    use_react: bool | None = None
    async_write: bool = False


class ToolCall(BaseModel):
    step: int
    action: str
    input: str
    result: str


class Hit(BaseModel):
    id: str
    content: str
    layer: Layer
    score: float
    sim: Unit
    recency: Unit
    imp: Unit
    act: Unit
    bm25: Unit
    graph_hops: int
    days_since_recall: float
    retrievability: Unit


class CompareRequest(Input):
    message: Text
    conversation_id: ID | None = None
    top_k: Annotated[int, Field(ge=1, le=20)] = 5


class CompareBaseline(BaseModel):
    reply: str
    tokens_used: int
    latency_ms: float
    model: str


class CompareEnhanced(CompareBaseline):
    retrieved_memories: list[Hit]


class CompareResponse(BaseModel):
    message: str
    baseline: CompareBaseline
    memory_enhanced: CompareEnhanced


class ChatResponse(BaseModel):
    conversation_id: str
    response: str
    retrieved_memories: list[Hit]
    written_memory_ids: list[str]
    tokens_used: int
    latency_ms: float
    tool_calls: list[ToolCall]
    reasoning_trace: str
    contradictions: list[str]
    deduplicated: bool
    write_pending: bool


class StreamEvent(BaseModel):
    conversation_id: str


class StreamRetrieval(StreamEvent):
    type: Literal["retrieval"]
    memories: list[Hit]


class StreamDelta(StreamEvent):
    type: Literal["reasoning", "token"]
    content: str


class StreamTrace(StreamEvent):
    type: Literal["trace"]
    reasoning_trace: str
    tool_calls: list[ToolCall]


class StreamWrite(StreamEvent):
    type: Literal["memory_written"]
    written_ids: list[str]
    contradictions: list[str]
    deduplicated: bool


class StreamDone(StreamEvent):
    type: Literal["done"]
    response: str
    tokens_used: int
    latency_ms: float
    tool_calls: list[ToolCall]
    reasoning_trace: str


class StreamError(StreamEvent):
    type: Literal["error"]
    error: ErrorInfo


StreamFrame = Annotated[
    StreamRetrieval | StreamDelta | StreamTrace | StreamWrite | StreamDone | StreamError,
    Field(discriminator="type"),
]


class MemoryCreate(Input):
    content: Text
    importance: Importance | None = None
    tags: Annotated[list[Tag], Field(max_length=50)] = Field(default_factory=list)
    layer: Layer = "episodic"
    conversation_id: ID | None = None


class MemoryPatch(Input):
    content: Text | None = None
    importance: Importance | None = None
    tags: Annotated[list[Tag], Field(max_length=50)] | None = None
    layer: Layer | None = None

    @model_validator(mode="after")
    def reject_null_updates(self) -> MemoryPatch:
        """Treat absence as unchanged and an empty array as an explicit update."""
        if any(getattr(self, name) is None for name in self.model_fields_set):
            raise ValueError("null is not a valid update")
        return self


class MemoryView(BaseModel):
    id: str
    content: str
    layer: Layer
    status: str
    timestamp: str
    last_recalled: str
    importance: float
    tags: list[str]
    keywords: list[str]
    stability: float
    recall_count: int
    retrievability: Unit
    days_since_recall: float


class MemoryPage(BaseModel):
    items: list[MemoryView]
    total: int
    limit: int
    offset: int


class MemoryGroup(BaseModel):
    group_id: str
    match_type: Literal["single", "exact", "similar"]
    representative: MemoryView
    members: list[MemoryView]
    count: int
    max_similarity: Unit


class MemoryGroupPage(BaseModel):
    groups: list[MemoryGroup]
    total_groups: int
    total_memories: int
    limit: int
    offset: int
    threshold: Unit


PresetMode = Literal["replace", "append"]
PresetAge = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class DemoPresetMemory(Input):
    id: ID
    content: Annotated[str, StringConstraints(min_length=1)]
    layer: Layer
    status: Literal["active", "archived"]
    importance: Importance
    days_ago: PresetAge
    last_recalled_days_ago: PresetAge
    recall_count: Annotated[int, Field(ge=0)]
    tags: list[Tag]
    keywords: list[Annotated[str, StringConstraints(pattern=r"^[^|]+$")]]

    @model_validator(mode="after")
    def validate_memory(self) -> DemoPresetMemory:
        """Validate text and recall chronology while preserving the original content."""
        if not self.content.strip() or self.last_recalled_days_ago > self.days_ago:
            raise ValueError("invalid preset memory")
        return self


class DemoPresetEdge(Input):
    source: ID
    target: ID
    relation: Literal["related", "elaborates", "causes", "contradicts"]
    weight: Unit


class DemoPreset(Input):
    id: ID
    name: Title
    description: str
    recommended_queries: list[Text]
    memories: list[DemoPresetMemory]
    edges: list[DemoPresetEdge]

    @model_validator(mode="after")
    def validate_links(self) -> DemoPreset:
        """Require unique node IDs and one edge per ordered pair of preset nodes."""
        ids = {memory.id for memory in self.memories}
        pairs = {(edge.source, edge.target) for edge in self.edges}
        if len(ids) != len(self.memories) or len(pairs) != len(self.edges):
            raise ValueError("duplicate preset nodes or edges")
        if any(source not in ids or target not in ids for source, target in pairs):
            raise ValueError("invalid preset edge endpoint")
        return self


class DemoPresetSummary(BaseModel):
    id: str
    name: str
    description: str
    memory_count: int
    edge_count: int
    recommended_queries: list[str]


class DemoPresetList(BaseModel):
    presets: list[DemoPresetSummary]


class DemoLoadRequest(Input):
    preset_id: ID = "daily_demo_preset"
    mode: PresetMode = "replace"


class DemoLoadResult(BaseModel):
    preset_id: str
    mode: PresetMode
    loaded_memories: int
    loaded_edges: int
    recommended_queries: list[str]


class DemoResetResult(BaseModel):
    cleared_memories: int
    cleared_conversations: int


class MemoryDeleted(BaseModel):
    id: str
    hard: bool


class ArchiveRequest(Input):
    threshold: Unit | None = None


class ArchiveResult(BaseModel):
    scanned: int
    archived: int
    archived_ids: list[str]
    threshold: Unit


class DistillRequest(Input):
    min_age_days: Annotated[float, Field(ge=0, le=36500, allow_inf_nan=False)] = 30
    min_cluster_size: BoundedCount = 5


class DistilledMemory(BaseModel):
    id: str
    content: str
    tags: list[str]
    source_ids: list[str]


class DistillResult(BaseModel):
    candidates: int
    clusters: int
    written: int
    memories: list[DistilledMemory]


class Weights(Input):
    alpha: Weight
    beta: Weight
    gamma: Weight
    delta: Weight
    epsilon: Weight

    @model_validator(mode="after")
    def positive_total(self) -> Weights:
        """The vector needs at least one positive weight."""
        if max(self.model_dump().values()) == 0:
            raise ValueError("all weights are zero")
        return self

    def normalized(self) -> dict[str, float]:
        """Scale first to avoid overflow for large finite inputs."""
        values = self.model_dump()
        maximum = max(values.values())
        scaled = {name: value / maximum for name, value in values.items()}
        total = math.fsum(scaled.values())
        return {name: value / total for name, value in scaled.items()}


class RetrievalRequest(Input):
    query: Text
    top_k: BoundedCount | None = None
    final_k: BoundedCount | None = None
    weights: Weights | None = None
    disable_signals: Annotated[list[Signal], Field(max_length=5)] = Field(default_factory=list)


class RetrievalResponse(BaseModel):
    results: list[Hit]
    effective_weights: dict[str, float]


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    weight: float


class GraphView(BaseModel):
    nodes: list[MemoryView]
    edges: list[GraphEdge]
    statistics: dict[str, JsonValue]


class ActivationRequest(Input):
    seed_ids: Annotated[list[ID], Field(min_length=1, max_length=100)]
    max_hops: Annotated[int, Field(ge=0, le=10)] | None = None
    decay: Unit | None = None


class ActivationResult(BaseModel):
    seed_ids: list[str]
    activations: dict[str, Unit]
    min_hops: dict[str, int]


class RebuildResult(BaseModel):
    nodes: int


class ForgettingConfig(Input):
    tau_days: Tau
    recall_boost_factor: Boost
    archive_threshold: Unit


class CurvePoint(BaseModel):
    day: int
    retrievability: Unit


class RecallCurve(BaseModel):
    recall_count: int
    stability: float
    points: list[CurvePoint]


class Simulation(ForgettingConfig):
    days: int
    curves: list[RecallCurve]


class RetrievalConfig(BaseModel):
    weights: dict[str, float]
    enabled_signals: list[Signal]
    forgetting: ForgettingConfig


class WeightPatch(Input):
    alpha: Weight | None = None
    beta: Weight | None = None
    gamma: Weight | None = None
    delta: Weight | None = None
    epsilon: Weight | None = None


class ForgettingPatch(Input):
    tau_days: Tau | None = None
    recall_boost_factor: Boost | None = None
    archive_threshold: Unit | None = None


class ConfigPatch(Input):
    weights: WeightPatch | None = None
    forgetting: ForgettingPatch | None = None


class EvaluationRequest(Input):
    dataset: Dataset = "builtin"
    ablation: bool = False


class EvaluationResult(BaseModel):
    id: str
    dataset: Dataset
    metrics: dict[str, JsonValue]
    ablations: list[dict[str, JsonValue]]
    category_breakdown: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)
    summary: dict[str, JsonValue] = Field(default_factory=dict)
    timestamp: str = ""


class EvaluationReport(BaseModel):
    name: str
    status: Literal["ok", "invalid"]
    data: JsonValue = None
    summary: dict[str, JsonValue] | None = None


class EvaluationReports(BaseModel):
    reports: list[EvaluationReport]


EvolutionStageKey = Literal["pre_calibration", "stage1_cosine_gate", "stage2_bm25_saturation"]


class EvolutionStageMetric(BaseModel):
    stage: EvolutionStageKey
    label: str
    ablation_full_mrr: float
    ablation_full_r1: float
    ablation_full_r5: float
    ablation_full_ndcg5: float
    ablation_no_bm25_mrr: float
    baseline_vector_mrr: float
    baseline_bm25_mrr: float


class EvolutionDataset(BaseModel):
    dataset: str
    label: str
    num_queries: int
    stages: list[EvolutionStageMetric]


class EvaluationEvolution(BaseModel):
    datasets: list[EvolutionDataset]
