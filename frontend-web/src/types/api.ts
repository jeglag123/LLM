// 与 src/api/schemas.py 对齐的类型定义
export type Layer = "episodic" | "semantic";
export type FilterLayer = "all" | "episodic" | "semantic" | "archived";
export type SortField = "timestamp" | "importance" | "retrievability" | "recall_count";
export type Signal = "semantic" | "recency" | "importance" | "graph_activation" | "bm25";
export type EdgeRelation = "related" | "elaborates" | "contradicts" | "causes";
export type Dataset = "builtin" | "extended" | "chinese_longmem" | "locomo_subset" | "locomo_official";

export interface Health {
  status: "ok";
  provider: string;
  model: string;
  counts: Record<string, number>;
  graph: Record<string, unknown>;
  bm25: Record<string, unknown>;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}
export interface Message {
  role: "user" | "assistant";
  content: string;
  timestamp: string;
}
export interface ConversationDetail extends ConversationSummary {
  messages: Message[];
}
export interface ConversationDeleted {
  id: string;
  deleted: boolean;
  deleted_memories: number;
}

export interface ToolCall {
  step: number;
  action: string;
  input: string;
  result: string;
}

export interface Hit {
  id: string;
  content: string;
  layer: Layer;
  score: number;
  sim: number;
  recency: number;
  imp: number;
  act: number;
  bm25: number;
  graph_hops: number;
  days_since_recall: number;
  retrievability: number;
}

export interface ChatRequest {
  message: string;
  conversation_id?: string;
  use_react?: boolean | null;
  async_write?: boolean;
}

export interface MemoryView {
  id: string;
  content: string;
  layer: Layer;
  status: string;
  timestamp: string;
  last_recalled: string;
  importance: number;
  tags: string[];
  keywords: string[];
  stability: number;
  recall_count: number;
  retrievability: number;
  days_since_recall: number;
}
export interface MemoryPage {
  items: MemoryView[];
  total: number;
  limit: number;
  offset: number;
}
export interface MemoryQuery {
  layer: FilterLayer;
  search?: string;
  tag?: string;
  min_importance?: number;
  sort_by: SortField;
  limit: number;
  offset: number;
}
export type GroupMatchType = "exact" | "similar" | "single";
export interface MemoryGroup {
  group_id: string;
  match_type: GroupMatchType;
  representative: MemoryView;
  members: MemoryView[];
  count: number;
  max_similarity: number;
}
export interface MemoryGroupPage {
  groups: MemoryGroup[];
  total_groups: number;
  total_memories: number;
  limit: number;
  offset: number;
  threshold: number;
}
export interface MemoryGroupQuery {
  layer?: FilterLayer;
  q?: string;
  tag?: string;
  min_importance?: number;
  sort?: SortField;
  threshold?: number;
  limit?: number;
  offset?: number;
}
export interface CompareRequest {
  message: string;
  conversation_id?: string;
  top_k?: number;
}
export interface CompareBaseline {
  reply: string;
  tokens_used: number;
  latency_ms: number;
  model: string;
}
export interface CompareEnhanced {
  reply: string;
  tokens_used: number;
  latency_ms: number;
  model: string;
  retrieved_memories: Hit[];
}
export interface CompareResponse {
  message: string;
  baseline: CompareBaseline;
  memory_enhanced: CompareEnhanced;
}
export interface DemoPresetSummary {
  id: string;
  name: string;
  description: string;
  memory_count: number;
  edge_count: number;
  recommended_queries: string[];
}
export interface DemoPresetsResponse {
  presets: DemoPresetSummary[];
}
export type LoadPresetMode = "replace" | "append";
export interface LoadPresetRequest {
  preset_id?: string;
  mode?: LoadPresetMode;
}
export interface LoadPresetResponse {
  preset_id: string;
  mode: LoadPresetMode;
  loaded_memories: number;
  loaded_edges: number;
  recommended_queries: string[];
}
export interface DemoResetResponse {
  cleared_memories: number;
  cleared_conversations: number;
}
export interface MemoryCreate {
  content: string;
  importance?: number;
  tags?: string[];
  layer?: Layer;
}
export interface MemoryPatch {
  content?: string;
  importance?: number;
  tags?: string[];
  layer?: Layer;
}
export interface ArchiveResult {
  scanned: number;
  archived: number;
  archived_ids: string[];
  threshold: number;
}
export interface DistillResult {
  candidates: number;
  clusters: number;
  written: number;
  memories: { id: string; content: string; tags: string[]; source_ids: string[] }[];
}

export interface Weights {
  alpha: number;
  beta: number;
  gamma: number;
  delta: number;
  epsilon: number;
}
export interface RetrievalRequest {
  query: string;
  top_k?: number;
  final_k?: number;
  weights?: Weights;
  disable_signals?: Signal[];
}
export interface RetrievalResponse {
  results: Hit[];
  effective_weights: Record<string, number>;
}
export interface ForgettingConfig {
  tau_days: number;
  recall_boost_factor: number;
  archive_threshold: number;
}
export interface WeightPatch {
  alpha?: number;
  beta?: number;
  gamma?: number;
  delta?: number;
  epsilon?: number;
}
export interface ForgettingPatch {
  tau_days?: number;
  recall_boost_factor?: number;
  archive_threshold?: number;
}
export interface ConfigPatch {
  weights?: WeightPatch;
  forgetting?: ForgettingPatch;
}
export interface RetrievalConfig {
  weights: Record<string, number>;
  enabled_signals: Signal[];
  forgetting: ForgettingConfig;
}

// ---- 记忆图谱 ----
export interface GraphEdge {
  source: string;
  target: string;
  relation: EdgeRelation | string;
  weight: number;
}
export interface GraphStatistics {
  node_count?: number;
  edge_count?: number;
  avg_degree?: number;
  density?: number;
  is_dag?: boolean;
  [key: string]: unknown;
}
export interface GraphView {
  nodes: MemoryView[];
  edges: GraphEdge[];
  statistics: GraphStatistics;
}
export interface ActivationRequest {
  seed_ids: string[];
  max_hops?: number;
  decay?: number;
}
export interface ActivationResult {
  seed_ids: string[];
  activations: Record<string, number>;
  min_hops: Record<string, number>;
}
export interface RebuildResult {
  nodes: number;
}

// ---- 遗忘曲线仿真 ----
export interface CurvePoint {
  day: number;
  retrievability: number;
}
export interface RecallCurve {
  recall_count: number;
  stability: number;
  points: CurvePoint[];
}
export interface Simulation extends ForgettingConfig {
  days: number;
  curves: RecallCurve[];
}
export interface SimulationParams {
  tau_days?: number;
  recall_boost_factor?: number;
  archive_threshold?: number;
  days?: number;
  recall_counts?: string;
}

// ---- 评测与消融报告 ----
export interface CategoryMetric {
  num_queries?: number;
  recall_at_1?: number;
  recall_at_5?: number;
  recall_at_10?: number;
  mrr?: number;
  ndcg_at_5?: number;
  ndcg_at_10?: number;
  avg_latency_ms?: number;
  [key: string]: unknown;
}
export interface EvalMetrics {
  dataset_name?: string;
  method_name?: string;
  recall_at_1?: number;
  recall_at_5?: number;
  recall_at_10?: number;
  mrr?: number;
  ndcg_at_5?: number;
  ndcg_at_10?: number;
  token_efficiency?: number;
  avg_latency_ms?: number;
  total_queries?: number;
  num_queries?: number;
  timestamp?: string;
  category_breakdown?: Record<string, CategoryMetric>;
  [key: string]: unknown;
}
export interface EvaluationSummary {
  dataset?: string;
  num_queries?: number;
  ablation_count?: number;
  best_method?: string;
  best_mrr?: number;
  best_recall_at_1?: number;
  categories?: string[];
  full_vs_vector_mrr_delta?: number;
  full_vs_vector_r1_delta?: number;
  full_vs_bm25_mrr_delta?: number;
  full_vs_bm25_r1_delta?: number;
  [key: string]: unknown;
}
export interface EvaluationRequest {
  dataset: Dataset;
  ablation?: boolean;
}
export interface EvaluationResult {
  id: string;
  dataset: Dataset;
  metrics: EvalMetrics;
  ablations: EvalMetrics[];
  category_breakdown?: Record<string, CategoryMetric>;
  summary?: EvaluationSummary;
  timestamp?: string;
}
export interface EvaluationReport {
  name: string;
  status: "ok" | "invalid";
  data?: unknown;
  summary?: EvaluationSummary | null;
}
export interface EvaluationReports {
  reports: EvaluationReport[];
}

export type EvolutionStageKey =
  | "pre_calibration"
  | "stage1_cosine_gate"
  | "stage2_bm25_saturation";

export interface EvolutionStageMetric {
  stage: EvolutionStageKey;
  label: string;
  ablation_full_mrr: number;
  ablation_full_r1: number;
  ablation_full_r5: number;
  ablation_full_ndcg5: number;
  ablation_no_bm25_mrr: number;
  baseline_vector_mrr: number;
  baseline_bm25_mrr: number;
}

export interface EvolutionDataset {
  dataset: string;
  label: string;
  num_queries: number;
  stages: EvolutionStageMetric[];
}

export interface EvaluationEvolution {
  datasets: EvolutionDataset[];
}

// ---- SSE 事件 ----
export type StreamFrame =
  | { type: "retrieval"; conversation_id: string; memories: Hit[] }
  | { type: "reasoning" | "token"; conversation_id: string; content: string }
  | { type: "trace"; conversation_id: string; reasoning_trace: string; tool_calls: ToolCall[] }
  | { type: "memory_written"; conversation_id: string; written_ids: string[]; contradictions: string[]; deduplicated: boolean }
  | {
      type: "done";
      conversation_id: string;
      response: string;
      tokens_used: number;
      latency_ms: number;
      tool_calls: ToolCall[];
      reasoning_trace: string;
    }
  | { type: "error"; conversation_id: string; error: { code: string; message: string } };
