// 与 src/api/schemas.py 对齐的类型定义
export type Layer = "episodic" | "semantic";
export type FilterLayer = "all" | "episodic" | "semantic" | "archived";
export type SortField = "timestamp" | "importance" | "retrievability" | "recall_count";
export type Signal = "semantic" | "recency" | "importance" | "graph_activation" | "bm25";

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
export interface RetrievalConfig {
  weights: Record<string, number>;
  enabled_signals: Signal[];
  forgetting: { tau_days: number; recall_boost_factor: number; archive_threshold: number };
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
