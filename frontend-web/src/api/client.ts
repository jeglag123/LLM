import type {
  ActivationRequest, ActivationResult, ArchiveResult, ChatRequest, CompareRequest, CompareResponse,
  ConfigPatch, ConversationDeleted, ConversationDetail, ConversationSummary, DemoPresetsResponse,
  DemoResetResponse, DistillResult, EvaluationEvolution, EvaluationReports, EvaluationRequest, EvaluationResult,
  GraphView, Health, LoadPresetRequest, LoadPresetResponse, MemoryCreate, MemoryGroupPage,
  MemoryGroupQuery, MemoryPage, MemoryPatch, MemoryQuery, MemoryView, RebuildResult,
  RetrievalConfig, RetrievalRequest, RetrievalResponse, Simulation, SimulationParams, StreamFrame,
} from "../types/api";

const BASE = ((import.meta.env.VITE_API_BASE as string | undefined) ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

async function parseError(res: Response): Promise<ApiError> {
  try {
    const body = await res.json();
    const e = body?.error;
    if (e) return new ApiError(res.status, e.code ?? "error", e.message ?? res.statusText);
    if (body?.detail) return new ApiError(res.status, "error", typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
  } catch {
    /* 非 JSON 响应 */
  }
  return new ApiError(res.status, "http_error", `请求失败（HTTP ${res.status}）`);
}

async function request<T>(path: string, init?: RequestInit & { json?: unknown }, signal?: AbortSignal): Promise<T> {
  const { json, ...rest } = init ?? {};
  let res: Response;
  try {
    res = await fetch(`${BASE}/api${path}`, {
      ...rest,
      signal,
      headers: { Accept: "application/json", ...(json !== undefined ? { "Content-Type": "application/json" } : {}) },
      body: json !== undefined ? JSON.stringify(json) : undefined,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "network", "无法连接后端服务，请确认 FastAPI 已在 8000 端口启动");
  }
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | undefined>): string {
  const u = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") u.set(k, String(v));
  const s = u.toString();
  return s ? `?${s}` : "";
}

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", undefined, signal),
  getConfig: (signal?: AbortSignal) => request<RetrievalConfig>("/config/retrieval", undefined, signal),
  patchConfig: (b: ConfigPatch, signal?: AbortSignal) =>
    request<RetrievalConfig>("/config/retrieval", { method: "PATCH", json: b }, signal),

  listConversations: (signal?: AbortSignal) => request<ConversationSummary[]>("/conversations", undefined, signal),
  createConversation: (title?: string) => request<ConversationSummary>("/conversations", { method: "POST", json: title ? { title } : {} }),
  getConversation: (id: string, signal?: AbortSignal) => request<ConversationDetail>(`/conversations/${encodeURIComponent(id)}`, undefined, signal),
  deleteConversation: (id: string, deleteMemories: boolean) =>
    request<ConversationDeleted>(`/conversations/${encodeURIComponent(id)}${qs({ delete_memories: String(deleteMemories) })}`, { method: "DELETE" }),

  listMemories: (q: MemoryQuery, signal?: AbortSignal) =>
    request<MemoryPage>(`/memories${qs({ ...q })}`, undefined, signal),
  listMemoryGroups: (q: MemoryGroupQuery, signal?: AbortSignal) =>
    request<MemoryGroupPage>(`/memories/groups${qs({ ...q })}`, undefined, signal),
  createMemory: (b: MemoryCreate) => request<MemoryView>("/memories", { method: "POST", json: b }),
  patchMemory: (id: string, b: MemoryPatch) => request<MemoryView>(`/memories/${encodeURIComponent(id)}`, { method: "PATCH", json: b }),
  deleteMemory: (id: string, hard: boolean) => request<{ id: string; hard: boolean }>(`/memories/${encodeURIComponent(id)}${qs({ hard: String(hard) })}`, { method: "DELETE" }),
  restoreMemory: (id: string) => request<MemoryView>(`/memories/${encodeURIComponent(id)}/restore`, { method: "POST" }),
  archiveScan: (threshold?: number) => request<ArchiveResult>("/memories/archive-scan", { method: "POST", json: threshold === undefined ? {} : { threshold } }),
  distill: (min_age_days: number, min_cluster_size: number) =>
    request<DistillResult>("/memories/distill", { method: "POST", json: { min_age_days, min_cluster_size } }),

  compareChat: (b: CompareRequest, signal?: AbortSignal) =>
    request<CompareResponse>("/chat/compare", { method: "POST", json: b }, signal),

  listDemoPresets: (signal?: AbortSignal) => request<DemoPresetsResponse>("/demo/presets", undefined, signal),
  loadDemoPreset: (b: LoadPresetRequest, signal?: AbortSignal) =>
    request<LoadPresetResponse>("/demo/load-preset", { method: "POST", json: b }, signal),
  resetDemo: (signal?: AbortSignal) => request<DemoResetResponse>("/demo/reset", { method: "POST" }, signal),

  search: (b: RetrievalRequest, signal?: AbortSignal) => request<RetrievalResponse>("/retrieval/search", { method: "POST", json: b }, signal),

  getGraph: (signal?: AbortSignal) => request<GraphView>("/graph", undefined, signal),
  activateGraph: (b: ActivationRequest, signal?: AbortSignal) =>
    request<ActivationResult>("/graph/activate", { method: "POST", json: b }, signal),
  rebuildGraph: (signal?: AbortSignal) => request<RebuildResult>("/graph/rebuild", { method: "POST" }, signal),

  simulateForgetting: (p: SimulationParams, signal?: AbortSignal) =>
    request<Simulation>(`/forgetting/simulate${qs({ ...p })}`, undefined, signal),

  getEvaluationReports: (signal?: AbortSignal) => request<EvaluationReports>("/evaluation/reports", undefined, signal),
  getEvaluationEvolution: (signal?: AbortSignal) =>
    request<EvaluationEvolution>("/evaluation/evolution", undefined, signal),
  runEvaluation: (b: EvaluationRequest, signal?: AbortSignal) =>
    request<EvaluationResult>("/evaluation/run", { method: "POST", json: b }, signal),
};

/** 通过 fetch + ReadableStream 解析 SSE，支持 AbortSignal 取消、跨分块 CRLF 规范化与意外断流检测。 */
export async function streamChat(
  body: ChatRequest,
  onFrame: (f: StreamFrame) => void,
  signal: AbortSignal,
  onConversationId?: (id: string) => void,
): Promise<string | null> {
  let res: Response;
  try {
    res = await fetch(`${BASE}/api/chat/stream`, {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "network", "无法连接后端服务，请确认 FastAPI 已在 8000 端口启动");
  }
  if (!res.ok) throw await parseError(res);
  if (!res.body) throw new ApiError(0, "no_stream", "浏览器不支持流式响应");
  const convId = res.headers.get("X-Conversation-ID");
  if (convId) onConversationId?.(convId);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let sawTerminal = false;

  const flush = (block: string) => {
    let event = "message";
    const data: string[] = [];
    for (const rawLine of block.split("\n")) {
      const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (!data.length) return;
    try {
      const parsed = JSON.parse(data.join("\n"));
      const frame = { ...parsed, type: parsed.type ?? event } as StreamFrame;
      if (frame.type === "done" || frame.type === "error") sawTerminal = true;
      onFrame(frame);
    } catch {
      /* 忽略无法解析的帧（如心跳注释） */
    }
  };

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const trailingCR = buf.endsWith("\r");
      if (trailingCR) buf = buf.slice(0, -1);
      buf = buf.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      let i: number;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        flush(buf.slice(0, i));
        buf = buf.slice(i + 2);
      }
      if (trailingCR) buf += "\r";
    }
    buf += decoder.decode();
    buf = buf.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    let i: number;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      flush(buf.slice(0, i));
      buf = buf.slice(i + 2);
    }
    if (buf.trim()) flush(buf);
  } finally {
    reader.releaseLock();
  }

  if (!sawTerminal && !signal.aborted) {
    throw new ApiError(0, "incomplete_stream", "流式响应意外中断，请点击重试");
  }
  return convId;
}
