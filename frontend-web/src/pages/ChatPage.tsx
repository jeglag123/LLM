import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  ChevronDown,
  ChevronRight,
  Columns2,
  Eraser,
  Info,
  MessageSquare,
  PanelRight,
  Plus,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Trash2,
  Wrench,
} from "lucide-react";
import { ApiError, api, streamChat } from "../api/client";
import type { CompareResponse, ConversationSummary, Hit, StreamFrame, ToolCall } from "../types/api";
import { Empty, ErrorBox, HitCard, Loading, Modal, fmtTime } from "../components/ui";
import { useRefreshHealth } from "../components/AppShell";

interface ChatMsg {
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  reasoningTrace?: string;
  hits?: Hit[];
  toolCalls?: ToolCall[];
  written?: { ids: string[]; contradictions: string[]; deduplicated: boolean };
  tokens?: number;
  latency?: number;
  error?: string;
  streaming?: boolean;
}
type ReactMode = "auto" | "on" | "off";
type PageMode = "normal" | "compare";

interface CompareTurn {
  id: string;
  query: string;
  status: "loading" | "done" | "error";
  result?: CompareResponse;
  error?: string;
  is404?: boolean;
  createdAt: string;
}

function formatLatency(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "–";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

export default function ChatPage() {
  const refreshHealth = useRefreshHealth();
  const [pageMode, setPageMode] = useState<PageMode>("normal");

  // 常规对话状态
  const [convs, setConvs] = useState<ConversationSummary[] | null>(null);
  const [convError, setConvError] = useState<unknown>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [msgs, setMsgs] = useState<ChatMsg[]>([]);
  const [loadingConv, setLoadingConv] = useState(false);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<ReactMode>("auto");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [showMem, setShowMem] = useState(false);
  const [toDelete, setToDelete] = useState<ConversationSummary | null>(null);
  const [delMem, setDelMem] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [configWeights, setConfigWeights] = useState<Record<string, number> | undefined>(undefined);
  const abortRef = useRef<AbortController | null>(null);
  const openConvAbortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  // 有/无记忆同题对比状态
  const [recommendedQueries, setRecommendedQueries] = useState<string[]>([]);
  const [compareInput, setCompareInput] = useState("");
  const [compareTurns, setCompareTurns] = useState<CompareTurn[]>([]);
  const [comparing, setComparing] = useState(false);
  const compareAbortRef = useRef<AbortController | null>(null);
  const compareInputRef = useRef<HTMLTextAreaElement>(null);
  const compareBottomRef = useRef<HTMLDivElement>(null);

  const loadConvs = useCallback(async () => {
    try {
      setConvs(await api.listConversations());
      setConvError(null);
    } catch (e) {
      setConvError(e);
    }
  }, []);

  useEffect(() => {
    void loadConvs();
    const ac = new AbortController();
    api
      .getConfig(ac.signal)
      .then((cfg) => setConfigWeights(cfg.weights))
      .catch(() => undefined);
    return () => ac.abort();
  }, [loadConvs]);

  // 自动拉取推荐对比问句（若接口不可用则静默跳过）
  useEffect(() => {
    if (pageMode !== "compare") return;
    const ac = new AbortController();
    api
      .listDemoPresets(ac.signal)
      .then((res) => {
        if (ac.signal.aborted) return;
        const queries = Array.from(
          new Set(res.presets.flatMap((p) => p.recommended_queries ?? []).map((q) => q.trim()).filter(Boolean)),
        );
        setRecommendedQueries(queries);
      })
      .catch(() => {
        /* 演示预设接口不可用时静默忽略 */
      });
    return () => ac.abort();
  }, [pageMode]);

  useEffect(
    () => () => {
      abortRef.current?.abort();
      openConvAbortRef.current?.abort();
      compareAbortRef.current?.abort();
    },
    [],
  );

  useEffect(() => {
    if (pageMode === "normal") {
      bottomRef.current?.scrollIntoView({ block: "end" });
    }
  }, [msgs, pageMode]);

  useEffect(() => {
    if (pageMode === "compare") {
      compareBottomRef.current?.scrollIntoView({ block: "end" });
    }
  }, [compareTurns, pageMode]);

  const openConv = async (id: string) => {
    if (busy) return;
    openConvAbortRef.current?.abort();
    const ac = new AbortController();
    openConvAbortRef.current = ac;
    setActiveId(id);
    setSelected(null);
    setLoadingConv(true);
    try {
      const d = await api.getConversation(id, ac.signal);
      if (ac.signal.aborted) return;
      setMsgs(d.messages.map((m) => ({ role: m.role, content: m.content })));
      setNotice(null);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setMsgs([]);
      setNotice((e as Error).message);
    } finally {
      if (!ac.signal.aborted) setLoadingConv(false);
    }
  };
  const newConv = () => {
    if (busy) return;
    openConvAbortRef.current?.abort();
    setActiveId(null);
    setMsgs([]);
    setSelected(null);
    setNotice(null);
  };

  const patchAt = (idx: number, fn: (m: ChatMsg) => ChatMsg) =>
    setMsgs((prev) => prev.map((m, i) => (i === idx ? fn(m) : m)));

  const runStream = async (text: string, targetIdx: number) => {
    setBusy(true);
    setNotice(null);
    const ac = new AbortController();
    abortRef.current = ac;

    const onFrame = (f: StreamFrame) => {
      if (f.conversation_id) setActiveId((cur) => cur ?? f.conversation_id);
      switch (f.type) {
        case "retrieval":
          patchAt(targetIdx, (m) => ({ ...m, hits: f.memories }));
          break;
        case "reasoning":
          patchAt(targetIdx, (m) => ({ ...m, reasoning: (m.reasoning ?? "") + f.content }));
          break;
        case "token":
          patchAt(targetIdx, (m) => ({ ...m, content: m.content + f.content }));
          break;
        case "trace":
          patchAt(targetIdx, (m) => ({
            ...m,
            toolCalls: f.tool_calls,
            reasoningTrace: f.reasoning_trace || m.reasoningTrace,
          }));
          break;
        case "memory_written":
          patchAt(targetIdx, (m) => ({
            ...m,
            written: { ids: f.written_ids, contradictions: f.contradictions, deduplicated: f.deduplicated },
          }));
          break;
        case "done":
          patchAt(targetIdx, (m) => ({
            ...m,
            content: m.content || f.response,
            tokens: f.tokens_used,
            latency: f.latency_ms,
            toolCalls: f.tool_calls?.length ? f.tool_calls : m.toolCalls,
            reasoningTrace: f.reasoning_trace || m.reasoningTrace,
            streaming: false,
          }));
          break;
        case "error":
          patchAt(targetIdx, (m) => ({ ...m, error: f.error.message, streaming: false }));
          break;
      }
    };

    try {
      const id = await streamChat(
        { message: text, conversation_id: activeId ?? undefined, use_react: mode === "auto" ? undefined : mode === "on", async_write: false },
        onFrame,
        ac.signal,
        (headerConvId) => setActiveId((cur) => cur ?? headerConvId),
      );
      if (id) setActiveId((cur) => cur ?? id);
    } catch (e) {
      if ((e as Error).name === "AbortError") {
        patchAt(targetIdx, (m) => ({ ...m, streaming: false, error: m.content ? undefined : "已停止生成" }));
      } else {
        patchAt(targetIdx, (m) => ({ ...m, streaming: false, error: (e as Error).message }));
      }
    } finally {
      patchAt(targetIdx, (m) => ({ ...m, streaming: false }));
      setBusy(false);
      abortRef.current = null;
      void loadConvs();
      refreshHealth();
    }
  };

  const send = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    const targetIdx = msgs.length + 1;
    setMsgs((prev) => [...prev, { role: "user", content: text }, { role: "assistant", content: "", streaming: true }]);
    setSelected(targetIdx);
    await runStream(text, targetIdx);
  };

  const retryTurn = async (assistantIdx: number) => {
    if (busy || assistantIdx <= 0) return;
    const prevUser = msgs[assistantIdx - 1];
    if (!prevUser || prevUser.role !== "user") return;
    patchAt(assistantIdx, () => ({ role: "assistant", content: "", streaming: true }));
    setSelected(assistantIdx);
    await runStream(prevUser.content, assistantIdx);
  };

  const closeDeleteModal = () => {
    if (deleting) return;
    setToDelete(null);
    setDelMem(false);
  };

  const confirmDelete = async () => {
    if (!toDelete || deleting) return;
    setDeleting(true);
    try {
      const r = await api.deleteConversation(toDelete.id, delMem);
      if (toDelete.id === activeId) newConv();
      setNotice(`已删除会话${delMem ? `，同步清理 ${r.deleted_memories} 条记忆` : ""}`);
      refreshHealth();
      setToDelete(null);
      setDelMem(false);
    } catch (e) {
      setNotice((e as Error).message);
      setToDelete(null);
      setDelMem(false);
    } finally {
      setDeleting(false);
      void loadConvs();
    }
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void send();
    }
  };

  // ---- 对比模式提交与重试 ----
  const executeCompare = async (turnId: string, query: string) => {
    if (comparing) return;
    setComparing(true);
    const ac = new AbortController();
    compareAbortRef.current = ac;
    try {
      const res = await api.compareChat({ message: query }, ac.signal);
      if (ac.signal.aborted) return;
      setCompareTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, status: "done", result: res, error: undefined, is404: false } : t)),
      );
    } catch (e) {
      if ((e as Error).name === "AbortError") {
        setCompareTurns((prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, status: "error", error: "已取消本次对比请求", is404: false } : t)),
        );
      } else {
        const is404 = e instanceof ApiError && e.status === 404;
        const msg = is404
          ? "当前后端尚未启用同题对比接口（POST /api/chat/compare 返回 404），请升级或重启至 v2.0 后端后再试。"
          : (e as Error).message;
        setCompareTurns((prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, status: "error", error: msg, is404 } : t)),
        );
      }
    } finally {
      if (compareAbortRef.current === ac) {
        compareAbortRef.current = null;
        setComparing(false);
      }
    }
  };

  const submitCompare = async (overrideText?: string) => {
    const query = (overrideText ?? compareInput).trim();
    if (!query || comparing) return;
    if (overrideText === undefined) setCompareInput("");
    const turnId = `cmp-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const turn: CompareTurn = {
      id: turnId,
      query,
      status: "loading",
      createdAt: new Date().toISOString(),
    };
    setCompareTurns((prev) => [...prev, turn]);
    await executeCompare(turnId, query);
  };

  const retryCompare = async (turn: CompareTurn) => {
    if (comparing) return;
    setCompareTurns((prev) =>
      prev.map((t) => (t.id === turn.id ? { ...t, status: "loading", error: undefined, is404: false } : t)),
    );
    await executeCompare(turn.id, turn.query);
  };

  const onCompareKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void submitCompare();
    }
  };

  const activeConv = convs?.find((c) => c.id === activeId) ?? null;
  const hits = selected !== null ? msgs[selected]?.hits : undefined;

  return (
    <div className="flex h-full flex-col">
      {/* 顶部模式切换条 */}
      <div className="flex shrink-0 flex-wrap items-center gap-2 border-b border-line bg-surface px-3 py-2 sm:px-4">
        <div role="tablist" aria-label="对话工作模式" className="inline-flex overflow-hidden rounded-md border border-line bg-bg p-0.5">
          <button
            type="button"
            role="tab"
            aria-selected={pageMode === "normal"}
            onClick={() => setPageMode("normal")}
            className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[12.5px] font-medium transition-colors ${
              pageMode === "normal" ? "bg-accent-solid text-white" : "text-ink hover:bg-subtle"
            }`}
          >
            <MessageSquare size={13} aria-hidden /> 常规对话
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={pageMode === "compare"}
            onClick={() => setPageMode("compare")}
            className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[12.5px] font-medium transition-colors ${
              pageMode === "compare" ? "bg-accent-solid text-white" : "text-ink hover:bg-subtle"
            }`}
          >
            <Columns2 size={13} aria-hidden /> 有/无记忆对比
          </button>
        </div>

        {pageMode === "compare" ? (
          <div className="ml-auto flex items-center gap-2">
            {compareTurns.length > 0 && (
              <span className="hidden text-[12px] text-muted tabular-nums sm:inline">共 {compareTurns.length} 轮对比</span>
            )}
            <button
              type="button"
              className="btn !px-2.5 !py-1 text-[12px]"
              disabled={comparing || compareTurns.length === 0}
              onClick={() => setCompareTurns([])}
            >
              <Eraser size={13} aria-hidden /> 清空记录
            </button>
          </div>
        ) : (
          <span className="ml-auto hidden text-[12px] text-muted sm:inline">
            流式对话 · 自动写入长期记忆与五信号召回解释
          </span>
        )}
      </div>

      {/* 模式一：原有常规对话 */}
      {pageMode === "normal" ? (
        <div className="relative flex min-h-0 flex-1">
          {/* 会话列表 */}
          <section className="hidden w-60 shrink-0 flex-col border-r border-line bg-surface md:flex" aria-label="会话列表">
            <div className="flex items-center justify-between border-b border-line p-3">
              <h2 className="text-[13px] font-semibold">会话</h2>
              <button className="btn !px-2 !py-1" onClick={newConv} disabled={busy}>
                <Plus size={14} /> 新建
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-2">
              {convError ? (
                <ErrorBox error={convError} onRetry={loadConvs} />
              ) : !convs ? (
                <Loading />
              ) : convs.length === 0 ? (
                <Empty title="还没有会话" hint="在右侧输入第一条消息即可自动创建。" />
              ) : (
                <ul className="space-y-0.5">
                  {convs.map((c) => (
                    <li key={c.id} className={`group flex items-center rounded-md ${c.id === activeId ? "bg-accent-soft" : "hover:bg-subtle"}`}>
                      <button className="min-w-0 flex-1 px-2.5 py-2 text-left disabled:opacity-60" disabled={busy} onClick={() => void openConv(c.id)}>
                        <div className="truncate text-[13px] font-medium">{c.title}</div>
                        <div className="text-[11px] text-muted">
                          {c.message_count} 条 · {fmtTime(c.updated_at)}
                        </div>
                      </button>
                      <button
                        className="mr-1 rounded p-1 text-muted opacity-0 hover:text-danger focus:opacity-100 group-hover:opacity-100 disabled:opacity-30"
                        disabled={busy}
                        onClick={() => setToDelete(c)}
                        aria-label={`删除会话 ${c.title}`}
                      >
                        <Trash2 size={14} />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>

          {/* 主对话区 */}
          <section className="flex min-w-0 flex-1 flex-col" aria-label="对话">
            <header className="flex h-12 items-center gap-1.5 border-b border-line bg-surface px-3 sm:gap-2 sm:px-4">
              <MessageSquare size={16} className="shrink-0 text-muted md:hidden" aria-hidden />
              <select
                className="input min-w-0 flex-1 md:hidden"
                aria-label="切换会话"
                disabled={busy}
                value={activeId ?? ""}
                onChange={(e) => (e.target.value ? void openConv(e.target.value) : newConv())}
              >
                <option value="">新对话</option>
                {convs?.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.title}
                  </option>
                ))}
              </select>
              <button className="btn !p-1.5 md:hidden" onClick={newConv} disabled={busy} aria-label="新建会话" title="新建会话">
                <Plus size={14} />
              </button>
              {activeConv && (
                <button
                  className="btn btn-danger !p-1.5 md:hidden"
                  onClick={() => setToDelete(activeConv)}
                  disabled={busy}
                  aria-label={`删除当前会话 ${activeConv.title}`}
                  title="删除当前会话"
                >
                  <Trash2 size={14} />
                </button>
              )}
              <h1 className="hidden truncate text-[14px] font-semibold md:block">{activeConv?.title ?? "新对话"}</h1>
              <button className="btn ml-auto shrink-0 xl:hidden" onClick={() => setShowMem((v) => !v)} aria-pressed={showMem} aria-label="召回记忆" title="召回记忆">
                <PanelRight size={14} /> <span className="hidden sm:inline">召回记忆</span>
              </button>
            </header>

            <div className="flex-1 overflow-y-auto px-4 py-4" aria-live="polite">
              {notice && (
                <div className="mx-auto mb-3 flex max-w-3xl items-center justify-between rounded-md bg-subtle px-3 py-2 text-[12.5px] text-muted" role="status">
                  <span>{notice}</span>
                  <button className="ml-2 text-[12px] underline" onClick={() => setNotice(null)}>
                    关闭
                  </button>
                </div>
              )}
              {loadingConv ? (
                <div className="mx-auto max-w-3xl">
                  <Loading />
                </div>
              ) : msgs.length === 0 ? (
                <Empty title="开始一次长期记忆对话" hint="每轮对话都会检索相关记忆并写入新记忆。右侧会解释为什么召回这些记忆。" />
              ) : (
                <div className="mx-auto max-w-3xl space-y-4">
                  {msgs.map((m, i) => (
                    <MessageView
                      key={i}
                      m={m}
                      active={selected === i}
                      onSelect={
                        m.hits
                          ? () => {
                              setSelected(i);
                              setShowMem(true);
                            }
                          : undefined
                      }
                      onRetry={m.error && !m.streaming && !busy && i > 0 && msgs[i - 1]?.role === "user" ? () => void retryTurn(i) : undefined}
                    />
                  ))}
                  <div ref={bottomRef} />
                </div>
              )}
            </div>

            <div className="border-t border-line bg-surface p-3">
              <div className="mx-auto max-w-3xl">
                <div className="mb-2 flex items-center gap-2 text-[12px]">
                  <span className="text-muted">ReAct 工具推理</span>
                  <div role="radiogroup" aria-label="ReAct 模式" className="inline-flex overflow-hidden rounded-md border border-line">
                    {(["auto", "on", "off"] as const).map((v) => (
                      <button
                        key={v}
                        role="radio"
                        aria-checked={mode === v}
                        disabled={busy}
                        onClick={() => setMode(v)}
                        className={`px-2.5 py-1 disabled:opacity-60 ${mode === v ? "bg-accent-solid text-white" : "bg-surface hover:bg-subtle"}`}
                      >
                        {v === "auto" ? "自动" : v === "on" ? "开启" : "关闭"}
                      </button>
                    ))}
                  </div>
                  <span className="ml-auto hidden text-muted sm:inline">Enter 发送 · Shift+Enter 换行</span>
                </div>
                <div className="flex items-end gap-2">
                  <textarea
                    className="input max-h-40 min-h-[44px] resize-none"
                    rows={2}
                    placeholder="输入消息…"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={onKeyDown}
                    aria-label="消息输入框"
                  />
                  {busy ? (
                    <button className="btn h-[44px] shrink-0" onClick={() => abortRef.current?.abort()} aria-label="停止生成">
                      <Square size={14} /> 停止
                    </button>
                  ) : (
                    <button className="btn btn-primary h-[44px] shrink-0" onClick={() => void send()} disabled={!input.trim()}>
                      <Send size={14} /> 发送
                    </button>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* 记忆解释侧栏 */}
          <aside
            className={`${showMem ? "absolute inset-y-0 right-0 z-20 flex shadow-xl" : "hidden"} w-80 max-w-[88vw] shrink-0 flex-col border-l border-line bg-bg xl:static xl:flex xl:shadow-none`}
            aria-label="召回记忆解释"
          >
            <div className="flex h-12 items-center border-b border-line bg-surface px-3">
              <h2 className="text-[13px] font-semibold">本轮召回记忆</h2>
              {hits && <span className="ml-2 text-[12px] text-muted">Top {hits.length}</span>}
              <button className="btn btn-ghost ml-auto !p-1 xl:hidden" onClick={() => setShowMem(false)} aria-label="关闭侧栏">
                ✕
              </button>
            </div>
            <div className="flex-1 space-y-2 overflow-y-auto p-3">
              {selected === null || !msgs[selected] ? (
                <Empty title="暂无召回记录" hint="发送消息，或点击本次对话中某条回答，查看该轮召回的记忆及五信号得分。历史持久化会话不保存过往召回快照。" />
              ) : msgs[selected].streaming && !hits ? (
                <Loading rows={2} />
              ) : !hits || hits.length === 0 ? (
                <Empty title="这一轮没有召回记忆" hint="记忆库里暂无与问题相关的内容。" />
              ) : (
                hits.map((h, i) => <HitCard key={h.id} hit={h} rank={i + 1} weights={configWeights} />)
              )}
            </div>
          </aside>
        </div>
      ) : (
        /* 模式二：有/无记忆同题对比 */
        <section className="flex min-h-0 flex-1 flex-col" aria-label="有/无记忆同题对比">
          {/* 只读提示条 + 推荐问句 */}
          <div className="shrink-0 space-y-2 border-b border-line bg-bg/60 px-4 py-2.5">
            <div className="flex items-center gap-2 rounded-md border border-line bg-surface px-3 py-1.5 text-[12.5px] text-muted" role="note">
              <Info size={14} className="shrink-0 text-accent" aria-hidden />
              <span>对比模式为只读评测，不会向长期记忆库写入记录</span>
            </div>

            {recommendedQueries.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-[11.5px] font-medium text-muted">
                  <Sparkles size={12} className="text-accent" aria-hidden /> 推荐提问：
                </span>
                {recommendedQueries.map((q) => (
                  <button
                    key={q}
                    type="button"
                    disabled={comparing}
                    onClick={() => {
                      setCompareInput(q);
                      compareInputRef.current?.focus();
                    }}
                    className="max-w-full truncate rounded-full border border-line bg-surface px-2.5 py-1 text-[12px] text-ink transition-colors hover:border-accent/50 hover:bg-accent-soft/50 disabled:opacity-50"
                    title={`点击填入：${q}`}
                  >
                    {q}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* 对比历史列表 */}
          <div className="flex-1 overflow-y-auto px-4 py-4" aria-live="polite">
            {compareTurns.length === 0 ? (
              <div className="mx-auto max-w-4xl">
                <Empty
                  title="同题并排对比：无记忆基线 vs LongMem 五信号记忆增强"
                  hint="在下方输入一个涉及个人背景、偏好或历史事件的问题，系统将同时请求无记忆基线 LLM 与注入 Top-K 召回记忆的 LongMem 回答。"
                />
              </div>
            ) : (
              <div className="mx-auto max-w-6xl space-y-5">
                {compareTurns.map((turn, idx) => (
                  <CompareTurnCard
                    key={turn.id}
                    turn={turn}
                    index={idx + 1}
                    weights={configWeights}
                    disabled={comparing}
                    onRetry={() => void retryCompare(turn)}
                  />
                ))}
                <div ref={compareBottomRef} />
              </div>
            )}
          </div>

          {/* 对比输入框 */}
          <div className="shrink-0 border-t border-line bg-surface p-3">
            <div className="mx-auto max-w-5xl">
              <div className="mb-1.5 flex items-center justify-between text-[12px] text-muted">
                <span>同题并发评测：左侧纯模型基线，右侧注入五信号 Top-K 召回记忆</span>
                <span className="hidden sm:inline">Enter 发起对比 · Shift+Enter 换行</span>
              </div>
              <div className="flex items-end gap-2">
                <textarea
                  ref={compareInputRef}
                  className="input max-h-40 min-h-[44px] resize-none"
                  rows={2}
                  placeholder="输入同一问题进行有/无记忆对照（如：我最近的工作安排、饮食忌口或学习计划是什么？）…"
                  value={compareInput}
                  onChange={(e) => setCompareInput(e.target.value)}
                  onKeyDown={onCompareKeyDown}
                  disabled={comparing}
                  aria-label="对比问题输入框"
                />
                {comparing ? (
                  <button
                    type="button"
                    className="btn h-[44px] shrink-0"
                    onClick={() => compareAbortRef.current?.abort()}
                    aria-label="取消对比"
                  >
                    <Square size={14} /> 取消
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-primary h-[44px] shrink-0"
                    onClick={() => void submitCompare()}
                    disabled={!compareInput.trim()}
                  >
                    <Columns2 size={14} /> 开始对比
                  </button>
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {toDelete && (
        <Modal
          title="删除会话"
          onClose={closeDeleteModal}
          footer={
            <>
              <button className="btn" disabled={deleting} onClick={closeDeleteModal}>
                取消
              </button>
              <button className="btn btn-danger-solid" disabled={deleting} onClick={() => void confirmDelete()}>
                {deleting ? "删除中…" : "删除"}
              </button>
            </>
          }
        >
          <p>确定删除「{toDelete.title}」吗？此操作不可恢复。</p>
          <label className="flex items-center gap-2 text-[13px]">
            <input type="checkbox" checked={delMem} disabled={deleting} onChange={(e) => setDelMem(e.target.checked)} />
            同时清理该会话写入的记忆
          </label>
        </Modal>
      )}
    </div>
  );
}

function CompareTurnCard({
  turn,
  index,
  weights,
  disabled,
  onRetry,
}: {
  turn: CompareTurn;
  index: number;
  weights?: Record<string, number>;
  disabled: boolean;
  onRetry: () => void;
}) {
  const [evidenceOpen, setEvidenceOpen] = useState(false);
  const evidenceId = `compare-evidence-${turn.id}`;
  const hits = turn.result?.memory_enhanced.retrieved_memories ?? [];

  return (
    <article className="space-y-3 rounded-lg border border-line bg-surface/60 p-3 sm:p-4">
      {/* 问题标题栏 */}
      <header className="flex flex-wrap items-start justify-between gap-2 border-b border-line pb-2.5">
        <div className="flex min-w-0 items-start gap-2">
          <span className="mt-0.5 shrink-0 rounded bg-accent-soft px-1.5 py-0.5 text-[11px] font-semibold text-accent tabular-nums">
            Q{index}
          </span>
          <p className="min-w-0 break-words text-[14px] font-medium text-ink">{turn.query}</p>
        </div>
        <span className="shrink-0 text-[11.5px] text-muted tabular-nums">{fmtTime(turn.createdAt)}</span>
      </header>

      {turn.status === "loading" ? (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2" aria-busy="true" aria-label="正在生成对比结果">
          <div className="card space-y-2.5 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-semibold">无记忆基线 LLM</span>
              <span className="rounded bg-subtle px-2 py-0.5 text-[11px] text-muted">未注入长期记忆</span>
            </div>
            <Loading rows={2} />
          </div>
          <div className="card space-y-2.5 border-accent/55 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-semibold text-accent">LongMem 五信号记忆增强</span>
              <span className="rounded bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent">已注入 Top-K 召回记忆</span>
            </div>
            <Loading rows={2} />
          </div>
        </div>
      ) : turn.status === "error" ? (
        <div
          role="alert"
          className={`flex flex-wrap items-center justify-between gap-2 rounded-md border p-3 text-[13px] ${
            turn.is404 ? "border-warn/40 bg-warn/10 text-warn" : "border-danger/40 bg-danger/10 text-danger"
          }`}
        >
          <span className="min-w-0 flex-1 leading-relaxed">{turn.error}</span>
          <button type="button" className="btn !px-2.5 !py-1 text-[12px]" disabled={disabled} onClick={onRetry}>
            <RotateCcw size={12} aria-hidden /> 重试
          </button>
        </div>
      ) : turn.result ? (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          {/* 左栏：无记忆基线 LLM */}
          <div className="card flex min-w-0 flex-col p-3.5">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2">
              <h3 className="text-[13px] font-semibold text-ink">无记忆基线 LLM</h3>
              <span className="rounded bg-subtle px-2 py-0.5 text-[11px] font-medium text-muted">未注入长期记忆</span>
            </div>
            <div className="md min-w-0 flex-1 break-words text-[13.5px] leading-relaxed">
              <ReactMarkdown>{turn.result.baseline.reply || "（空回复）"}</ReactMarkdown>
            </div>
            <footer className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-line pt-2 text-[11.5px] text-muted tabular-nums">
              <span className="truncate max-w-[14rem]" title={turn.result.baseline.model}>
                模型：{turn.result.baseline.model || "–"}
              </span>
              <span>耗时：{formatLatency(turn.result.baseline.latency_ms)}</span>
              <span>Token：{turn.result.baseline.tokens_used}</span>
            </footer>
          </div>

          {/* 右栏：LongMem 五信号记忆增强 */}
          <div className="card flex min-w-0 flex-col border-accent/60 p-3.5">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2">
              <h3 className="text-[13px] font-semibold text-accent">LongMem 五信号记忆增强</h3>
              <span className="rounded bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent">已注入 Top-K 召回记忆</span>
            </div>
            <div className="md min-w-0 flex-1 break-words text-[13.5px] leading-relaxed">
              <ReactMarkdown>{turn.result.memory_enhanced.reply || "（空回复）"}</ReactMarkdown>
            </div>
            <footer className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-line pt-2 text-[11.5px] text-muted tabular-nums">
              <span className="truncate max-w-[14rem]" title={turn.result.memory_enhanced.model}>
                模型：{turn.result.memory_enhanced.model || "–"}
              </span>
              <span>耗时：{formatLatency(turn.result.memory_enhanced.latency_ms)}</span>
              <span>Token：{turn.result.memory_enhanced.tokens_used}</span>
            </footer>

            {/* 默认折叠的召回记忆依据 */}
            <div className="mt-2.5 border-t border-line/80 pt-2">
              <button
                type="button"
                aria-expanded={evidenceOpen}
                aria-controls={evidenceId}
                onClick={() => setEvidenceOpen((v) => !v)}
                className="flex w-full items-center gap-1.5 rounded py-1 text-left text-[12px] font-medium text-accent hover:underline"
              >
                {evidenceOpen ? <ChevronDown size={14} aria-hidden /> : <ChevronRight size={14} aria-hidden />}
                <span className="tabular-nums">本次召回记忆依据（{hits.length} 条）</span>
              </button>
              {evidenceOpen && (
                <div id={evidenceId} className="mt-2 space-y-2">
                  {hits.length === 0 ? (
                    <p className="rounded-md bg-subtle/60 px-2.5 py-2 text-[12px] text-muted">本次未召回到高相关长期记忆。</p>
                  ) : (
                    hits.map((h, i) => <HitCard key={h.id} hit={h} rank={i + 1} weights={weights} />)
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      ) : null}
    </article>
  );
}

function MessageView({ m, active, onSelect, onRetry }: { m: ChatMsg; active: boolean; onSelect?: () => void; onRetry?: () => void }) {
  if (m.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-lg bg-accent-solid px-3 py-2 text-[13.5px] text-white">{m.content}</div>
      </div>
    );
  }
  return (
    <div className={`card p-3 ${active ? "ring-1 ring-accent" : ""}`}>
      {m.reasoning && <Collapsible title="思考过程" body={<p className="whitespace-pre-wrap text-[12.5px] text-muted">{m.reasoning}</p>} />}
      {m.toolCalls && m.toolCalls.length > 0 && (
        <Collapsible
          title={`工具调用 · ${m.toolCalls.length} 步`}
          icon={<Wrench size={12} />}
          body={
            <ol className="space-y-1.5">
              {m.toolCalls.map((t, idx) => (
                <li key={`${t.step}-${idx}`} className="rounded-md bg-subtle p-2 text-[12px]">
                  <div className="font-medium">
                    {idx + 1}. {t.action}
                    <span className="ml-2 font-normal text-muted">{t.input}</span>
                  </div>
                  <div className="mt-0.5 whitespace-pre-wrap text-muted">→ {t.result}</div>
                </li>
              ))}
            </ol>
          }
        />
      )}
      {m.reasoningTrace && (
        <Collapsible
          title="ReAct 推理轨迹"
          body={
            <div className="md text-[12px] leading-relaxed text-muted">
              <ReactMarkdown>{m.reasoningTrace}</ReactMarkdown>
            </div>
          }
        />
      )}
      {m.content ? (
        <div className={`md text-[13.5px] leading-relaxed ${m.streaming ? "caret" : ""}`}>
          <ReactMarkdown>{m.content}</ReactMarkdown>
        </div>
      ) : m.streaming ? (
        <p className="caret text-[13px] text-muted">正在检索记忆并生成</p>
      ) : null}
      {m.error && (
        <div role="alert" className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-md border border-danger/30 bg-danger/10 px-2.5 py-1.5 text-[12.5px] text-danger">
          <span>{m.error}</span>
          {onRetry && (
            <button className="btn !px-2 !py-0.5 text-[12px]" onClick={onRetry}>
              <RotateCcw size={12} /> 重试
            </button>
          )}
        </div>
      )}
      {!m.streaming && (m.written || m.tokens !== undefined || onSelect) && (
        <footer className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-line pt-2 text-[11.5px] text-muted">
          {m.written && m.written.ids.length > 0 && <Chip tone="ok">已写入 {m.written.ids.length} 条记忆</Chip>}
          {m.written && m.written.contradictions.length > 0 && <Chip tone="warn">检测到矛盾 {m.written.contradictions.length}</Chip>}
          {m.written?.deduplicated && <Chip>已去重</Chip>}
          {m.tokens !== undefined && <span>{m.tokens} tokens</span>}
          {m.latency !== undefined && <span>{(m.latency / 1000).toFixed(1)} s</span>}
          {onSelect && (
            <button className="ml-auto text-accent hover:underline" onClick={onSelect}>
              查看召回（{m.hits?.length ?? 0}）
            </button>
          )}
        </footer>
      )}
    </div>
  );
}

function Chip({ children, tone }: { children: React.ReactNode; tone?: "ok" | "warn" }) {
  const cls = tone === "ok" ? "bg-ok/10 text-ok" : tone === "warn" ? "bg-warn/15 text-warn" : "bg-subtle";
  return <span className={`rounded px-1.5 py-0.5 ${cls}`}>{children}</span>;
}

function Collapsible({ title, body, icon }: { title: string; body: React.ReactNode; icon?: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mb-2">
      <button className="flex items-center gap-1 text-[12px] text-muted hover:text-ink" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        {icon}
        {title}
      </button>
      {open && <div className="mt-1 border-l-2 border-line pl-3">{body}</div>}
    </div>
  );
}
