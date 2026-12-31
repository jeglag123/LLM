import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Archive,
  ChevronRight,
  ChevronsDownUp,
  ChevronsUpDown,
  Database,
  Info,
  Layers,
  Pencil,
  Plus,
  RotateCcw,
  Search,
  Trash2,
} from "lucide-react";
import { ApiError, api } from "../api/client";
import type {
  ArchiveResult,
  DemoPresetSummary,
  DistillResult,
  FilterLayer,
  Layer,
  LoadPresetMode,
  MemoryGroup,
  MemoryGroupPage,
  MemoryPage,
  MemoryView,
  SortField,
} from "../types/api";
import { useAsync, useDebounced } from "../hooks/hooks";
import { Empty, ErrorBox, Field, LayerBadge, Loading, Modal, RetrievabilityBar, fmtTime } from "../components/ui";
import { useRefreshHealth } from "../components/AppShell";

const PAGE = 20;
const TABS: { v: FilterLayer; label: string }[] = [
  { v: "all", label: "全部" },
  { v: "episodic", label: "情景记忆" },
  { v: "semantic", label: "语义记忆" },
  { v: "archived", label: "已归档" },
];
const SORTS: { v: SortField; label: string }[] = [
  { v: "timestamp", label: "时间" },
  { v: "importance", label: "重要度" },
  { v: "retrievability", label: "可提取度 R" },
  { v: "recall_count", label: "召回次数" },
];
const THRESHOLDS: { v: number; label: string }[] = [
  { v: 0.8, label: "0.80 宽松" },
  { v: 0.85, label: "0.85 推荐" },
  { v: 0.92, label: "0.92 严格" },
  { v: 1.0, label: "1.00 仅完全重复" },
];
const isArchived = (m: MemoryView) => m.status.toLowerCase().includes("archiv");

type ViewMode = "grouped" | "flat";

type Dialog =
  | { kind: "edit"; mem: MemoryView | null }
  | { kind: "scan" }
  | { kind: "distill" }
  | { kind: "delete"; mem: MemoryView }
  | { kind: "load-preset" }
  | { kind: "reset-library" }
  | null;

type UnifiedListData =
  | { mode: "grouped"; page: MemoryGroupPage; fellBackFrom404: false }
  | { mode: "flat"; page: MemoryPage; fellBackFrom404: boolean };

function formatShortId(id: string): string {
  return id.length > 10 ? `${id.slice(0, 8)}…` : id;
}

export default function MemoriesPage() {
  const refreshHealth = useRefreshHealth();
  const [viewMode, setViewMode] = useState<ViewMode>("grouped");
  const [threshold, setThreshold] = useState<number>(0.85);
  const [layer, setLayer] = useState<FilterLayer>("all");
  const [search, setSearch] = useState("");
  const [tag, setTag] = useState("");
  const [minImp, setMinImp] = useState(1);
  const [sort, setSort] = useState<SortField>("timestamp");
  const [offset, setOffset] = useState(0);
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => new Set());
  const [dialog, setDialog] = useState<Dialog>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [mutatingId, setMutatingId] = useState<string | null>(null);
  const dSearch = useDebounced(search);
  const dTag = useDebounced(tag);

  const fetchList = useCallback(
    async (signal: AbortSignal): Promise<UnifiedListData> => {
      if (viewMode === "grouped") {
        try {
          const page = await api.listMemoryGroups(
            {
              layer,
              q: dSearch || undefined,
              tag: dTag || undefined,
              min_importance: minImp > 1 ? minImp : undefined,
              sort,
              threshold,
              limit: PAGE,
              offset,
            },
            signal,
          );
          return { mode: "grouped", page, fellBackFrom404: false };
        } catch (e) {
          if ((e as Error).name === "AbortError") throw e;
          if (e instanceof ApiError && e.status === 404) {
            const page = await api.listMemories(
              {
                layer,
                search: dSearch || undefined,
                tag: dTag || undefined,
                min_importance: minImp > 1 ? minImp : undefined,
                sort_by: sort,
                limit: PAGE,
                offset,
              },
              signal,
            );
            return { mode: "flat", page, fellBackFrom404: true };
          }
          throw e;
        }
      }
      const page = await api.listMemories(
        {
          layer,
          search: dSearch || undefined,
          tag: dTag || undefined,
          min_importance: minImp > 1 ? minImp : undefined,
          sort_by: sort,
          limit: PAGE,
          offset,
        },
        signal,
      );
      return { mode: "flat", page, fellBackFrom404: false };
    },
    [viewMode, layer, dSearch, dTag, minImp, sort, threshold, offset],
  );

  const list = useAsync(fetchList, [fetchList]);
  const stats = useAsync((signal) => api.health(signal), [list.data]);
  const c = stats.data?.counts ?? {};
  const totalCount = (c.episodic ?? 0) + (c.semantic ?? 0) + (c.archived ?? 0);

  const activeData = list.data;
  const isGroupedRendered = activeData?.mode === "grouped";
  const fellBack404 = activeData?.mode === "flat" && activeData.fellBackFrom404;

  const groups = useMemo(() => (activeData?.mode === "grouped" ? activeData.page.groups : []), [activeData]);
  const flatItems = useMemo(() => (activeData?.mode === "flat" ? activeData.page.items : []), [activeData]);
  const totalRows = activeData?.mode === "grouped" ? activeData.page.total_groups : activeData?.page.total ?? 0;
  const totalMemoriesInFilter = activeData?.mode === "grouped" ? activeData.page.total_memories : activeData?.page.total ?? 0;

  // 分页越界回退保护
  useEffect(() => {
    if (!activeData) return;
    const total = activeData.mode === "grouped" ? activeData.page.total_groups : activeData.page.total;
    if (offset > 0 && offset >= total) {
      setOffset(Math.max(0, Math.floor((total - 1) / PAGE) * PAGE));
    }
  }, [activeData, offset]);

  // 翻页或条件变化时仅保留当前页存在的展开项
  useEffect(() => {
    const valid = new Set(groups.map((g) => g.group_id));
    setExpandedIds((prev) => {
      let changedFlag = false;
      const next = new Set<string>();
      for (const id of prev) {
        if (valid.has(id)) next.add(id);
        else changedFlag = true;
      }
      return changedFlag ? next : prev;
    });
  }, [groups]);

  const multiGroupIds = useMemo(() => groups.filter((g) => g.count > 1).map((g) => g.group_id), [groups]);
  const allMultiExpanded = multiGroupIds.length > 0 && multiGroupIds.every((id) => expandedIds.has(id));

  const toggleGroup = (groupId: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(groupId)) next.delete(groupId);
      else next.add(groupId);
      return next;
    });
  };

  const toggleAllGroups = () => {
    if (allMultiExpanded) {
      setExpandedIds(new Set());
    } else {
      setExpandedIds(new Set(multiGroupIds));
    }
  };

  const changed = (msg?: string) => {
    if (msg) setToast(msg);
    setDialog(null);
    list.reload();
    refreshHealth();
  };

  const run = async (id: string, fn: () => Promise<unknown>, msg: string) => {
    if (mutatingId) return;
    setMutatingId(id);
    setActionError(null);
    try {
      await fn();
      changed(msg);
    } catch (e) {
      setActionError((e as Error).message);
    } finally {
      setMutatingId(null);
    }
  };

  const reset = <T,>(setter: (v: T) => void) => (v: T) => {
    setter(v);
    setOffset(0);
  };

  const switchViewMode = (nextMode: ViewMode) => {
    if (nextMode === viewMode) {
      if (fellBack404) list.reload();
      return;
    }
    setViewMode(nextMode);
    setOffset(0);
    setExpandedIds(new Set());
  };

  return (
    <div className="flex h-full flex-col">
      {/* 顶部标题、计数与工具按钮 */}
      <header className="flex flex-wrap items-center gap-2 border-b border-line bg-surface px-4 py-2.5">
        <h1 className="mr-1 text-[14px] font-semibold">记忆库管理</h1>
        <div className="flex flex-wrap gap-3 text-[12.5px] text-muted tabular-nums" aria-label="统计">
          <span>
            情景 <b className="text-ink">{c.episodic ?? "–"}</b>
          </span>
          <span>
            语义 <b className="text-ink">{c.semantic ?? "–"}</b>
          </span>
          <span>
            归档 <b className="text-ink">{c.archived ?? "–"}</b>
          </span>
          <span>
            总计 <b className="text-ink">{stats.data ? totalCount : "–"}</b>
          </span>
        </div>
        <div className="ml-auto flex flex-wrap gap-1.5 sm:gap-2">
          <button type="button" className="btn" onClick={() => setDialog({ kind: "load-preset" })}>
            <Database size={14} aria-hidden /> 载入日常演示库
          </button>
          <button type="button" className="btn btn-danger" onClick={() => setDialog({ kind: "reset-library" })}>
            <Trash2 size={14} aria-hidden /> 清空记忆库
          </button>
          <button type="button" className="btn" onClick={() => setDialog({ kind: "distill" })}>
            <Layers size={14} aria-hidden /> 触发语义蒸馏
          </button>
          <button type="button" className="btn" onClick={() => setDialog({ kind: "scan" })}>
            <Archive size={14} aria-hidden /> 遗忘归档扫描
          </button>
          <button type="button" className="btn btn-primary" onClick={() => setDialog({ kind: "edit", mem: null })}>
            <Plus size={14} aria-hidden /> 新增记忆
          </button>
        </div>
      </header>

      {/* 筛选、视图切换与阈值工具栏 */}
      <div className="flex flex-wrap items-center gap-2.5 border-b border-line bg-bg/40 px-4 py-2.5">
        {/* 视图模式分段切换 */}
        <div role="tablist" aria-label="列表视图模式" className="inline-flex overflow-hidden rounded-md border border-line bg-surface">
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "grouped"}
            onClick={() => switchViewMode("grouped")}
            className={`px-2.5 py-1.5 text-[12.5px] font-medium transition-colors ${
              viewMode === "grouped" ? "bg-accent-solid text-white" : "text-ink hover:bg-subtle"
            }`}
          >
            抽屉分组
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "flat"}
            onClick={() => switchViewMode("flat")}
            className={`px-2.5 py-1.5 text-[12.5px] font-medium transition-colors ${
              viewMode === "flat" ? "bg-accent-solid text-white" : "text-ink hover:bg-subtle"
            }`}
          >
            原始平铺
          </button>
        </div>

        {/* 抽屉分组模式下的相似度阈值选择器 */}
        {viewMode === "grouped" && (
          <label className="flex items-center gap-1.5 text-[12.5px] text-muted">
            聚合阈值
            <select
              className="input !w-auto !py-1 text-[12.5px]"
              aria-label="相似度聚合阈值"
              value={threshold}
              onChange={(e) => {
                setThreshold(Number(e.target.value));
                setOffset(0);
                setExpandedIds(new Set());
              }}
            >
              {THRESHOLDS.map((item) => (
                <option key={item.v} value={item.v}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
        )}

        {/* 层级过滤 */}
        <div role="tablist" aria-label="记忆层级" className="inline-flex overflow-hidden rounded-md border border-line bg-surface">
          {TABS.map((t) => (
            <button
              type="button"
              key={t.v}
              role="tab"
              aria-selected={layer === t.v}
              onClick={() => reset(setLayer)(t.v)}
              className={`px-2.5 py-1.5 text-[12.5px] transition-colors ${
                layer === t.v ? "bg-accent-solid text-white" : "bg-surface text-ink hover:bg-subtle"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-48">
          <Search size={14} className="pointer-events-none absolute left-2.5 top-2 text-muted" aria-hidden />
          <input
            className="input !py-1 !pl-8 text-[12.5px]"
            placeholder="搜索内容…"
            aria-label="搜索内容"
            value={search}
            onChange={(e) => reset(setSearch)(e.target.value)}
          />
        </div>

        <input
          className="input !w-28 !py-1 text-[12.5px]"
          placeholder="标签"
          aria-label="标签筛选"
          value={tag}
          onChange={(e) => reset(setTag)(e.target.value)}
        />

        <label className="flex items-center gap-2 text-[12.5px] text-muted">
          最低重要度 <b className="w-4 text-ink tabular-nums">{minImp}</b>
          <input
            type="range"
            min={1}
            max={10}
            step={1}
            value={minImp}
            onChange={(e) => reset(setMinImp)(Number(e.target.value))}
            aria-label="最低重要度"
          />
        </label>

        <label className="flex items-center gap-1.5 text-[12.5px] text-muted">
          排序
          <select
            className="input !w-auto !py-1 text-[12.5px]"
            value={sort}
            onChange={(e) => reset(setSort)(e.target.value as SortField)}
          >
            {SORTS.map((s) => (
              <option key={s.v} value={s.v}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* 结果摘要条与全部展开/收起 */}
      {activeData && !list.error && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-surface/70 px-4 py-1.5 text-[12px] text-muted">
          <div className="flex flex-wrap items-center gap-2 tabular-nums">
            {isGroupedRendered ? (
              <>
                <span>
                  共 <b className="text-ink">{activeData.page.total_groups}</b> 组 /{" "}
                  <b className="text-ink">{activeData.page.total_memories}</b> 条原始记忆
                </span>
                <span className="text-line">·</span>
                <span>当前阈值 {activeData.page.threshold.toFixed(2)}</span>
              </>
            ) : (
              <span>
                共 <b className="text-ink">{activeData.page.total}</b> 条记忆
              </span>
            )}
          </div>
          {isGroupedRendered && multiGroupIds.length > 0 && (
            <button
              type="button"
              className="btn btn-ghost !px-2 !py-0.5 text-[12px] text-accent"
              onClick={toggleAllGroups}
            >
              {allMultiExpanded ? (
                <>
                  <ChevronsDownUp size={13} aria-hidden /> 全部收起
                </>
              ) : (
                <>
                  <ChevronsUpDown size={13} aria-hidden /> 全部展开（{multiGroupIds.length} 组）
                </>
              )}
            </button>
          )}
        </div>
      )}

      {/* 主体列表区域 */}
      <div className="flex-1 overflow-auto px-4 py-3">
        {fellBack404 && (
          <div
            role="status"
            className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-warn/35 bg-warn/10 px-3 py-2 text-[12.5px] text-warn"
          >
            <div className="flex items-center gap-2">
              <Info size={14} className="shrink-0" aria-hidden />
              <span>当前后端尚未启用分组归类接口（/api/memories/groups 返回 404），已自动回退显示「原始平铺」视图。</span>
            </div>
            <button type="button" className="btn !px-2 !py-0.5 text-[12px]" onClick={() => list.reload()}>
              重试分组视图
            </button>
          </div>
        )}

        {toast && (
          <div role="status" className="mb-3 flex items-center justify-between rounded-md bg-ok/10 px-3 py-2 text-[13px] text-ok">
            <span>{toast}</span>
            <button type="button" className="ml-2 text-[12px] underline" onClick={() => setToast(null)}>
              关闭
            </button>
          </div>
        )}

        {actionError && (
          <div className="mb-3">
            <ErrorBox error={new Error(actionError)} />
          </div>
        )}

        {list.error ? (
          <ErrorBox error={list.error} onRetry={list.reload} />
        ) : list.loading && !activeData ? (
          <Loading rows={6} />
        ) : isGroupedRendered ? (
          groups.length === 0 ? (
            <Empty title="没有符合条件的记忆" hint="调整筛选条件，或点击「新增记忆」/「载入日常演示库」。" />
          ) : (
            <div className={`card overflow-hidden ${list.loading ? "opacity-60" : ""}`}>
              {/* 桌面端列头 */}
              <div className="hidden grid-cols-[minmax(0,1fr)_5.5rem_3.6rem_7.2rem_4.4rem_6.2rem_6.6rem] items-center gap-2 border-b border-line bg-subtle px-3 py-2 text-[12px] font-medium text-muted lg:grid">
                <div className="pl-7">内容与归类</div>
                <div>层级</div>
                <div>重要度</div>
                <div>可提取度 R</div>
                <div title="稳定性 S（天）/ 召回次数 n">S / n</div>
                <div>时间</div>
                <div className="text-right">操作</div>
              </div>
              <div className="divide-y divide-line">
                {groups.map((group) => (
                  <GroupRow
                    key={group.group_id}
                    group={group}
                    expanded={expandedIds.has(group.group_id)}
                    onToggle={() => toggleGroup(group.group_id)}
                    mutatingId={mutatingId}
                    onEdit={(m) => setDialog({ kind: "edit", mem: m })}
                    onArchive={(m) => void run(m.id, () => api.deleteMemory(m.id, false), "已归档 1 条记忆")}
                    onRestore={(m) => void run(m.id, () => api.restoreMemory(m.id), "已恢复 1 条记忆")}
                    onDelete={(m) => setDialog({ kind: "delete", mem: m })}
                  />
                ))}
              </div>
            </div>
          )
        ) : flatItems.length === 0 ? (
          <Empty title="没有符合条件的记忆" hint="调整筛选条件，或点击「新增记忆」手动写入一条。" />
        ) : (
          <div className="card overflow-x-auto">
            <table className="w-full min-w-[860px] text-left text-[13px]">
              <thead className="border-b border-line bg-subtle text-[12px] text-muted">
                <tr>
                  <th className="px-3 py-2 font-medium">内容</th>
                  <th className="px-2 py-2 font-medium">层级</th>
                  <th className="px-2 py-2 font-medium">重要度</th>
                  <th className="px-2 py-2 font-medium">可提取度 R</th>
                  <th className="px-2 py-2 font-medium" title="稳定性 S（天）">
                    S
                  </th>
                  <th className="px-2 py-2 font-medium" title="召回次数 n">
                    n
                  </th>
                  <th className="px-2 py-2 font-medium">时间</th>
                  <th className="px-2 py-2 text-right font-medium">操作</th>
                </tr>
              </thead>
              <tbody className={list.loading ? "opacity-60" : ""}>
                {flatItems.map((m) => (
                  <tr key={m.id} data-memory-id={m.id} className="border-b border-line last:border-0 align-top hover:bg-subtle/50">
                    <td className="max-w-md px-3 py-2">
                      <p className="line-clamp-2">{m.content}</p>
                      {m.tags.length > 0 && (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {m.tags.map((t) => (
                            <span key={t} className="rounded bg-subtle px-1.5 text-[11px] text-muted">
                              {t}
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="px-2 py-2">
                      <LayerBadge layer={m.layer} archived={isArchived(m)} />
                    </td>
                    <td className="px-2 py-2 tabular-nums">{m.importance.toFixed(1)}</td>
                    <td className="px-2 py-2">
                      <RetrievabilityBar value={m.retrievability} />
                    </td>
                    <td className="px-2 py-2 tabular-nums">{m.stability.toFixed(1)}</td>
                    <td className="px-2 py-2 tabular-nums">{m.recall_count}</td>
                    <td className="whitespace-nowrap px-2 py-2 text-[12px] text-muted">{fmtTime(m.timestamp)}</td>
                    <td className="whitespace-nowrap px-2 py-2 text-right">
                      <MemoryActions
                        mem={m}
                        disabled={!!mutatingId}
                        onEdit={() => setDialog({ kind: "edit", mem: m })}
                        onArchive={() => void run(m.id, () => api.deleteMemory(m.id, false), "已归档 1 条记忆")}
                        onRestore={() => void run(m.id, () => api.restoreMemory(m.id), "已恢复 1 条记忆")}
                        onDelete={() => setDialog({ kind: "delete", mem: m })}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* 底部分页 */}
      {totalRows > 0 && (
        <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-line bg-surface px-4 py-2 text-[12.5px] text-muted">
          <span className="tabular-nums">
            {isGroupedRendered
              ? `第 ${offset + 1}–${Math.min(offset + PAGE, totalRows)} 组 / 共 ${totalRows} 组（${totalMemoriesInFilter} 条原始记忆）`
              : `${offset + 1}–${Math.min(offset + PAGE, totalRows)} / 共 ${totalRows} 条`}
          </span>
          <div className="flex gap-2">
            <button type="button" className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
              上一页
            </button>
            <button type="button" className="btn" disabled={offset + PAGE >= totalRows} onClick={() => setOffset(offset + PAGE)}>
              下一页
            </button>
          </div>
        </footer>
      )}

      {dialog?.kind === "edit" && <EditDialog mem={dialog.mem} onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "scan" && <ScanDialog onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "distill" && <DistillDialog onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "load-preset" && <LoadPresetDialog onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "reset-library" && <ResetLibraryDialog onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "delete" && (
        <Modal
          title="彻底删除记忆"
          onClose={() => !mutatingId && setDialog(null)}
          footer={
            <>
              <button type="button" className="btn" disabled={!!mutatingId} onClick={() => setDialog(null)}>
                取消
              </button>
              <button
                type="button"
                className="btn btn-danger-solid"
                disabled={!!mutatingId}
                onClick={() => void run(dialog.mem.id, () => api.deleteMemory(dialog.mem.id, true), "已彻底删除 1 条记忆")}
              >
                {mutatingId === dialog.mem.id ? "删除中…" : "确认删除"}
              </button>
            </>
          }
        >
          <p className="text-[13px]">将永久删除以下记忆，无法恢复（如只想隐藏，请使用「归档」）：</p>
          <p className="rounded-md bg-subtle p-2 text-[13px]">{dialog.mem.content}</p>
        </Modal>
      )}
    </div>
  );
}

function MemoryActions({
  mem,
  disabled,
  onEdit,
  onArchive,
  onRestore,
  onDelete,
}: {
  mem: MemoryView;
  disabled: boolean;
  onEdit: () => void;
  onArchive: () => void;
  onRestore: () => void;
  onDelete: () => void;
}) {
  return (
    <span className="inline-flex items-center gap-0.5">
      <button type="button" className="btn btn-ghost !p-1.5" aria-label="编辑" title="编辑" disabled={disabled} onClick={onEdit}>
        <Pencil size={14} />
      </button>
      {isArchived(mem) ? (
        <button type="button" className="btn btn-ghost !p-1.5" aria-label="恢复" title="从归档恢复" disabled={disabled} onClick={onRestore}>
          <RotateCcw size={14} />
        </button>
      ) : (
        <button type="button" className="btn btn-ghost !p-1.5" aria-label="归档" title="归档" disabled={disabled} onClick={onArchive}>
          <Archive size={14} />
        </button>
      )}
      <button type="button" className="btn btn-ghost btn-danger !p-1.5" aria-label="彻底删除" title="彻底删除" disabled={disabled} onClick={onDelete}>
        <Trash2 size={14} />
      </button>
    </span>
  );
}

function GroupBadge({ group, onClick }: { group: MemoryGroup; onClick: () => void }) {
  const isExact = group.match_type === "exact";
  const pct = Math.round(Math.max(0, Math.min(1, group.max_similarity)) * 100);
  const label = isExact ? `重复 ×${group.count}` : `相近 ×${group.count} · ${pct}%`;
  const cls = isExact
    ? "border-warn/35 bg-warn/10 text-warn hover:bg-warn/15"
    : "border-accent/30 bg-accent-soft text-accent hover:opacity-90";
  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex shrink-0 items-center rounded-full border px-2 py-0.5 text-[11px] font-medium tabular-nums transition-colors ${cls}`}
      title="点击展开/收起全部原始成员"
    >
      {label}
    </button>
  );
}

function GroupRow({
  group,
  expanded,
  onToggle,
  mutatingId,
  onEdit,
  onArchive,
  onRestore,
  onDelete,
}: {
  group: MemoryGroup;
  expanded: boolean;
  onToggle: () => void;
  mutatingId: string | null;
  onEdit: (m: MemoryView) => void;
  onArchive: (m: MemoryView) => void;
  onRestore: (m: MemoryView) => void;
  onDelete: (m: MemoryView) => void;
}) {
  const rep = group.representative;
  const isMulti = group.count > 1;
  const drawerId = `group-drawer-${group.group_id}`;

  return (
    <div data-group-id={group.group_id} data-group-count={group.count}>
      {/* 主行（代表记忆） */}
      <div
        data-memory-id={rep.id}
        className={`px-3 py-2.5 transition-colors hover:bg-subtle/40 ${expanded && isMulti ? "bg-subtle/30" : ""}`}
      >
        <div className="flex flex-col gap-2 lg:grid lg:grid-cols-[minmax(0,1fr)_5.5rem_3.6rem_7.2rem_4.4rem_6.2rem_6.6rem] lg:items-start lg:gap-2">
          {/* 左侧：展开箭头 + 内容 + 胶囊徽章 + 标签 */}
          <div className="flex min-w-0 items-start gap-2">
            {isMulti ? (
              <button
                type="button"
                aria-expanded={expanded}
                aria-controls={drawerId}
                aria-label={expanded ? `收起分组（共 ${group.count} 条）` : `展开分组（共 ${group.count} 条）`}
                onClick={onToggle}
                className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded text-muted transition-colors hover:bg-subtle hover:text-ink"
              >
                <ChevronRight size={15} className={`transition-transform duration-150 ${expanded ? "rotate-90" : ""}`} aria-hidden />
              </button>
            ) : (
              <span className="mt-0.5 inline-block h-5 w-5 shrink-0" aria-hidden />
            )}

            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-start gap-2">
                <p className="min-w-0 flex-1 break-words text-[13px] leading-relaxed line-clamp-2">{rep.content}</p>
                {isMulti && <GroupBadge group={group} onClick={onToggle} />}
              </div>
              {rep.tags.length > 0 && (
                <div className="mt-1 flex flex-wrap gap-1">
                  {rep.tags.map((t) => (
                    <span key={t} className="rounded bg-subtle px-1.5 py-0.2 text-[11px] text-muted">
                      {t}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* 移动端元数据汇总行 */}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 pl-7 text-[12px] lg:contents">
            <div>
              <LayerBadge layer={rep.layer} archived={isArchived(rep)} />
            </div>
            <div className="tabular-nums text-[12.5px]">
              <span className="mr-1 text-muted lg:hidden">重要度</span>
              {rep.importance.toFixed(1)}
            </div>
            <div>
              <RetrievabilityBar value={rep.retrievability} />
            </div>
            <div className="tabular-nums text-[12px] text-muted" title={`稳定性 S=${rep.stability.toFixed(1)} 天 · 召回 ${rep.recall_count} 次`}>
              <span className="text-ink">{rep.stability.toFixed(1)}</span> / {rep.recall_count}
            </div>
            <div className="whitespace-nowrap text-[12px] text-muted tabular-nums">{fmtTime(rep.timestamp)}</div>
            <div className="ml-auto lg:ml-0 lg:text-right">
              <MemoryActions
                mem={rep}
                disabled={!!mutatingId}
                onEdit={() => onEdit(rep)}
                onArchive={() => onArchive(rep)}
                onRestore={() => onRestore(rep)}
                onDelete={() => onDelete(rep)}
              />
            </div>
          </div>
        </div>
      </div>

      {/* 无损抽屉展开区 */}
      {isMulti && expanded && (
        <div
          id={drawerId}
          role="region"
          aria-label={`分组原始记忆明细（共 ${group.members.length} 条）`}
          className="border-t border-line/70 bg-subtle/40 py-2.5 pl-4 pr-3 sm:pl-9"
        >
          <div className="border-l-2 border-accent pl-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11.5px] text-muted">
              <span>仅做视图归类展示，所有原始记忆均完整保留</span>
              <span className="tabular-nums">共 {group.members.length} 条原始记录</span>
            </div>
            <ul className="space-y-2">
              {group.members.map((m) => {
                const isRep = m.id === rep.id;
                return (
                  <li
                    key={m.id}
                    data-memory-id={m.id}
                    className="rounded-md border border-line/80 bg-surface px-3 py-2 text-[12.5px]"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="min-w-0 flex-1 space-y-1.5">
                        <div className="flex flex-wrap items-center gap-1.5 text-[11.5px] text-muted">
                          <LayerBadge layer={m.layer} archived={isArchived(m)} />
                          {isRep && <span className="rounded bg-accent-soft px-1.5 py-0.5 text-[10.5px] font-medium text-accent">代表</span>}
                          <span className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[11px] tabular-nums" title={`原始记录 ID: ${m.id}`}>
                            ID {formatShortId(m.id)}
                          </span>
                          <span className="tabular-nums">{fmtTime(m.timestamp)}</span>
                        </div>
                        <p className="whitespace-pre-wrap break-words text-[13px] leading-relaxed text-ink">{m.content}</p>
                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] text-muted">
                          <span className="tabular-nums">重要度 {m.importance.toFixed(1)}</span>
                          <RetrievabilityBar value={m.retrievability} />
                          <span className="tabular-nums">S {m.stability.toFixed(1)}</span>
                          <span className="tabular-nums">召回 {m.recall_count}</span>
                          {m.tags.length > 0 && (
                            <span className="flex flex-wrap gap-1">
                              {m.tags.map((t) => (
                                <span key={t} className="rounded bg-subtle px-1.5 text-[11px]">
                                  {t}
                                </span>
                              ))}
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="shrink-0">
                        <MemoryActions
                          mem={m}
                          disabled={!!mutatingId}
                          onEdit={() => onEdit(m)}
                          onArchive={() => onArchive(m)}
                          onRestore={() => onRestore(m)}
                          onDelete={() => onDelete(m)}
                        />
                      </div>
                    </div>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}

function LoadPresetDialog({ onClose, onDone }: { onClose: () => void; onDone: (msg: string) => void }) {
  const presetsRes = useAsync((signal) => api.listDemoPresets(signal), []);
  const presets: DemoPresetSummary[] = presetsRes.data?.presets ?? [];
  const [selectedId, setSelectedId] = useState<string>("");
  const [mode, setMode] = useState<LoadPresetMode>("replace");
  const [submitting, setSubmitting] = useState(false);
  const [submitErr, setSubmitErr] = useState<unknown>(null);

  useEffect(() => {
    if (presets.length > 0 && !presets.some((p) => p.id === selectedId)) {
      setSelectedId(presets[0].id);
    }
  }, [presets, selectedId]);

  const is404 = presetsRes.error instanceof ApiError && presetsRes.error.status === 404;
  const activePreset = presets.find((p) => p.id === selectedId) ?? presets[0] ?? null;

  const confirm = async () => {
    if (!activePreset || submitting) return;
    setSubmitting(true);
    setSubmitErr(null);
    try {
      const res = await api.loadDemoPreset({ preset_id: activePreset.id, mode });
      const modeText = res.mode === "replace" ? "替换当前库" : "追加导入";
      onDone(`已载入演示库「${activePreset.name}」（${modeText}）：${res.loaded_memories} 条记忆，${res.loaded_edges} 条图谱边`);
    } catch (e) {
      setSubmitErr(e);
      setSubmitting(false);
    }
  };

  return (
    <Modal
      title="载入日常演示库"
      onClose={() => !submitting && onClose()}
      footer={
        <>
          <button type="button" className="btn" disabled={submitting} onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={submitting || presetsRes.loading || !activePreset || !!presetsRes.error}
            onClick={() => void confirm()}
          >
            {submitting ? "载入中…" : "确认载入"}
          </button>
        </>
      }
    >
      {presetsRes.loading ? (
        <Loading rows={2} />
      ) : is404 ? (
        <div role="status" className="rounded-md border border-warn/35 bg-warn/10 p-3 text-[13px] leading-relaxed text-warn">
          当前后端尚未启用演示预设接口（GET /api/demo/presets 返回 404）。请先启动或重启至 v2.0 后端服务后再使用演示库管理。
        </div>
      ) : presetsRes.error ? (
        <ErrorBox error={presetsRes.error} onRetry={presetsRes.reload} />
      ) : presets.length === 0 ? (
        <Empty title="暂无可用演示预设" hint="后端未配置任何演示记忆库预设。" />
      ) : (
        <>
          <div className="space-y-2" role="radiogroup" aria-label="选择演示库预设">
            {presets.map((p) => {
              const checked = activePreset?.id === p.id;
              return (
                <label
                  key={p.id}
                  className={`block cursor-pointer rounded-md border p-3 transition-colors ${
                    checked ? "border-accent bg-accent-soft/45" : "border-line bg-bg/40 hover:bg-subtle/50"
                  }`}
                >
                  <div className="flex items-start gap-2.5">
                    <input
                      type="radio"
                      name="demo-preset"
                      value={p.id}
                      checked={checked}
                      disabled={submitting}
                      onChange={() => setSelectedId(p.id)}
                      className="mt-1"
                    />
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-[13.5px] font-semibold text-ink">{p.name}</span>
                        <span className="text-[11.5px] text-muted tabular-nums">
                          {p.memory_count} 条记忆 · {p.edge_count} 条关联边
                        </span>
                      </div>
                      <p className="text-[12.5px] leading-relaxed text-muted">{p.description}</p>
                    </div>
                  </div>
                </label>
              );
            })}
          </div>

          <div className="space-y-1.5 border-t border-line pt-3">
            <span className="label">导入模式</span>
            <div className="space-y-1.5" role="radiogroup" aria-label="导入模式">
              <label className="flex cursor-pointer items-start gap-2 rounded-md border border-line bg-surface px-3 py-2 text-[13px]">
                <input
                  type="radio"
                  name="load-mode"
                  value="replace"
                  checked={mode === "replace"}
                  disabled={submitting}
                  onChange={() => setMode("replace")}
                  className="mt-0.5"
                />
                <span>
                  <b className="font-medium">替换当前库（推荐复试前重置）</b>
                  <span className="block text-[11.5px] text-muted">清空现有记忆后载入完整演示记忆与多跳图谱结构</span>
                </span>
              </label>
              <label className="flex cursor-pointer items-start gap-2 rounded-md border border-line bg-surface px-3 py-2 text-[13px]">
                <input
                  type="radio"
                  name="load-mode"
                  value="append"
                  checked={mode === "append"}
                  disabled={submitting}
                  onChange={() => setMode("append")}
                  className="mt-0.5"
                />
                <span>
                  <b className="font-medium">追加导入</b>
                  <span className="block text-[11.5px] text-muted">保留现有记忆，将演示记忆与边增量写入当前库</span>
                </span>
              </label>
            </div>
          </div>

          {submitErr !== null && <ErrorBox error={submitErr} />}
        </>
      )}
    </Modal>
  );
}

function ResetLibraryDialog({ onClose, onDone }: { onClose: () => void; onDone: (msg: string) => void }) {
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<unknown>(null);

  const go = async () => {
    if (!confirmed || busy) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await api.resetDemo();
      onDone(`已清空记忆库：清理 ${res.cleared_memories} 条记忆与 ${res.cleared_conversations} 个会话`);
    } catch (e) {
      setErr(e);
      setBusy(false);
    }
  };

  const is404 = err instanceof ApiError && err.status === 404;

  return (
    <Modal
      title="清空记忆库"
      onClose={() => !busy && onClose()}
      footer={
        <>
          <button type="button" className="btn" disabled={busy} onClick={onClose}>
            取消
          </button>
          <button type="button" className="btn btn-danger-solid" disabled={!confirmed || busy} onClick={() => void go()}>
            {busy ? "清空中…" : "确认彻底清空"}
          </button>
        </>
      }
    >
      <div className="flex items-start gap-2.5 rounded-md border border-danger/40 bg-danger/10 p-3 text-[13px] leading-relaxed text-danger">
        <AlertTriangle size={16} className="mt-0.5 shrink-0" aria-hidden />
        <div>
          <p className="font-semibold">高危操作警告</p>
          <p className="mt-0.5">
            此操作将永久清空当前全部记忆（情景、语义与已归档）、图谱关联边以及历史对话会话，且无法撤销。
          </p>
        </div>
      </div>

      <label className="flex cursor-pointer items-start gap-2 rounded-md border border-line bg-bg/50 p-2.5 text-[13px]">
        <input
          type="checkbox"
          checked={confirmed}
          disabled={busy}
          onChange={(e) => setConfirmed(e.target.checked)}
          className="mt-0.5"
        />
        <span>我已确认清空当前全部记忆与会话历史</span>
      </label>

      {is404 ? (
        <div role="alert" className="rounded-md border border-warn/35 bg-warn/10 p-2.5 text-[12.5px] text-warn">
          当前后端尚未启用清空接口（POST /api/demo/reset 返回 404），请重启至 v2.0 后端后再试。
        </div>
      ) : (
        err !== null && <ErrorBox error={err} />
      )}
    </Modal>
  );
}

function EditDialog({ mem, onClose, onDone }: { mem: MemoryView | null; onClose: () => void; onDone: (msg: string) => void }) {
  const ownerTags = (mem?.tags ?? []).filter((t) => t.startsWith("conv:"));
  const [content, setContent] = useState(mem?.content ?? "");
  const [importance, setImportance] = useState(mem?.importance ?? 5);
  const [tags, setTags] = useState((mem?.tags ?? []).filter((t) => !t.startsWith("conv:")).join(", "));
  const [layer, setLayer] = useState<Layer>(mem?.layer ?? "episodic");
  const [err, setErr] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const submit = async () => {
    const tagList = Array.from(new Set(tags.split(/[,，]/).map((t) => t.trim()).filter(Boolean)));
    if (tagList.length > 50) {
      setErr("标签数量不能超过 50 个");
      return;
    }
    if (tagList.some((t) => t.startsWith("conv:"))) {
      setErr("标签不能以 conv: 开头（该前缀为系统保留的会话归属标签）");
      return;
    }
    if (tagList.some((t) => t.includes("|"))) {
      setErr("标签中不能包含竖线字符 |");
      return;
    }
    if (tagList.some((t) => t.length > 80)) {
      setErr("单个标签长度不能超过 80 个字符");
      return;
    }
    setSaving(true);
    setErr(null);
    try {
      if (mem) await api.patchMemory(mem.id, { content: content.trim(), importance, tags: tagList, layer });
      else await api.createMemory({ content: content.trim(), importance, tags: tagList, layer });
      onDone(mem ? "已保存修改" : "已新增 1 条记忆");
    } catch (e) {
      setErr((e as Error).message);
      setSaving(false);
    }
  };
  return (
    <Modal
      title={mem ? "编辑记忆" : "新增记忆"}
      onClose={() => !saving && onClose()}
      footer={
        <>
          <button type="button" className="btn" disabled={saving} onClick={onClose}>
            取消
          </button>
          <button type="button" className="btn btn-primary" disabled={!content.trim() || saving} onClick={() => void submit()}>
            {saving ? "保存中…" : "保存"}
          </button>
        </>
      }
    >
      <Field label="内容">
        <textarea className="input min-h-[90px]" value={content} onChange={(e) => setContent(e.target.value)} maxLength={8000} disabled={saving} />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <Field label={`重要度（${importance}）`}>
          <input
            type="range"
            min={1}
            max={10}
            step={0.5}
            value={importance}
            onChange={(e) => setImportance(Number(e.target.value))}
            className="w-full"
            disabled={saving}
          />
        </Field>
        <Field label="层级">
          <select className="input" value={layer} onChange={(e) => setLayer(e.target.value as Layer)} disabled={saving}>
            <option value="episodic">情景记忆</option>
            <option value="semantic">语义记忆</option>
          </select>
        </Field>
      </div>
      <Field label="标签" hint="用逗号分隔，不支持 | 或 conv: 前缀">
        <input className="input" value={tags} onChange={(e) => setTags(e.target.value)} disabled={saving} />
      </Field>
      {ownerTags.length > 0 && (
        <p className="rounded-md bg-subtle px-2.5 py-1.5 text-[11.5px] text-muted">
          系统保留会话归属：{ownerTags.join(", ")}（保存时自动保留）
        </p>
      )}
      {err && <ErrorBox error={new Error(err)} />}
    </Modal>
  );
}

function ScanDialog({ onClose, onDone }: { onClose: () => void; onDone: (msg?: string) => void }) {
  const [threshold, setThreshold] = useState(0.2);
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<ArchiveResult | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    api
      .getConfig(ac.signal)
      .then((c) => {
        const th = c.forgetting?.archive_threshold;
        if (typeof th === "number" && th >= 0 && th <= 1) setThreshold(th);
      })
      .catch(() => undefined);
    return () => ac.abort();
  }, []);

  const go = async () => {
    setBusy(true);
    setErr(null);
    try {
      setRes(await api.archiveScan(threshold));
    } catch (e) {
      setErr((e as Error).message);
    }
    setBusy(false);
  };
  return (
    <Modal
      title="遗忘归档扫描"
      onClose={() => (!busy ? (res ? onDone(`扫描完成：归档 ${res.archived} 条`) : onClose()) : undefined)}
      footer={
        res ? (
          <button type="button" className="btn btn-primary" onClick={() => onDone(`扫描完成：归档 ${res.archived} 条`)}>
            完成
          </button>
        ) : (
          <>
            <button type="button" className="btn" disabled={busy} onClick={onClose}>
              取消
            </button>
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void go()}>
              {busy ? "扫描中…" : "开始扫描"}
            </button>
          </>
        )
      }
    >
      <p className="text-[13px] text-muted">可提取度 R 低于阈值的记忆将被移入归档区（可恢复）。</p>
      <Field label={`阈值 θ（${threshold.toFixed(2)}）`}>
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={threshold}
          onChange={(e) => setThreshold(Number(e.target.value))}
          className="w-full"
          disabled={!!res || busy}
        />
      </Field>
      {err && <ErrorBox error={new Error(err)} />}
      {res && (
        <div className="rounded-md bg-subtle p-3 text-[13px]" role="status">
          扫描 {res.scanned} 条，归档 <b>{res.archived}</b> 条（阈值 {res.threshold}）。
        </div>
      )}
    </Modal>
  );
}

function DistillDialog({ onClose, onDone }: { onClose: () => void; onDone: (msg?: string) => void }) {
  const [ageStr, setAgeStr] = useState("30");
  const [sizeStr, setSizeStr] = useState("5");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<DistillResult | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const age = Number(ageStr);
  const size = Number(sizeStr);
  const valid =
    ageStr.trim() !== "" &&
    Number.isFinite(age) &&
    age >= 0 &&
    age <= 36500 &&
    sizeStr.trim() !== "" &&
    Number.isInteger(size) &&
    size >= 1 &&
    size <= 200;

  const go = async () => {
    if (!valid) {
      setErr("请输入有效范围：最小年龄 0–36500 天，最小簇大小 1–200 的整数");
      return;
    }
    setBusy(true);
    setErr(null);
    try {
      setRes(await api.distill(age, size));
    } catch (e) {
      setErr((e as Error).message);
    }
    setBusy(false);
  };
  const finish = () => onDone(res ? `蒸馏完成：生成 ${res.written} 条语义记忆` : undefined);
  return (
    <Modal
      title="情景 → 语义蒸馏"
      onClose={() => (!busy ? (res ? finish() : onClose()) : undefined)}
      footer={
        res ? (
          <button type="button" className="btn btn-primary" onClick={finish}>
            完成
          </button>
        ) : (
          <>
            <button type="button" className="btn" disabled={busy} onClick={onClose}>
              取消
            </button>
            <button type="button" className="btn btn-primary" disabled={busy || !valid} onClick={() => void go()}>
              {busy ? "蒸馏中…（调用模型）" : "开始蒸馏"}
            </button>
          </>
        )
      }
    >
      <p className="text-[13px] text-muted">将足够旧的情景记忆聚类，并由模型归纳为语义记忆。</p>
      <div className="grid grid-cols-2 gap-3">
        <Field label="最小记忆年龄（天）" hint="范围 0–36500">
          <input
            className="input"
            type="number"
            min={0}
            max={36500}
            value={ageStr}
            onChange={(e) => setAgeStr(e.target.value)}
            disabled={!!res || busy}
          />
        </Field>
        <Field label="最小簇大小" hint="范围 1–200 的整数">
          <input
            className="input"
            type="number"
            min={1}
            max={200}
            step={1}
            value={sizeStr}
            onChange={(e) => setSizeStr(e.target.value)}
            disabled={!!res || busy}
          />
        </Field>
      </div>
      {err && <ErrorBox error={new Error(err)} />}
      {res && (
        <div className="space-y-2 text-[13px]" role="status">
          <p>
            候选 {res.candidates} 条 · 形成 {res.clusters} 个簇 · 写入 <b>{res.written}</b> 条语义记忆
          </p>
          {res.memories.map((m) => (
            <div key={m.id} className="rounded-md bg-subtle p-2">
              <p>{m.content}</p>
              {m.tags.length > 0 && (
                <div className="mt-1 flex flex-wrap gap-1">
                  {m.tags.map((t) => (
                    <span key={t} className="rounded bg-surface px-1.5 text-[11px] text-muted">
                      {t}
                    </span>
                  ))}
                </div>
              )}
              <p className="mt-1 text-[11.5px] text-muted">来源 {m.source_ids.length} 条情景记忆</p>
            </div>
          ))}
        </div>
      )}
    </Modal>
  );
}
