import { useEffect, useState } from "react";
import { Archive, Layers, Pencil, Plus, RotateCcw, Search, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type { ArchiveResult, DistillResult, FilterLayer, Layer, MemoryView, SortField } from "../types/api";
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
const isArchived = (m: MemoryView) => m.status.toLowerCase().includes("archiv");

type Dialog =
  | { kind: "edit"; mem: MemoryView | null }
  | { kind: "scan" }
  | { kind: "distill" }
  | { kind: "delete"; mem: MemoryView }
  | null;

export default function MemoriesPage() {
  const refreshHealth = useRefreshHealth();
  const [layer, setLayer] = useState<FilterLayer>("all");
  const [search, setSearch] = useState("");
  const [tag, setTag] = useState("");
  const [minImp, setMinImp] = useState(1);
  const [sort, setSort] = useState<SortField>("timestamp");
  const [offset, setOffset] = useState(0);
  const [dialog, setDialog] = useState<Dialog>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [mutatingId, setMutatingId] = useState<string | null>(null);
  const dSearch = useDebounced(search);
  const dTag = useDebounced(tag);

  const list = useAsync(
    (signal) =>
      api.listMemories({ layer, search: dSearch, tag: dTag, min_importance: minImp > 1 ? minImp : undefined, sort_by: sort, limit: PAGE, offset }, signal),
    [layer, dSearch, dTag, minImp, sort, offset],
  );
  const stats = useAsync((signal) => api.health(signal), [list.data]);
  const c = stats.data?.counts ?? {};
  const total = (c.episodic ?? 0) + (c.semantic ?? 0) + (c.archived ?? 0);

  useEffect(() => {
    if (list.data && offset > 0 && offset >= list.data.total) {
      setOffset(Math.max(0, Math.floor((list.data.total - 1) / PAGE) * PAGE));
    }
  }, [list.data, offset]);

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
  const reset = <T,>(set: (v: T) => void) => (v: T) => {
    set(v);
    setOffset(0);
  };

  const items = list.data?.items ?? [];
  const totalItems = list.data?.total ?? 0;

  return (
    <div className="flex h-full flex-col">
      <header className="flex flex-wrap items-center gap-2 border-b border-line bg-surface px-4 py-2.5">
        <h1 className="mr-2 text-[14px] font-semibold">记忆库管理</h1>
        <div className="flex flex-wrap gap-3 text-[12.5px] text-muted tabular-nums" aria-label="统计">
          <span>情景 <b className="text-ink">{c.episodic ?? "–"}</b></span>
          <span>语义 <b className="text-ink">{c.semantic ?? "–"}</b></span>
          <span>归档 <b className="text-ink">{c.archived ?? "–"}</b></span>
          <span>总计 <b className="text-ink">{stats.data ? total : "–"}</b></span>
        </div>
        <div className="ml-auto flex flex-wrap gap-2">
          <button className="btn" onClick={() => setDialog({ kind: "distill" })}>
            <Layers size={14} /> 触发语义蒸馏
          </button>
          <button className="btn" onClick={() => setDialog({ kind: "scan" })}>
            <Archive size={14} /> 遗忘归档扫描
          </button>
          <button className="btn btn-primary" onClick={() => setDialog({ kind: "edit", mem: null })}>
            <Plus size={14} /> 新增记忆
          </button>
        </div>
      </header>

      <div className="flex flex-wrap items-end gap-3 border-b border-line px-4 py-2.5">
        <div role="tablist" className="inline-flex overflow-hidden rounded-md border border-line">
          {TABS.map((t) => (
            <button key={t.v} role="tab" aria-selected={layer === t.v} onClick={() => reset(setLayer)(t.v)} className={`px-3 py-1.5 text-[13px] ${layer === t.v ? "bg-accent-solid text-white" : "bg-surface hover:bg-subtle"}`}>
              {t.label}
            </button>
          ))}
        </div>
        <div className="relative">
          <Search size={14} className="absolute left-2.5 top-2.5 text-muted" aria-hidden />
          <input className="input !w-52 !pl-8" placeholder="搜索内容…" aria-label="搜索内容" value={search} onChange={(e) => reset(setSearch)(e.target.value)} />
        </div>
        <input className="input !w-32" placeholder="标签" aria-label="标签筛选" value={tag} onChange={(e) => reset(setTag)(e.target.value)} />
        <label className="flex items-center gap-2 text-[12.5px] text-muted">
          最低重要度 <b className="w-4 text-ink tabular-nums">{minImp}</b>
          <input type="range" min={1} max={10} step={1} value={minImp} onChange={(e) => reset(setMinImp)(Number(e.target.value))} aria-label="最低重要度" />
        </label>
        <label className="flex items-center gap-2 text-[12.5px] text-muted">
          排序
          <select className="input !w-auto" value={sort} onChange={(e) => reset(setSort)(e.target.value as SortField)}>
            {SORTS.map((s) => (
              <option key={s.v} value={s.v}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="flex-1 overflow-auto px-4 py-3">
        {toast && (
          <div role="status" className="mb-3 flex items-center justify-between rounded-md bg-ok/10 px-3 py-2 text-[13px] text-ok">
            {toast}
            <button className="text-[12px] underline" onClick={() => setToast(null)}>关闭</button>
          </div>
        )}
        {actionError && <div className="mb-3"><ErrorBox error={new Error(actionError)} /></div>}
        {list.error ? (
          <ErrorBox error={list.error} onRetry={list.reload} />
        ) : list.loading && !list.data ? (
          <Loading rows={6} />
        ) : items.length === 0 ? (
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
                  <th className="px-2 py-2 font-medium" title="稳定性 S（天）">S</th>
                  <th className="px-2 py-2 font-medium" title="召回次数 n">n</th>
                  <th className="px-2 py-2 font-medium">时间</th>
                  <th className="px-2 py-2 text-right font-medium">操作</th>
                </tr>
              </thead>
              <tbody className={list.loading ? "opacity-60" : ""}>
                {items.map((m) => (
                  <tr key={m.id} className="border-b border-line last:border-0 align-top hover:bg-subtle/50">
                    <td className="max-w-md px-3 py-2">
                      <p className="line-clamp-2">{m.content}</p>
                      {m.tags.length > 0 && (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {m.tags.map((t) => (
                            <span key={t} className="rounded bg-subtle px-1.5 text-[11px] text-muted">{t}</span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="px-2 py-2"><LayerBadge layer={m.layer} archived={isArchived(m)} /></td>
                    <td className="px-2 py-2 tabular-nums">{m.importance.toFixed(1)}</td>
                    <td className="px-2 py-2"><RetrievabilityBar value={m.retrievability} /></td>
                    <td className="px-2 py-2 tabular-nums">{m.stability.toFixed(1)}</td>
                    <td className="px-2 py-2 tabular-nums">{m.recall_count}</td>
                    <td className="whitespace-nowrap px-2 py-2 text-[12px] text-muted">{fmtTime(m.timestamp)}</td>
                    <td className="whitespace-nowrap px-2 py-2 text-right">
                      <button className="btn btn-ghost !p-1.5" aria-label="编辑" title="编辑" disabled={!!mutatingId} onClick={() => setDialog({ kind: "edit", mem: m })}><Pencil size={14} /></button>
                      {isArchived(m) ? (
                        <button className="btn btn-ghost !p-1.5" aria-label="恢复" title="从归档恢复" disabled={!!mutatingId} onClick={() => void run(m.id, () => api.restoreMemory(m.id), "已恢复 1 条记忆")}><RotateCcw size={14} /></button>
                      ) : (
                        <button className="btn btn-ghost !p-1.5" aria-label="归档" title="归档" disabled={!!mutatingId} onClick={() => void run(m.id, () => api.deleteMemory(m.id, false), "已归档 1 条记忆")}><Archive size={14} /></button>
                      )}
                      <button className="btn btn-ghost btn-danger !p-1.5" aria-label="彻底删除" title="彻底删除" disabled={!!mutatingId} onClick={() => setDialog({ kind: "delete", mem: m })}><Trash2 size={14} /></button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {totalItems > 0 && (
        <footer className="flex items-center justify-between border-t border-line bg-surface px-4 py-2 text-[12.5px] text-muted">
          <span className="tabular-nums">
            {offset + 1}–{Math.min(offset + PAGE, totalItems)} / 共 {totalItems} 条
          </span>
          <div className="flex gap-2">
            <button className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>上一页</button>
            <button className="btn" disabled={offset + PAGE >= totalItems} onClick={() => setOffset(offset + PAGE)}>下一页</button>
          </div>
        </footer>
      )}

      {dialog?.kind === "edit" && <EditDialog mem={dialog.mem} onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "scan" && <ScanDialog onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "distill" && <DistillDialog onClose={() => setDialog(null)} onDone={changed} />}
      {dialog?.kind === "delete" && (
        <Modal
          title="彻底删除记忆"
          onClose={() => !mutatingId && setDialog(null)}
          footer={
            <>
              <button className="btn" disabled={!!mutatingId} onClick={() => setDialog(null)}>取消</button>
              <button className="btn btn-danger-solid" disabled={!!mutatingId} onClick={() => void run(dialog.mem.id, () => api.deleteMemory(dialog.mem.id, true), "已彻底删除 1 条记忆")}>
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
          <button className="btn" disabled={saving} onClick={onClose}>取消</button>
          <button className="btn btn-primary" disabled={!content.trim() || saving} onClick={() => void submit()}>{saving ? "保存中…" : "保存"}</button>
        </>
      }
    >
      <Field label="内容">
        <textarea className="input min-h-[90px]" value={content} onChange={(e) => setContent(e.target.value)} maxLength={8000} disabled={saving} />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <Field label={`重要度（${importance}）`}>
          <input type="range" min={1} max={10} step={0.5} value={importance} onChange={(e) => setImportance(Number(e.target.value))} className="w-full" disabled={saving} />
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
          <button className="btn btn-primary" onClick={() => onDone(`扫描完成：归档 ${res.archived} 条`)}>完成</button>
        ) : (
          <>
            <button className="btn" disabled={busy} onClick={onClose}>取消</button>
            <button className="btn btn-primary" disabled={busy} onClick={() => void go()}>{busy ? "扫描中…" : "开始扫描"}</button>
          </>
        )
      }
    >
      <p className="text-[13px] text-muted">可提取度 R 低于阈值的记忆将被移入归档区（可恢复）。</p>
      <Field label={`阈值 θ（${threshold.toFixed(2)}）`}>
        <input type="range" min={0} max={1} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="w-full" disabled={!!res || busy} />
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
  const valid = ageStr.trim() !== "" && Number.isFinite(age) && age >= 0 && age <= 36500 && sizeStr.trim() !== "" && Number.isInteger(size) && size >= 1 && size <= 200;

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
          <button className="btn btn-primary" onClick={finish}>完成</button>
        ) : (
          <>
            <button className="btn" disabled={busy} onClick={onClose}>取消</button>
            <button className="btn btn-primary" disabled={busy || !valid} onClick={() => void go()}>{busy ? "蒸馏中…（调用模型）" : "开始蒸馏"}</button>
          </>
        )
      }
    >
      <p className="text-[13px] text-muted">将足够旧的情景记忆聚类，并由模型归纳为语义记忆。</p>
      <div className="grid grid-cols-2 gap-3">
        <Field label="最小记忆年龄（天）" hint="范围 0–36500">
          <input className="input" type="number" min={0} max={36500} value={ageStr} onChange={(e) => setAgeStr(e.target.value)} disabled={!!res || busy} />
        </Field>
        <Field label="最小簇大小" hint="范围 1–200 的整数">
          <input className="input" type="number" min={1} max={200} step={1} value={sizeStr} onChange={(e) => setSizeStr(e.target.value)} disabled={!!res || busy} />
        </Field>
      </div>
      {err && <ErrorBox error={new Error(err)} />}
      {res && (
        <div className="space-y-2 text-[13px]" role="status">
          <p>候选 {res.candidates} 条 · 形成 {res.clusters} 个簇 · 写入 <b>{res.written}</b> 条语义记忆</p>
          {res.memories.map((m) => (
            <div key={m.id} className="rounded-md bg-subtle p-2">
              <p>{m.content}</p>
              {m.tags.length > 0 && (
                <div className="mt-1 flex flex-wrap gap-1">
                  {m.tags.map((t) => (
                    <span key={t} className="rounded bg-surface px-1.5 text-[11px] text-muted">{t}</span>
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
