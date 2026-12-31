import { useEffect, useRef, type ReactNode } from "react";
import { AlertCircle, Inbox, X } from "lucide-react";
import type { Hit, Layer } from "../types/api";

export const LAYER_LABEL: Record<string, string> = { episodic: "情景", semantic: "语义", archived: "已归档" };
const LAYER_CLASS: Record<string, string> = {
  episodic: "text-episodic bg-episodic/10",
  semantic: "text-semantic bg-semantic/10",
  archived: "text-archived bg-archived/15",
};

export function LayerBadge({ layer, archived }: { layer: Layer | string; archived?: boolean }) {
  const key = archived ? "archived" : layer;
  const label = archived && layer !== "archived" && LAYER_LABEL[layer] ? `已归档 · ${LAYER_LABEL[layer]}` : LAYER_LABEL[key] ?? key;
  return <span className={`inline-block whitespace-nowrap rounded px-1.5 py-0.5 text-[11px] font-medium ${LAYER_CLASS[key] ?? ""}`}>{label}</span>;
}

export const SIGNALS = [
  { key: "sim", label: "语义", sym: "α", wkey: "alpha" },
  { key: "recency", label: "时间", sym: "β", wkey: "beta" },
  { key: "imp", label: "重要", sym: "γ", wkey: "gamma" },
  { key: "act", label: "图激活", sym: "δ", wkey: "delta" },
  { key: "bm25", label: "BM25", sym: "ε", wkey: "epsilon" },
] as const;

export function SignalBars({ hit, weights }: { hit: Hit; weights?: Record<string, number> }) {
  return (
    <div className="space-y-1" role="list" aria-label="五信号得分">
      {SIGNALS.map((s) => {
        const v = hit[s.key];
        const w = weights?.[s.wkey];
        return (
          <div key={s.key} role="listitem" className="grid grid-cols-[4.6rem_1fr_2.6rem] items-center gap-2 text-[12px]">
            <span className="whitespace-nowrap text-muted">
              {s.label}
              {w !== undefined && <span className="ml-0.5 opacity-60">{(w * 100).toFixed(0)}%</span>}
            </span>
            <div className="h-1.5 overflow-hidden rounded-full bg-subtle">
              <div className="h-full rounded-full bg-accent" style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%` }} />
            </div>
            <span className="text-right tabular-nums">{v.toFixed(2)}</span>
          </div>
        );
      })}
    </div>
  );
}

export function RetrievabilityBar({ value }: { value: number }) {
  const clamped = Math.max(0, Math.min(1, value));
  const color = clamped >= 0.6 ? "bg-ok" : clamped >= 0.3 ? "bg-warn" : "bg-danger";
  return (
    <div className="flex items-center gap-1.5" title={`可提取度 R = ${clamped.toFixed(3)}`}>
      <div className="h-1.5 w-14 overflow-hidden rounded-full bg-subtle">
        <div className={`h-full ${color}`} style={{ width: `${clamped * 100}%` }} />
      </div>
      <span className="tabular-nums text-[12px]">{clamped.toFixed(2)}</span>
    </div>
  );
}

export function HitCard({ hit, rank, weights }: { hit: Hit; rank?: number; weights?: Record<string, number> }) {
  return (
    <article className="card p-3">
      <header className="mb-1.5 flex items-center gap-2">
        {rank !== undefined && <span className="text-[12px] font-semibold text-muted">#{rank}</span>}
        <LayerBadge layer={hit.layer} />
        <span className="ml-auto text-[13px] font-semibold tabular-nums" title="综合得分">
          {hit.score.toFixed(3)}
        </span>
      </header>
      <p className="mb-2 line-clamp-3 text-[13px] leading-relaxed">{hit.content}</p>
      <SignalBars hit={hit} weights={weights} />
      <footer className="mt-2 flex flex-wrap gap-x-3 gap-y-0.5 text-[11.5px] text-muted">
        <span>图跳数 {hit.graph_hops >= 0 ? hit.graph_hops : "—"}</span>
        <span>距上次回忆 {Math.max(0, hit.days_since_recall).toFixed(1)} 天</span>
        <span>R {Math.max(0, Math.min(1, hit.retrievability)).toFixed(2)}</span>
      </footer>
    </article>
  );
}

export function Loading({ rows = 3 }: { rows?: number }) {
  return (
    <div className="space-y-2" aria-busy="true" aria-label="加载中">
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="skeleton h-14" />
      ))}
    </div>
  );
}

export function Empty({ title, hint, action }: { title: string; hint?: string; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 py-10 text-center text-muted">
      <Inbox size={28} aria-hidden />
      <p className="text-[14px] font-medium text-ink">{title}</p>
      {hint && <p className="max-w-xs text-[12.5px]">{hint}</p>}
      {action}
    </div>
  );
}

export function ErrorBox({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const msg = error instanceof Error ? error.message : String(error);
  return (
    <div role="alert" className="flex items-start gap-2 rounded-md border border-danger/40 bg-danger/10 p-3 text-[13px]">
      <AlertCircle size={16} className="mt-0.5 shrink-0 text-danger" aria-hidden />
      <div className="flex-1">
        <p className="text-danger">{msg}</p>
      </div>
      {onRetry && (
        <button className="btn" onClick={onRetry}>
          重试
        </button>
      )}
    </div>
  );
}

export function Modal({ title, onClose, children, footer }: { title: string; onClose: () => void; children: ReactNode; footer?: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && closeRef.current();
    document.addEventListener("keydown", onKey);
    ref.current?.querySelector<HTMLElement>("input,textarea,select,button")?.focus();
    return () => {
      document.removeEventListener("keydown", onKey);
      prev?.focus();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={ref} role="dialog" aria-modal="true" aria-label={title} className="card w-full max-w-lg shadow-xl">
        <div className="flex items-center justify-between border-b border-line px-4 py-3">
          <h2 className="text-[15px] font-semibold">{title}</h2>
          <button className="btn btn-ghost !p-1" onClick={onClose} aria-label="关闭">
            <X size={16} />
          </button>
        </div>
        <div className="max-h-[70vh] space-y-3 overflow-y-auto p-4">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-line px-4 py-3">{footer}</div>}
      </div>
    </div>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="block space-y-1">
      <span className="label">{label}</span>
      {children}
      {hint && <span className="block text-[11.5px] text-muted">{hint}</span>}
    </label>
  );
}

export function fmtTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}
