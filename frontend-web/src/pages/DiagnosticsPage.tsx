import { useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { api } from "../api/client";
import type { RetrievalResponse, Signal, Weights } from "../types/api";
import { useDebounced } from "../hooks/hooks";
import { Empty, ErrorBox, HitCard, Loading, SIGNALS } from "../components/ui";

const SIGNAL_NAME: Record<string, Signal> = { alpha: "semantic", beta: "recency", gamma: "importance", delta: "graph_activation", epsilon: "bm25" };
const ALL_SIGNALS: Signal[] = ["semantic", "recency", "importance", "graph_activation", "bm25"];
const WKEYS = ["alpha", "beta", "gamma", "delta", "epsilon"] as const;
const DEFAULT: Weights = { alpha: 0.3, beta: 0.2, gamma: 0.15, delta: 0.15, epsilon: 0.2 };

function sameWeights(a: Weights, b: Weights): boolean {
  return WKEYS.every((k) => Math.abs(a[k] - b[k]) < 1e-6);
}

export default function DiagnosticsPage() {
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [base, setBase] = useState<Weights>(DEFAULT);
  const [baseOff, setBaseOff] = useState<Signal[]>([]);
  const [weights, setWeights] = useState<Weights>(DEFAULT);
  const [off, setOff] = useState<Signal[]>([]);
  const [finalK, setFinalK] = useState(5);
  const [res, setRes] = useState<RetrievalResponse | null>(null);
  const [baseRank, setBaseRank] = useState<Record<string, number>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [tick, setTick] = useState(0);
  const baseCacheRef = useRef<{ key: string; ranks: Record<string, number> } | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    api
      .getConfig(ac.signal)
      .then((c) => {
        const w = c.weights as unknown as Weights;
        if (WKEYS.every((k) => typeof w[k] === "number")) {
          setBase(w);
          setWeights(w);
        }
        if (Array.isArray(c.enabled_signals)) {
          const disabled = ALL_SIGNALS.filter((s) => !c.enabled_signals.includes(s));
          setBaseOff(disabled);
          setOff(disabled);
        }
      })
      .catch(() => undefined);
    return () => ac.abort();
  }, []);

  const dep = useDebounced(JSON.stringify([weights, off, finalK]), 350);
  useEffect(() => {
    if (!submitted) return;
    const ac = new AbortController();
    setLoading(true);
    const common = { query: submitted, final_k: finalK, top_k: Math.max(finalK * 3, 20) };
    const activeSum = WKEYS.reduce((s, k) => s + (off.includes(SIGNAL_NAME[k]) ? 0 : weights[k]), 0);
    const isBaseline = sameWeights(weights, base) && off.length === baseOff.length && off.every((s) => baseOff.includes(s));
    const cacheKey = `${submitted}\0${finalK}\0${JSON.stringify(base)}\0${baseOff.join(",")}`;
    (async () => {
      try {
        if (activeSum <= 0) throw new Error("至少需要一个开启信号的权重大于 0");
        if (isBaseline) {
          const cur = await api.search({ ...common, weights, disable_signals: off }, ac.signal);
          const ranks = Object.fromEntries(cur.results.map((h, i) => [h.id, i + 1]));
          baseCacheRef.current = { key: cacheKey, ranks };
          setRes(cur);
          setBaseRank(ranks);
        } else if (baseCacheRef.current?.key === cacheKey && tick === 0) {
          const cur = await api.search({ ...common, weights, disable_signals: off }, ac.signal);
          setRes(cur);
          setBaseRank(baseCacheRef.current.ranks);
        } else {
          const [cur, ref] = await Promise.all([
            api.search({ ...common, weights, disable_signals: off }, ac.signal),
            api.search({ ...common, weights: base, disable_signals: baseOff }, ac.signal),
          ]);
          const ranks = Object.fromEntries(ref.results.map((h, i) => [h.id, i + 1]));
          baseCacheRef.current = { key: cacheKey, ranks };
          setRes(cur);
          setBaseRank(ranks);
        }
        setError(null);
      } catch (e) {
        if ((e as Error).name !== "AbortError") setError(e);
      } finally {
        if (!ac.signal.aborted) setLoading(false);
      }
    })();
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [submitted, dep, tick]);

  const run = () => {
    const q = query.trim();
    if (!q) return;
    baseCacheRef.current = null;
    if (q === submitted) setTick((t) => t + 1);
    setSubmitted(q);
  };
  const activeTotal = WKEYS.reduce((s, k) => s + (off.includes(SIGNAL_NAME[k]) ? 0 : weights[k]), 0);
  const eff = res?.effective_weights;

  return (
    <div className="flex h-full flex-col overflow-y-auto md:flex-row md:overflow-hidden">
      <section className="w-full shrink-0 space-y-4 border-b border-line bg-surface p-4 md:w-80 md:overflow-y-auto md:border-b-0 md:border-r" aria-label="检索参数">
        <h1 className="text-[14px] font-semibold">五信号检索诊断</h1>
        <p className="text-[12.5px] text-muted">无副作用检索：不会更新召回次数或写入记忆。调整权重或关闭信号，对比排名变化。</p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
          className="space-y-2"
        >
          <label className="label" htmlFor="q">
            查询
          </label>
          <input id="q" className="input" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="例如：我喜欢吃什么" />
          <div className="flex items-center gap-2">
            <label className="label" htmlFor="k">
              返回条数
            </label>
            <input id="k" type="number" className="input !w-16" min={1} max={20} value={finalK} onChange={(e) => setFinalK(Math.min(20, Math.max(1, Number(e.target.value) || 1)))} />
            <button type="submit" className="btn btn-primary ml-auto" disabled={!query.trim() || activeTotal <= 0}>
              检索
            </button>
          </div>
        </form>

        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-[13px] font-semibold">信号权重</h2>
            <button
              className="btn btn-ghost !px-1.5 !py-0.5 text-[12px]"
              onClick={() => {
                setWeights(base);
                setOff(baseOff);
              }}
            >
              <RotateCcw size={12} /> 重置
            </button>
          </div>
          {activeTotal <= 0 && (
            <p role="alert" className="rounded-md bg-danger/10 px-2.5 py-1.5 text-[12px] text-danger">
              至少需要一个开启信号的权重大于 0
            </p>
          )}
          {WKEYS.map((k, i) => {
            const s = SIGNALS[i];
            const sig = SIGNAL_NAME[k];
            const disabled = off.includes(sig);
            const effPct = !disabled && activeTotal > 0 ? ((weights[k] / activeTotal) * 100).toFixed(0) : "0";
            return (
              <div key={k} className={disabled ? "opacity-55" : ""}>
                <div className="flex items-center justify-between text-[12.5px]">
                  <label htmlFor={`w-${k}`}>
                    {s.sym} {s.label}
                  </label>
                  <span className="tabular-nums text-muted">
                    {weights[k].toFixed(2)}
                    {disabled ? " · 已关闭" : ` · ${effPct}%`}
                  </span>
                </div>
                <input
                  id={`w-${k}`}
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={weights[k]}
                  disabled={disabled}
                  className="w-full"
                  onChange={(e) => setWeights((w) => ({ ...w, [k]: Number(e.target.value) }))}
                />
                <label className="flex items-center gap-1.5 text-[12px] text-muted">
                  <input type="checkbox" checked={disabled} onChange={(e) => setOff((o) => (e.target.checked ? [...o, sig] : o.filter((x) => x !== sig)))} />
                  消融（关闭此信号）
                </label>
              </div>
            );
          })}
        </div>
      </section>

      <section className="min-w-0 flex-1 p-4 md:overflow-y-auto" aria-label="检索结果" aria-live="polite">
        {!submitted ? (
          <Empty title="输入查询开始诊断" hint="结果会显示每条记忆的综合得分、各信号分项与排名相对默认权重的变化。" />
        ) : error ? (
          <ErrorBox error={error} onRetry={() => setTick((t) => t + 1)} />
        ) : !res ? (
          <Loading rows={4} />
        ) : (
          <div className={`mx-auto max-w-3xl space-y-3 ${loading ? "opacity-60" : ""}`}>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12.5px] text-muted">
              <span>
                查询「{submitted}」· {res.results.length} 条结果
              </span>
              {eff && (
                <span title="归一化后实际生效的权重" className="tabular-nums">
                  生效权重：{WKEYS.map((k, i) => `${SIGNALS[i].sym}${((eff[k] ?? eff[SIGNAL_NAME[k]] ?? 0) * 100).toFixed(0)}%`).join(" ")}
                </span>
              )}
            </div>
            {res.results.length === 0 ? (
              <Empty title="没有检索到记忆" hint="记忆库可能为空，或所有记忆得分均过低。" />
            ) : (
              res.results.map((h, i) => {
                const prev = baseRank[h.id];
                const delta = prev === undefined ? null : prev - (i + 1);
                return (
                  <div key={h.id}>
                    <HitCard hit={h} rank={i + 1} weights={eff ? Object.fromEntries(WKEYS.map((k) => [k, eff[k] ?? eff[SIGNAL_NAME[k]]])) : undefined} />
                    <div className="mt-1 text-right text-[11.5px] text-muted">
                      {delta === null ? "默认权重下不在前列（新进入）" : delta === 0 ? "排名与默认权重一致" : delta > 0 ? `▲ 较默认权重上升 ${delta} 位` : `▼ 较默认权重下降 ${-delta} 位`}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        )}
      </section>
    </div>
  );
}
