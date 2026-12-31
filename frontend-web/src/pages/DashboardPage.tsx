import { useEffect, useMemo, useRef, useState } from "react";
import type { EChartsCoreOption } from "echarts/core";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  FlaskConical,
  Info,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  TrendingUp,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { useRefreshHealth } from "../components/AppShell";
import EChart from "../components/EChart";
import { Empty, ErrorBox, Loading, fmtTime } from "../components/ui";
import { useAsync, useDebounced, useIsDark } from "../hooks/hooks";
import type {
  CategoryMetric,
  Dataset,
  EvalMetrics,
  EvaluationEvolution,
  EvaluationReport,
  EvaluationSummary,
  ForgettingConfig,
} from "../types/api";

type TabId = "forgetting" | "evaluation";
type HeatmapMetric = "mrr" | "recall_at_1" | "recall_at_5";

const DEFAULT_FORGETTING: ForgettingConfig = {
  tau_days: 14,
  recall_boost_factor: 0.3,
  archive_threshold: 0.1,
};
const DEFAULT_DAYS = 90;
const RECALL_COUNTS = "0,1,3,5";

const DATASET_LABELS: Record<string, string> = {
  chinese_longmem: "中文长期记忆基准 (72 问)",
  locomo_official: "官方 LoCoMo 公开子集 (ACL 2024 · 56 问)",
  locomo_official_subset: "官方 LoCoMo 公开子集 (ACL 2024 · 56 问)",
  locomo_subset: "LoCoMo 兼容子集 (28 问)",
  builtin: "内置快速集 (builtin)",
  extended: "扩展集 (extended)",
};

const DATASET_SHORT_LABELS: Record<string, string> = {
  chinese_longmem: "中文长期记忆基准",
  locomo_official: "官方 LoCoMo 公开子集",
  locomo_official_subset: "官方 LoCoMo 公开子集",
  locomo_subset: "LoCoMo 兼容子集",
  builtin: "内置快速集",
  extended: "扩展集",
};

const DATASET_OPTIONS: { value: Dataset; label: string }[] = [
  { value: "chinese_longmem", label: DATASET_LABELS.chinese_longmem },
  { value: "locomo_official", label: DATASET_LABELS.locomo_official },
  { value: "locomo_subset", label: DATASET_LABELS.locomo_subset },
  { value: "builtin", label: DATASET_LABELS.builtin },
  { value: "extended", label: DATASET_LABELS.extended },
];

const OFFICIAL_LOCOMO_BADGE = "ACL 2024 · Snap Research 公开真集";

const METHOD_LABELS: Record<string, string> = {
  ablation_full: "五信号全量",
  hybrid_full: "五信号全量",
  ablation_no_semantic: "去语义 (-α)",
  no_semantic: "去语义 (-α)",
  ablation_no_recency: "去时间 (-β)",
  no_recency: "去时间 (-β)",
  ablation_no_importance: "去重要度 (-γ)",
  no_importance: "去重要度 (-γ)",
  ablation_no_graph: "去图激活 (-δ)",
  no_graph: "去图激活 (-δ)",
  ablation_no_bm25: "去 BM25 (-ε)",
  no_bm25: "去 BM25 (-ε)",
  baseline_vector_only: "纯向量基线",
  baseline_bm25_only: "纯 BM25 基线",
};

const CATEGORY_LABELS: Record<string, string> = {
  semantic: "语义理解",
  temporal: "时间演进",
  importance: "重要度优先",
  multi_hop_graph: "多跳图谱",
  lexical_proper_noun: "专名词汇",
  single_hop: "单跳检索",
  multi_hop: "多跳推理",
  open_domain: "开放域推理",
  adversarial: "对抗不可答",
  commonsense: "常识推理",
  factual: "事实检索",
  knowledge_update: "知识更新",
  preference_evolution: "偏好演化",
  temporal_reasoning: "时序推理",
  cross_session: "跨会话关联",
};

function labelDataset(name?: string): string {
  if (!name) return "未知数据集";
  return DATASET_LABELS[name] ?? name;
}

function labelDatasetShort(name?: string, fallback?: string): string {
  if (name && DATASET_SHORT_LABELS[name]) return DATASET_SHORT_LABELS[name];
  if (fallback) return fallback;
  return name || "未知数据集";
}

function isOfficialLocomo(dataset?: string, reportName?: string): boolean {
  return (
    dataset === "locomo_official" ||
    dataset === "locomo_official_subset" ||
    Boolean(reportName && reportName.includes("locomo_official"))
  );
}

function labelMethod(name?: string): string {
  if (!name) return "未命名";
  return METHOD_LABELS[name] ?? name;
}

function labelCategory(name: string): string {
  if (CATEGORY_LABELS[name]) return CATEGORY_LABELS[name];
  return name.replace(/_/g, " ");
}

function num(v: unknown, fallback = 0): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function pct(v: unknown): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "–";
  return `${(v * 100).toFixed(1)}%`;
}

function fmtDelta(v: unknown): { text: string; tone: "ok" | "danger" | "muted" } {
  if (typeof v !== "number" || !Number.isFinite(v)) return { text: "–", tone: "muted" };
  const sign = v > 0 ? "+" : "";
  const tone = v > 0.0005 ? "ok" : v < -0.0005 ? "danger" : "muted";
  return { text: `${sign}${(v * 100).toFixed(2)}pp`, tone };
}

interface ParsedReport {
  name: string;
  dataset: string;
  timestamp: string;
  numQueries: number;
  metrics: EvalMetrics;
  ablations: EvalMetrics[];
  summary: EvaluationSummary;
  categoryBreakdown: Record<string, CategoryMetric>;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function reportPriority(name: string): number {
  if (name === "ablation_suite_chinese_longmem.json") return 0;
  if (name === "ablation_suite_locomo_official.json") return 1;
  if (name === "ablation_suite_locomo_subset.json") return 2;
  return 3;
}

function parseReport(report: EvaluationReport): ParsedReport | null {
  if (report.status !== "ok" || !report.name.endsWith(".json") || !isRecord(report.data)) return null;
  const raw = report.data;
  const metricsRaw = isRecord(raw.metrics) ? (raw.metrics as EvalMetrics) : (raw as EvalMetrics);
  if (typeof metricsRaw.mrr !== "number" && typeof metricsRaw.recall_at_1 !== "number") return null;

  const ablationsRaw = Array.isArray(raw.ablations)
    ? raw.ablations.filter(isRecord).map((x) => x as EvalMetrics)
    : [];
  const rows = ablationsRaw.length > 0 ? ablationsRaw : [metricsRaw];

  const categoryBreakdown = isRecord(raw.category_breakdown)
    ? (raw.category_breakdown as Record<string, CategoryMetric>)
    : isRecord(metricsRaw.category_breakdown)
      ? (metricsRaw.category_breakdown as Record<string, CategoryMetric>)
      : {};

  const summaryRaw = isRecord(report.summary)
    ? (report.summary as EvaluationSummary)
    : isRecord(raw.summary)
      ? (raw.summary as EvaluationSummary)
      : {};

  const dataset =
    (typeof summaryRaw.dataset === "string" && summaryRaw.dataset) ||
    (typeof raw.dataset === "string" && raw.dataset) ||
    (typeof metricsRaw.dataset_name === "string" && metricsRaw.dataset_name) ||
    "unknown";

  const numQueries =
    num(summaryRaw.num_queries, 0) ||
    num(metricsRaw.num_queries, 0) ||
    num(metricsRaw.total_queries, 0);

  const timestamp =
    (typeof raw.timestamp === "string" && raw.timestamp) ||
    (typeof metricsRaw.timestamp === "string" && metricsRaw.timestamp) ||
    "";

  // 为旧报告补充最优方法与增益兜底
  const bestRow = rows.reduce((best, cur) => (num(cur.mrr) > num(best.mrr) ? cur : best), rows[0]);
  const fullRow = rows.find((r) => r.method_name === "ablation_full" || r.method_name === "hybrid_full") ?? metricsRaw;
  const vecRow = rows.find((r) => r.method_name === "baseline_vector_only");
  const bm25Row = rows.find((r) => r.method_name === "baseline_bm25_only");

  const summary: EvaluationSummary = {
    dataset,
    num_queries: numQueries,
    ablation_count: typeof summaryRaw.ablation_count === "number" ? summaryRaw.ablation_count : rows.length,
    best_method: summaryRaw.best_method ?? bestRow?.method_name ?? metricsRaw.method_name,
    best_mrr: typeof summaryRaw.best_mrr === "number" ? summaryRaw.best_mrr : num(bestRow?.mrr),
    best_recall_at_1: typeof summaryRaw.best_recall_at_1 === "number" ? summaryRaw.best_recall_at_1 : num(bestRow?.recall_at_1),
    categories: Array.isArray(summaryRaw.categories) ? summaryRaw.categories : Object.keys(categoryBreakdown),
    full_vs_vector_mrr_delta:
      typeof summaryRaw.full_vs_vector_mrr_delta === "number"
        ? summaryRaw.full_vs_vector_mrr_delta
        : vecRow
          ? num(fullRow.mrr) - num(vecRow.mrr)
          : undefined,
    full_vs_vector_r1_delta:
      typeof summaryRaw.full_vs_vector_r1_delta === "number"
        ? summaryRaw.full_vs_vector_r1_delta
        : vecRow
          ? num(fullRow.recall_at_1) - num(vecRow.recall_at_1)
          : undefined,
    full_vs_bm25_mrr_delta:
      typeof summaryRaw.full_vs_bm25_mrr_delta === "number"
        ? summaryRaw.full_vs_bm25_mrr_delta
        : bm25Row
          ? num(fullRow.mrr) - num(bm25Row.mrr)
          : undefined,
    full_vs_bm25_r1_delta:
      typeof summaryRaw.full_vs_bm25_r1_delta === "number"
        ? summaryRaw.full_vs_bm25_r1_delta
        : bm25Row
          ? num(fullRow.recall_at_1) - num(bm25Row.recall_at_1)
          : undefined,
  };

  return {
    name: report.name,
    dataset,
    timestamp,
    numQueries,
    metrics: metricsRaw,
    ablations: rows,
    summary,
    categoryBreakdown,
  };
}

export default function DashboardPage() {
  const isDark = useIsDark();
  const refreshHealth = useRefreshHealth();
  const [tab, setTab] = useState<TabId>("forgetting");

  // ---- 板块 A：遗忘曲线实验室状态 ----
  const [tau, setTau] = useState(DEFAULT_FORGETTING.tau_days);
  const [alpha, setAlpha] = useState(DEFAULT_FORGETTING.recall_boost_factor);
  const [theta, setTheta] = useState(DEFAULT_FORGETTING.archive_threshold);
  const [days, setDays] = useState(DEFAULT_DAYS);
  const [runtimeForgetting, setRuntimeForgetting] = useState<ForgettingConfig>(DEFAULT_FORGETTING);
  const [savingConfig, setSavingConfig] = useState(false);
  const [configError, setConfigError] = useState<unknown>(null);
  const [configToast, setConfigToast] = useState<string | null>(null);

  // 初始化读取运行时配置
  useEffect(() => {
    const ac = new AbortController();
    api
      .getConfig(ac.signal)
      .then((cfg) => {
        if (ac.signal.aborted || !cfg.forgetting) return;
        const f = cfg.forgetting;
        setRuntimeForgetting(f);
        setTau(Math.min(90, Math.max(1, f.tau_days)));
        setAlpha(Math.min(1.5, Math.max(0, f.recall_boost_factor)));
        setTheta(Math.min(0.5, Math.max(0.01, f.archive_threshold)));
      })
      .catch(() => undefined);
    return () => ac.abort();
  }, []);

  useEffect(() => {
    if (!configToast) return;
    const t = setTimeout(() => setConfigToast(null), 5000);
    return () => clearTimeout(t);
  }, [configToast]);

  const debouncedSimKey = useDebounced(JSON.stringify({ tau, alpha, theta, days }), 200);
  const simRes = useAsync(
    (signal) => {
      const p = JSON.parse(debouncedSimKey) as { tau: number; alpha: number; theta: number; days: number };
      return api.simulateForgetting(
        {
          tau_days: p.tau,
          recall_boost_factor: p.alpha,
          archive_threshold: p.theta,
          days: p.days,
          recall_counts: RECALL_COUNTS,
        },
        signal,
      );
    },
    [debouncedSimKey],
  );

  const applyForgettingConfig = async () => {
    if (savingConfig) return;
    setSavingConfig(true);
    setConfigError(null);
    try {
      const updated = await api.patchConfig({
        forgetting: { tau_days: tau, recall_boost_factor: alpha, archive_threshold: theta },
      });
      setRuntimeForgetting(updated.forgetting);
      refreshHealth();
      setConfigToast("已同步应用到当前运行时配置（仅内存中生效，不改写 config/memory.yaml）");
    } catch (e) {
      setConfigError(e);
    } finally {
      setSavingConfig(false);
    }
  };

  const resetForgetting = () => {
    setTau(DEFAULT_FORGETTING.tau_days);
    setAlpha(DEFAULT_FORGETTING.recall_boost_factor);
    setTheta(DEFAULT_FORGETTING.archive_threshold);
    setDays(DEFAULT_DAYS);
    setConfigError(null);
  };

  const forgettingDirty =
    Math.abs(tau - runtimeForgetting.tau_days) > 1e-4 ||
    Math.abs(alpha - runtimeForgetting.recall_boost_factor) > 1e-4 ||
    Math.abs(theta - runtimeForgetting.archive_threshold) > 1e-4;

  // ---- 板块 B：消融评测看板状态 ----
  const reportsRes = useAsync((signal) => api.getEvaluationReports(signal), []);
  const [evolution, setEvolution] = useState<EvaluationEvolution | null>(null);
  const [evolutionStatus, setEvolutionStatus] = useState<"idle" | "loading" | "ready" | "unavailable">("idle");
  const [evolutionTick, setEvolutionTick] = useState(0);
  const [selectedEvoDataset, setSelectedEvoDataset] = useState<string>("");

  useEffect(() => {
    if (tab !== "evaluation") return;
    const ac = new AbortController();
    setEvolutionStatus((prev) => (prev === "ready" ? "ready" : "loading"));
    api
      .getEvaluationEvolution(ac.signal)
      .then((res) => {
        if (ac.signal.aborted) return;
        const list = Array.isArray(res?.datasets) ? res.datasets : [];
        if (list.length > 0) {
          setEvolution({ datasets: list });
          setEvolutionStatus("ready");
          setSelectedEvoDataset((cur) => {
            if (cur && list.some((d) => d.dataset === cur)) return cur;
            const preferred = list.find((d) => d.dataset === "chinese_longmem");
            return preferred?.dataset ?? list[0].dataset;
          });
        } else {
          setEvolution({ datasets: [] });
          setEvolutionStatus("unavailable");
        }
      })
      .catch((err) => {
        if ((err as Error)?.name === "AbortError" || ac.signal.aborted) return;
        setEvolution(null);
        setEvolutionStatus("unavailable");
      });
    return () => ac.abort();
  }, [tab, evolutionTick]);

  const activeEvoDataset = useMemo(() => {
    const list = evolution?.datasets ?? [];
    if (!list.length) return null;
    return list.find((d) => d.dataset === selectedEvoDataset) ?? list[0];
  }, [evolution, selectedEvoDataset]);

  const parsedReports = useMemo(() => {
    const rawList = reportsRes.data?.reports ?? [];
    return rawList
      .map(parseReport)
      .filter((x): x is ParsedReport => x !== null)
      .sort((a, b) => {
        const pa = reportPriority(a.name);
        const pb = reportPriority(b.name);
        if (pa !== pb) return pa - pb;
        return b.timestamp.localeCompare(a.timestamp) || b.name.localeCompare(a.name);
      });
  }, [reportsRes.data]);

  const [selectedReportName, setSelectedReportName] = useState<string>("");
  const [heatmapMetric, setHeatmapMetric] = useState<HeatmapMetric>("mrr");

  // 在线沙箱评测状态
  const [evalDataset, setEvalDataset] = useState<Dataset>("builtin");
  const [evalAblation, setEvalAblation] = useState(true);
  const [runningEval, setRunningEval] = useState(false);
  const [evalError, setEvalError] = useState<unknown>(null);
  const [evalToast, setEvalToast] = useState<string | null>(null);
  const pendingSelectRef = useRef<string | null>(null);

  useEffect(() => {
    if (!parsedReports.length) return;
    if (pendingSelectRef.current && parsedReports.some((r) => r.name === pendingSelectRef.current)) {
      setSelectedReportName(pendingSelectRef.current);
      pendingSelectRef.current = null;
      return;
    }
    if (!selectedReportName || !parsedReports.some((r) => r.name === selectedReportName)) {
      setSelectedReportName(parsedReports[0].name);
    }
  }, [parsedReports, selectedReportName]);

  useEffect(() => {
    if (!evalToast) return;
    const t = setTimeout(() => setEvalToast(null), 5000);
    return () => clearTimeout(t);
  }, [evalToast]);

  const activeReport = useMemo(
    () => parsedReports.find((r) => r.name === selectedReportName) ?? parsedReports[0] ?? null,
    [parsedReports, selectedReportName],
  );

  const reportDataset = activeReport?.dataset;
  const hasMatchingEvoDataset = evolution?.datasets.some((item) => item.dataset === reportDataset) ?? false;
  const syncedEvoReportDataset = useRef<string | undefined>(undefined);

  useEffect(() => {
    if (syncedEvoReportDataset.current === reportDataset) return;
    syncedEvoReportDataset.current = undefined;
    if (!reportDataset || !hasMatchingEvoDataset) return;
    syncedEvoReportDataset.current = reportDataset;
    setSelectedEvoDataset(reportDataset);
  }, [reportDataset, hasMatchingEvoDataset]);

  const handleRunEval = async () => {
    if (runningEval) return;
    setRunningEval(true);
    setEvalError(null);
    setEvalToast(null);
    try {
      const result = await api.runEvaluation({ dataset: evalDataset, ablation: evalAblation });
      pendingSelectRef.current = `${result.id}.json`;
      reportsRes.reload();
      setEvolutionTick((t) => t + 1);
      setEvalToast(`隔离沙箱评测已完成：${labelDataset(result.dataset)}（报告 ${result.id}.json）`);
    } catch (e) {
      setEvalError(e);
    } finally {
      setRunningEval(false);
    }
  };

  // ---- 明暗主题 ECharts 配色 ----
  const theme = useMemo(
    () =>
      isDark
        ? {
            ink: "#e8eaee",
            muted: "#9aa1ac",
            line: "#3a3f49",
            splitLine: "#282c34",
            surface: "#1e2127",
            tooltipBg: "#252932",
            curves: ["#f27d7d", "#e6aa46", "#6eaae6", "#50c8a0"],
            bars: ["#8ca0fa", "#50c8a0", "#6eaae6", "#e6aa46"],
            evoLines: ["#8ca0fa", "#c099ff", "#6eaae6", "#e6aa46"],
            threshold: "#f27d7d",
            heatScale: ["#282d38", "#2d4c73", "#2b7a78", "#50c8a0"],
          }
        : {
            ink: "#1f242e",
            muted: "#5c626e",
            line: "#d7d3cb",
            splitLine: "#eceae4",
            surface: "#ffffff",
            tooltipBg: "#ffffff",
            curves: ["#b92d2d", "#a86408", "#2563a0", "#158062"],
            bars: ["#3748a8", "#158062", "#2563a0", "#a86408"],
            evoLines: ["#3748a8", "#7c3aed", "#2563a0", "#a86408"],
            threshold: "#b92d2d",
            heatScale: ["#f2f0eb", "#c7d4f5", "#6084d4", "#274199"],
          },
    [isDark],
  );

  // ---- 板块 A：遗忘曲线 ECharts 配置与跨越天数 ----
  const crossingSummary = useMemo(() => {
    const sim = simRes.data;
    if (!sim) return [];
    return sim.curves.map((c) => {
      const hit = c.points.find((pt) => pt.retrievability < sim.archive_threshold);
      const exactDays =
        sim.archive_threshold > 0 && sim.archive_threshold < 1
          ? -sim.tau_days * c.stability * Math.log(sim.archive_threshold)
          : Infinity;
      const endR = c.points[c.points.length - 1]?.retrievability ?? 0;
      return {
        recallCount: c.recall_count,
        stability: c.stability,
        crossDay: hit ? hit.day : null,
        exactDays,
        endR,
      };
    });
  }, [simRes.data]);

  const forgettingOption = useMemo<EChartsCoreOption>(() => {
    const sim = simRes.data;
    if (!sim) return {};
    const xDays = sim.curves[0]?.points.map((p) => p.day) ?? [];
    return {
      color: theme.curves,
      tooltip: {
        trigger: "axis",
        backgroundColor: theme.tooltipBg,
        borderColor: theme.line,
        textStyle: { color: theme.ink, fontSize: 12 },
        valueFormatter: (val: unknown) => (typeof val === "number" ? val.toFixed(3) : String(val)),
      },
      legend: {
        top: 2,
        textStyle: { color: theme.muted, fontSize: 12 },
      },
      grid: { left: 48, right: 24, top: 50, bottom: 38 },
      xAxis: {
        type: "category",
        name: "间隔天数 Δt",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: theme.muted, fontSize: 11.5 },
        data: xDays,
        axisLine: { lineStyle: { color: theme.line } },
        axisLabel: { color: theme.muted, fontSize: 11 },
      },
      yAxis: {
        type: "value",
        name: "可提取度 R(t)",
        min: 0,
        max: 1,
        nameTextStyle: { color: theme.muted, fontSize: 11.5 },
        axisLabel: { color: theme.muted, fontSize: 11 },
        splitLine: { lineStyle: { color: theme.splitLine } },
      },
      series: sim.curves.map((curve, idx) => ({
        name: `n = ${curve.recall_count} 次 (S=${curve.stability.toFixed(2)})`,
        type: "line",
        smooth: true,
        showSymbol: false,
        lineStyle: { width: 2.2 },
        data: curve.points.map((p) => Number(p.retrievability.toFixed(4))),
        ...(idx === 0
          ? {
              markLine: {
                silent: true,
                symbol: "none",
                lineStyle: { color: theme.threshold, type: "dashed", width: 1.5 },
                label: {
                  formatter: `归档阈值 θ = ${sim.archive_threshold.toFixed(2)}`,
                  position: "insideEndTop",
                  color: theme.threshold,
                  fontSize: 11,
                },
                data: [{ yAxis: sim.archive_threshold }],
              },
            }
          : {}),
      })),
    };
  }, [simRes.data, theme]);

  // ---- 板块 B：科研校准三阶段演进 ECharts 折线图 ----
  const evolutionOption = useMemo<EChartsCoreOption>(() => {
    if (!activeEvoDataset || activeEvoDataset.stages.length < 2) return {};
    const stages = activeEvoDataset.stages;
    const allVals = stages
      .flatMap((s) => [
        num(s.ablation_full_mrr),
        num(s.ablation_no_bm25_mrr),
        num(s.baseline_vector_mrr),
        num(s.baseline_bm25_mrr),
      ])
      .filter((v) => Number.isFinite(v));
    const minVal = allVals.length ? Math.min(...allVals) : 0;
    const maxVal = allVals.length ? Math.max(...allVals) : 1;
    const yMin = Math.max(0, Math.floor((minVal - 0.05) * 10) / 10);
    const yMax = Math.min(1, Math.ceil((maxVal + 0.05) * 10) / 10);
    const safeMin = yMax > yMin ? yMin : 0;
    const safeMax = yMax > yMin ? yMax : 1;

    return {
      color: theme.evoLines,
      tooltip: {
        trigger: "axis",
        backgroundColor: theme.tooltipBg,
        borderColor: theme.line,
        textStyle: { color: theme.ink, fontSize: 12 },
        valueFormatter: (v: unknown) => (typeof v === "number" ? `${(v * 100).toFixed(2)}%` : String(v)),
      },
      legend: {
        top: 2,
        type: "scroll",
        textStyle: { color: theme.muted, fontSize: 12 },
        pageIconColor: theme.muted,
        pageIconInactiveColor: theme.line,
        pageTextStyle: { color: theme.muted, fontSize: 11 },
      },
      grid: { left: 48, right: 20, top: 48, bottom: 44 },
      xAxis: {
        type: "category",
        boundaryGap: true,
        data: stages.map((s) => s.label),
        axisLine: { lineStyle: { color: theme.line } },
        axisLabel: {
          color: theme.muted,
          fontSize: 11,
          interval: 0,
          lineHeight: 15,
          formatter: (val: string) => val.replace("（", "\n（"),
        },
      },
      yAxis: {
        type: "value",
        min: safeMin,
        max: safeMax,
        axisLabel: { color: theme.muted, fontSize: 11, formatter: (v: number) => `${Math.round(v * 100)}%` },
        splitLine: { lineStyle: { color: theme.splitLine } },
      },
      series: [
        {
          name: "五信号全量 MRR",
          type: "line",
          symbol: "circle",
          symbolSize: 8,
          lineStyle: { width: 2.6 },
          data: stages.map((s) => Number(num(s.ablation_full_mrr).toFixed(4))),
        },
        {
          name: "去 BM25 MRR",
          type: "line",
          symbol: "diamond",
          symbolSize: 7,
          lineStyle: { width: 2, type: "dashed" },
          data: stages.map((s) => Number(num(s.ablation_no_bm25_mrr).toFixed(4))),
        },
        {
          name: "纯向量基线 MRR",
          type: "line",
          symbol: "rect",
          symbolSize: 6,
          lineStyle: { width: 2 },
          data: stages.map((s) => Number(num(s.baseline_vector_mrr).toFixed(4))),
        },
        {
          name: "纯 BM25 基线 MRR",
          type: "line",
          symbol: "triangle",
          symbolSize: 7,
          lineStyle: { width: 2 },
          data: stages.map((s) => Number(num(s.baseline_bm25_mrr).toFixed(4))),
        },
      ],
    };
  }, [activeEvoDataset, theme]);

  // ---- 板块 B：8 组消融分组柱状图 ----
  const ablationBarOption = useMemo<EChartsCoreOption>(() => {
    if (!activeReport) return {};
    const rows = activeReport.ablations;
    const labels = rows.map((r) => labelMethod(r.method_name));
    return {
      color: theme.bars,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: theme.tooltipBg,
        borderColor: theme.line,
        textStyle: { color: theme.ink, fontSize: 12 },
        valueFormatter: (v: unknown) => (typeof v === "number" ? `${(v * 100).toFixed(2)}%` : String(v)),
      },
      legend: {
        top: 2,
        textStyle: { color: theme.muted, fontSize: 12 },
      },
      grid: { left: 46, right: 16, top: 54, bottom: 56 },
      xAxis: {
        type: "category",
        data: labels,
        axisLine: { lineStyle: { color: theme.line } },
        axisLabel: { color: theme.muted, fontSize: 11, interval: 0, rotate: rows.length > 4 ? 22 : 0 },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        axisLabel: { color: theme.muted, fontSize: 11, formatter: (v: number) => `${Math.round(v * 100)}%` },
        splitLine: { lineStyle: { color: theme.splitLine } },
      },
      series: [
        { name: "MRR", type: "bar", barMaxWidth: 20, data: rows.map((r) => num(r.mrr)) },
        { name: "R@1", type: "bar", barMaxWidth: 20, data: rows.map((r) => num(r.recall_at_1)) },
        { name: "R@5", type: "bar", barMaxWidth: 20, data: rows.map((r) => num(r.recall_at_5)) },
        { name: "NDCG@5", type: "bar", barMaxWidth: 20, data: rows.map((r) => num(r.ndcg_at_5)) },
      ],
    };
  }, [activeReport, theme]);

  // ---- 板块 B：分维度热力矩阵 ----
  const heatmapData = useMemo(() => {
    if (!activeReport) return null;
    const rowsWithCat = activeReport.ablations.filter(
      (r) => isRecord(r.category_breakdown) && Object.keys(r.category_breakdown).length > 0,
    );
    const sourceRows =
      rowsWithCat.length > 0
        ? rowsWithCat
        : Object.keys(activeReport.categoryBreakdown).length > 0
          ? [{ ...activeReport.metrics, category_breakdown: activeReport.categoryBreakdown }]
          : [];
    if (!sourceRows.length) return null;

    const catSet = new Set<string>();
    for (const r of sourceRows) {
      if (isRecord(r.category_breakdown)) {
        for (const k of Object.keys(r.category_breakdown)) catSet.add(k);
      }
    }
    const categories = Array.from(catSet);
    if (!categories.length) return null;

    const methods = sourceRows.map((r) => labelMethod(r.method_name));
    const points: { value: [number, number, number]; label: { color: string } }[] = [];
    sourceRows.forEach((row, yIdx) => {
      const cb = row.category_breakdown ?? {};
      categories.forEach((cat, xIdx) => {
        const val = Number(num(cb[cat]?.[heatmapMetric], 0).toFixed(4));
        const textColor = isDark
          ? val >= 0.72
            ? "#12161d"
            : "#edf0f5"
          : val >= 0.58
            ? "#ffffff"
            : "#1f242e";
        points.push({ value: [xIdx, yIdx, val], label: { color: textColor } });
      });
    });
    return { categories, methods, points };
  }, [activeReport, heatmapMetric, isDark]);

  const heatmapOption = useMemo<EChartsCoreOption>(() => {
    if (!heatmapData) return {};
    return {
      tooltip: {
        position: "top",
        backgroundColor: theme.tooltipBg,
        borderColor: theme.line,
        textStyle: { color: theme.ink, fontSize: 12 },
        formatter: (params: unknown) => {
          const p = params as { value?: [number, number, number] };
          if (!p.value) return "";
          const [xi, yi, val] = p.value;
          const metricLabel = heatmapMetric === "mrr" ? "MRR" : heatmapMetric === "recall_at_1" ? "R@1" : "R@5";
          return `${heatmapData.methods[yi]}<br/>${labelCategory(heatmapData.categories[xi])}：<b>${(val * 100).toFixed(1)}%</b> (${metricLabel})`;
        },
      },
      grid: { left: 108, right: 20, top: 16, bottom: 56 },
      xAxis: {
        type: "category",
        data: heatmapData.categories.map(labelCategory),
        axisLine: { lineStyle: { color: theme.line } },
        axisLabel: { color: theme.muted, fontSize: 11, interval: 0, rotate: heatmapData.categories.length > 4 ? 16 : 0 },
        splitArea: { show: false },
      },
      yAxis: {
        type: "category",
        data: heatmapData.methods,
        inverse: true,
        axisLine: { lineStyle: { color: theme.line } },
        axisLabel: { color: theme.muted, fontSize: 11 },
        splitArea: { show: false },
      },
      visualMap: {
        min: 0,
        max: 1,
        calculable: false,
        orient: "horizontal",
        left: "center",
        bottom: 4,
        itemWidth: 12,
        itemHeight: 140,
        text: ["1.0", "0.0"],
        textStyle: { color: theme.muted, fontSize: 11 },
        inRange: { color: theme.heatScale },
      },
      series: [
        {
          type: "heatmap",
          data: heatmapData.points,
          label: {
            show: true,
            fontSize: 11,
            fontWeight: 500,
            formatter: (params: unknown) => {
              const p = params as { value?: [number, number, number] };
              return p.value ? p.value[2].toFixed(2) : "";
            },
          },
          itemStyle: {
            borderColor: theme.surface,
            borderWidth: 2,
            borderRadius: 3,
          },
        },
      ],
    };
  }, [heatmapData, heatmapMetric, theme, isDark]);

  // 计算表格每列最大值用于加粗提示
  const bestColumn = useMemo(() => {
    const rows = activeReport?.ablations ?? [];
    const maxOf = (fn: (r: EvalMetrics) => number) =>
      rows.length ? Math.max(...rows.map(fn)) : -1;
    return {
      r1: maxOf((r) => num(r.recall_at_1)),
      r5: maxOf((r) => num(r.recall_at_5)),
      r10: maxOf((r) => num(r.recall_at_10)),
      mrr: maxOf((r) => num(r.mrr)),
      n5: maxOf((r) => num(r.ndcg_at_5)),
      n10: maxOf((r) => num(r.ndcg_at_10)),
    };
  }, [activeReport]);

  return (
    <div className="flex h-full flex-col overflow-y-auto md:overflow-hidden">
      {/* 顶部双 Tab 栏 */}
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line bg-surface px-4 py-2.5">
        <div className="flex items-center gap-2">
          <h1 className="text-[14px] font-semibold">遗忘实验室与评测看板</h1>
        </div>
        <div className="inline-flex max-w-full flex-wrap rounded-md border border-line bg-bg p-0.5" role="tablist" aria-label="看板板块切换">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "forgetting"}
            onClick={() => setTab("forgetting")}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1 text-[12.5px] transition-colors ${
              tab === "forgetting" ? "bg-surface font-medium text-accent shadow-sm" : "text-muted hover:text-ink"
            }`}
          >
            <FlaskConical size={14} aria-hidden /> 艾宾浩斯遗忘曲线实验室
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "evaluation"}
            onClick={() => setTab("evaluation")}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1 text-[12.5px] transition-colors ${
              tab === "evaluation" ? "bg-surface font-medium text-accent shadow-sm" : "text-muted hover:text-ink"
            }`}
          >
            <BarChart3 size={14} aria-hidden /> 五信号消融与基准评测看板
          </button>
        </div>
      </header>

      {/* ==================== 板块 A：艾宾浩斯遗忘曲线实验室 ==================== */}
      {tab === "forgetting" ? (
        <div className="flex min-h-0 flex-1 flex-col md:flex-row">
          {/* 左侧参数控制面板 */}
          <section
            className="w-full shrink-0 space-y-4 border-b border-line bg-surface p-4 md:w-80 md:overflow-y-auto md:border-b-0 md:border-r lg:w-96"
            aria-label="遗忘曲线参数调节"
          >
            {/* 数学公式说明卡 */}
            <div className="rounded-md border border-line bg-bg p-3 text-[12px] leading-relaxed">
              <div className="mb-1.5 flex items-center gap-1.5 font-semibold text-ink">
                <Activity size={14} className="text-accent" aria-hidden /> 艾宾浩斯 R/S 双参数模型
              </div>
              <div className="space-y-1 font-mono text-[12px] text-ink">
                <div>R(t) = exp(−Δt / (τ · S))</div>
                <div>Sₙ = S₀ · (1 + α · n)</div>
              </div>
              <p className="mt-1.5 text-[11.5px] text-muted">
                Δt 为距上次回忆天数，τ 为基础半衰期，α 为每次召回对稳定性 S 的强化系数。当 R(t) &lt; θ 时，记忆在归档扫描中转入归档层。
              </p>
            </div>

            {/* 参数滑块 + 数值输入 */}
            <div className="space-y-3.5">
              {/* tau */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[12.5px]">
                  <label htmlFor="tau-input" className="font-medium">
                    半衰期 τ（天）
                  </label>
                  <input
                    id="tau-input"
                    type="number"
                    min={1}
                    max={90}
                    step={1}
                    value={tau}
                    onChange={(e) => setTau(Math.min(90, Math.max(1, Number(e.target.value) || 1)))}
                    className="input !w-20 !py-0.5 text-right tabular-nums"
                  />
                </div>
                <input
                  type="range"
                  min={1}
                  max={90}
                  step={1}
                  value={tau}
                  aria-label="半衰期 τ 滑块"
                  onChange={(e) => setTau(Number(e.target.value))}
                  className="w-full"
                />
                <div className="flex justify-between text-[11px] text-muted tabular-nums">
                  <span>1 天</span>
                  <span>当前运行值 {runtimeForgetting.tau_days} 天</span>
                  <span>90 天</span>
                </div>
              </div>

              {/* alpha */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[12.5px]">
                  <label htmlFor="alpha-input" className="font-medium">
                    召回强化系数 α
                  </label>
                  <input
                    id="alpha-input"
                    type="number"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={alpha}
                    onChange={(e) => setAlpha(Math.min(1.5, Math.max(0, Number(e.target.value) || 0)))}
                    className="input !w-20 !py-0.5 text-right tabular-nums"
                  />
                </div>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={alpha}
                  aria-label="召回强化系数 α 滑块"
                  onChange={(e) => setAlpha(Number(e.target.value))}
                  className="w-full"
                />
                <div className="flex justify-between text-[11px] text-muted tabular-nums">
                  <span>0.00</span>
                  <span>当前运行值 {runtimeForgetting.recall_boost_factor.toFixed(2)}</span>
                  <span>1.50</span>
                </div>
              </div>

              {/* theta */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[12.5px]">
                  <label htmlFor="theta-input" className="font-medium">
                    归档阈值 θ
                  </label>
                  <input
                    id="theta-input"
                    type="number"
                    min={0.01}
                    max={0.5}
                    step={0.01}
                    value={theta}
                    onChange={(e) => setTheta(Math.min(0.5, Math.max(0.01, Number(e.target.value) || 0.01)))}
                    className="input !w-20 !py-0.5 text-right tabular-nums"
                  />
                </div>
                <input
                  type="range"
                  min={0.01}
                  max={0.5}
                  step={0.01}
                  value={theta}
                  aria-label="归档阈值 θ 滑块"
                  onChange={(e) => setTheta(Number(e.target.value))}
                  className="w-full"
                />
                <div className="flex justify-between text-[11px] text-muted tabular-nums">
                  <span>0.01</span>
                  <span>当前运行值 {runtimeForgetting.archive_threshold.toFixed(2)}</span>
                  <span>0.50</span>
                </div>
              </div>

              {/* days */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[12.5px]">
                  <label htmlFor="days-input" className="font-medium">
                    观察窗口（天）
                  </label>
                  <input
                    id="days-input"
                    type="number"
                    min={30}
                    max={180}
                    step={5}
                    value={days}
                    onChange={(e) => setDays(Math.min(180, Math.max(30, Number(e.target.value) || 30)))}
                    className="input !w-20 !py-0.5 text-right tabular-nums"
                  />
                </div>
                <input
                  type="range"
                  min={30}
                  max={180}
                  step={5}
                  value={days}
                  aria-label="观察窗口天数滑块"
                  onChange={(e) => setDays(Number(e.target.value))}
                  className="w-full"
                />
                <div className="flex justify-between text-[11px] text-muted tabular-nums">
                  <span>30 天</span>
                  <span>{days} 天窗口</span>
                  <span>180 天</span>
                </div>
              </div>
            </div>

            {/* 操作按钮 */}
            <div className="space-y-2 border-t border-line pt-3">
              <button
                type="button"
                className="btn btn-primary w-full"
                disabled={savingConfig}
                onClick={applyForgettingConfig}
              >
                <Save size={14} aria-hidden />
                {savingConfig ? "正在同步配置…" : forgettingDirty ? "同步应用到运行配置" : "同步应用到运行配置（已一致）"}
              </button>
              <button type="button" className="btn w-full" onClick={resetForgetting}>
                <RotateCcw size={13} aria-hidden /> 重置默认参数
              </button>
              <p className="text-[11.5px] leading-relaxed text-muted">
                注：同步操作调用 <code className="rounded bg-subtle px-1">PATCH /api/config/retrieval</code>，仅即时生效于当前后端进程内存，不会改写磁盘 <code className="rounded bg-subtle px-1">config/memory.yaml</code>。
              </p>
            </div>

            {configToast && (
              <div role="status" className="flex items-start gap-2 rounded-md border border-ok/35 bg-ok/10 p-2.5 text-[12px] text-ok">
                <CheckCircle2 size={15} className="mt-0.5 shrink-0" aria-hidden />
                <span className="flex-1">{configToast}</span>
                <button type="button" onClick={() => setConfigToast(null)} aria-label="关闭通知">
                  <X size={13} />
                </button>
              </div>
            )}
            {configError !== null && <ErrorBox error={configError} onRetry={applyForgettingConfig} />}
          </section>

          {/* 右侧曲线展示与跨越天数摘要 */}
          <section className="min-w-0 flex-1 space-y-4 p-4 md:overflow-y-auto" aria-label="遗忘曲线仿真图表">
            {simRes.error ? (
              <ErrorBox error={simRes.error} onRetry={simRes.reload} />
            ) : !simRes.data ? (
              <Loading rows={4} />
            ) : (
              <div className={`mx-auto max-w-5xl space-y-4 ${simRes.loading ? "opacity-75" : ""}`}>
                <div className="card p-4">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-[14px] font-semibold">多召回次数可提取度演化曲线</h2>
                      <p className="text-[12px] text-muted tabular-nums">
                        τ = {simRes.data.tau_days} 天 · α = {simRes.data.recall_boost_factor.toFixed(2)} · θ = {simRes.data.archive_threshold.toFixed(2)} · 窗口 {simRes.data.days} 天
                      </p>
                    </div>
                  </div>
                  <EChart option={forgettingOption} height={360} ariaLabel="艾宾浩斯遗忘曲线仿真折线图" />
                </div>

                {/* 关键跨越天数卡片 */}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  {crossingSummary.map((item, idx) => (
                    <article key={item.recallCount} className="card p-3">
                      <div className="mb-1 flex items-center justify-between text-[12px]">
                        <span className="inline-flex items-center gap-1.5 font-medium">
                          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: theme.curves[idx % theme.curves.length] }} />
                          召回 n = {item.recallCount} 次
                        </span>
                        <span className="tabular-nums text-muted">S = {item.stability.toFixed(2)}</span>
                      </div>
                      <div className="text-[16px] font-semibold tabular-nums text-ink">
                        {item.crossDay !== null ? `第 ${item.crossDay} 天归档` : `> ${simRes.data?.days} 天保持活跃`}
                      </div>
                      <div className="mt-1 flex items-center justify-between text-[11.5px] text-muted tabular-nums">
                        <span>理论阈值日 {Number.isFinite(item.exactDays) ? `${item.exactDays.toFixed(1)}d` : "∞"}</span>
                        <span>期末 R = {item.endR.toFixed(2)}</span>
                      </div>
                    </article>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      ) : (
        /* ==================== 板块 B：五信号消融与基准评测看板 ==================== */
        <div className="min-w-0 flex-1 p-4 md:overflow-y-auto">
          <div className="mx-auto max-w-6xl space-y-4">
            {/* 顶栏：报告选择 + 在线隔离沙箱评测触发 */}
            <section className="card p-3.5 space-y-3" aria-label="评测报告选择与触发">
              <div className="flex flex-wrap items-end gap-3">
                <div className="min-w-0 flex-1 space-y-1">
                  <label htmlFor="report-select" className="label block">
                    已保存评测报告（GET /api/evaluation/reports）
                  </label>
                  <div className="flex items-center gap-1.5">
                    <select
                      id="report-select"
                      className="input min-w-0 flex-1"
                      value={activeReport?.name ?? ""}
                      onChange={(e) => setSelectedReportName(e.target.value)}
                      disabled={!parsedReports.length}
                    >
                      {parsedReports.length === 0 ? (
                        <option value="">暂无有效评测报告</option>
                      ) : (
                        parsedReports.map((r) => (
                          <option key={r.name} value={r.name}>
                            {labelDataset(r.dataset)} · {r.ablations.length > 1 ? `${r.ablations.length}组消融` : labelMethod(r.metrics.method_name)} ({r.name})
                          </option>
                        ))
                      )}
                    </select>
                    <button
                      type="button"
                      className="btn !px-2.5"
                      onClick={() => {
                        reportsRes.reload();
                        setEvolutionTick((t) => t + 1);
                      }}
                      disabled={reportsRes.loading}
                      title="刷新报告列表"
                      aria-label="刷新报告列表"
                    >
                      <RefreshCw size={14} className={reportsRes.loading ? "animate-spin" : ""} />
                    </button>
                  </div>
                </div>

                {/* 在线触发隔离沙箱评测 */}
                <div className="flex flex-wrap items-end gap-2 border-t border-line pt-2.5 lg:border-l lg:border-t-0 lg:pl-3 lg:pt-0">
                  <div className="min-w-0 space-y-1">
                    <label htmlFor="eval-dataset" className="label block">
                      在线隔离沙箱评测
                    </label>
                    <select
                      id="eval-dataset"
                      className="input w-full sm:!w-auto sm:min-w-[210px] max-w-full"
                      value={evalDataset}
                      onChange={(e) => setEvalDataset(e.target.value as Dataset)}
                      disabled={runningEval}
                    >
                      {DATASET_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <label className="flex h-[34px] items-center gap-1.5 rounded-md border border-line bg-bg px-2.5 text-[12.5px] text-ink">
                    <input
                      type="checkbox"
                      checked={evalAblation}
                      onChange={(e) => setEvalAblation(e.target.checked)}
                      disabled={runningEval}
                    />
                    8 组消融
                  </label>
                  <button type="button" className="btn btn-primary h-[34px]" onClick={handleRunEval} disabled={runningEval}>
                    <Play size={13} aria-hidden />
                    {runningEval ? "沙箱运行中…" : "运行隔离评测"}
                  </button>
                </div>
              </div>

              {runningEval && (
                <div role="status" className="flex items-center gap-2 rounded-md border border-accent/35 bg-accent-soft/60 px-3 py-2 text-[12.5px] text-accent">
                  <RefreshCw size={14} className="animate-spin shrink-0" aria-hidden />
                  <span>正在独立临时 Chroma/图谱沙箱中运行 BGE-M3 检索评测（{labelDataset(evalDataset)}），完成后将自动加载最新报告，不影响正式记忆库…</span>
                </div>
              )}
              {evalToast && (
                <div role="status" className="flex items-center justify-between rounded-md border border-ok/35 bg-ok/10 px-3 py-2 text-[12.5px] text-ok">
                  <span>{evalToast}</span>
                  <button type="button" onClick={() => setEvalToast(null)} aria-label="关闭通知">
                    <X size={14} />
                  </button>
                </div>
              )}
              {evalError !== null && <ErrorBox error={evalError} onRetry={handleRunEval} />}
            </section>

            {/* 报告内容区 */}
            {reportsRes.loading && !reportsRes.data ? (
              <Loading rows={5} />
            ) : reportsRes.error ? (
              <ErrorBox error={reportsRes.error} onRetry={reportsRes.reload} />
            ) : !activeReport ? (
              <div className="card p-6">
                <Empty title="暂无可展示的评测报告" hint="请选择上方数据集运行一次隔离沙箱评测，或在 output/evaluations/ 下生成评测 JSON。" />
              </div>
            ) : (
              <>
                {isOfficialLocomo(activeReport.dataset, activeReport.name) && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-accent/25 bg-accent-soft/35 px-3.5 py-2 text-[12px]">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="inline-flex items-center rounded border border-accent/35 bg-surface px-2 py-0.5 text-[11px] font-medium text-accent">
                        {OFFICIAL_LOCOMO_BADGE}
                      </span>
                      <span className="font-medium text-ink">{labelDataset(activeReport.dataset)}</span>
                    </div>
                    <span className="text-[11.5px] text-muted">外部公开真实长对话基准验证 · snap-research/locomo</span>
                  </div>
                )}

                {/* 1. 核心 KPI 摘要条 */}
                <section className="grid grid-cols-2 gap-3 lg:grid-cols-5" aria-label="评测核心 KPI 摘要">
                  <article className="card p-3">
                    <div className="text-[11.5px] text-muted">最优配置（按 MRR）</div>
                    <div className="mt-1 truncate text-[15px] font-semibold text-ink" title={activeReport.summary.best_method}>
                      {labelMethod(activeReport.summary.best_method)}
                    </div>
                    <div className="mt-0.5 text-[11.5px] text-muted tabular-nums">
                      共 {activeReport.summary.ablation_count ?? activeReport.ablations.length} 组配置
                    </div>
                  </article>

                  <article className="card p-3">
                    <div className="text-[11.5px] text-muted">最优 MRR / R@1</div>
                    <div className="mt-1 text-[16px] font-semibold tabular-nums text-accent">
                      {pct(activeReport.summary.best_mrr)}
                      <span className="mx-1 text-muted font-normal">/</span>
                      <span className="text-ink">{pct(activeReport.summary.best_recall_at_1)}</span>
                    </div>
                    <div className="mt-0.5 text-[11.5px] text-muted tabular-nums">
                      全量 MRR {pct(activeReport.metrics.mrr)}
                    </div>
                  </article>

                  {(() => {
                    const mrrD = fmtDelta(activeReport.summary.full_vs_vector_mrr_delta);
                    const r1D = fmtDelta(activeReport.summary.full_vs_vector_r1_delta);
                    return (
                      <article className="card p-3">
                        <div className="text-[11.5px] text-muted">全量 vs 纯向量基线</div>
                        <div
                          className={`mt-1 text-[16px] font-semibold tabular-nums ${
                            mrrD.tone === "ok" ? "text-ok" : mrrD.tone === "danger" ? "text-danger" : "text-muted"
                          }`}
                        >
                          MRR {mrrD.text}
                        </div>
                        <div className="mt-0.5 text-[11.5px] text-muted tabular-nums">
                          R@1{" "}
                          <span className={r1D.tone === "ok" ? "text-ok" : r1D.tone === "danger" ? "text-danger" : "text-muted"}>
                            {r1D.text}
                          </span>
                        </div>
                      </article>
                    );
                  })()}

                  {(() => {
                    const mrrD = fmtDelta(activeReport.summary.full_vs_bm25_mrr_delta);
                    const r1D = fmtDelta(activeReport.summary.full_vs_bm25_r1_delta);
                    return (
                      <article className="card p-3">
                        <div className="text-[11.5px] text-muted">全量 vs 纯 BM25 基线</div>
                        <div
                          className={`mt-1 text-[16px] font-semibold tabular-nums ${
                            mrrD.tone === "ok" ? "text-ok" : mrrD.tone === "danger" ? "text-danger" : "text-muted"
                          }`}
                        >
                          MRR {mrrD.text}
                        </div>
                        <div className="mt-0.5 text-[11.5px] text-muted tabular-nums">
                          R@1{" "}
                          <span className={r1D.tone === "ok" ? "text-ok" : r1D.tone === "danger" ? "text-danger" : "text-muted"}>
                            {r1D.text}
                          </span>
                        </div>
                      </article>
                    );
                  })()}

                  <article className="card col-span-2 p-3 lg:col-span-1">
                    <div className="text-[11.5px] text-muted">数据集与查询数</div>
                    <div
                      className="mt-1 truncate text-[14.5px] font-semibold text-ink tabular-nums"
                      title={labelDataset(activeReport.dataset)}
                    >
                      {labelDatasetShort(activeReport.dataset)} · {activeReport.numQueries} 问
                    </div>
                    <div className="mt-0.5 truncate text-[11.5px] text-muted tabular-nums">
                      {activeReport.timestamp ? fmtTime(activeReport.timestamp) : activeReport.name}
                    </div>
                  </article>
                </section>

                {/* 1.5 科研校准三阶段演进对比 */}
                {evolutionStatus === "ready" && evolution && activeEvoDataset ? (
                  <section className="card p-4 space-y-3.5" aria-label="科研校准三阶段演进对比">
                    <div className="flex flex-wrap items-start justify-between gap-2.5">
                      <div>
                        <h2 className="flex items-center gap-1.5 text-[14px] font-semibold">
                          <TrendingUp size={15} className="shrink-0 text-accent" aria-hidden />
                          科研校准三阶段演进对比
                        </h2>
                        <p className="mt-0.5 text-[12px] text-muted">
                          对比不同校准阶段下五信号全量、去 BM25 与纯向量 / 纯 BM25 基线的检索演进与公开基准增益。
                        </p>
                      </div>

                      <div
                        className="flex flex-wrap items-center gap-1.5"
                        role="tablist"
                        aria-label="演进对比数据集切换"
                      >
                        {evolution.datasets.map((ds) => {
                          const active = ds.dataset === activeEvoDataset.dataset;
                          return (
                            <button
                              key={ds.dataset}
                              type="button"
                              role="tab"
                              aria-selected={active}
                              onClick={() => setSelectedEvoDataset(ds.dataset)}
                              className={`rounded-full border px-2.5 py-1 text-[12px] tabular-nums transition-colors ${
                                active
                                  ? "border-accent/40 bg-accent-soft font-medium text-accent"
                                  : "border-line bg-bg text-muted hover:text-ink"
                              }`}
                            >
                              {labelDatasetShort(ds.dataset, ds.label)} · {ds.num_queries} 问
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {activeEvoDataset.stages.length >= 2 ? (
                      <>
                        <EChart
                          option={evolutionOption}
                          height={290}
                          ariaLabel={`${labelDatasetShort(activeEvoDataset.dataset, activeEvoDataset.label)}科研校准三阶段演进折线图`}
                        />

                        {(() => {
                          const stages = activeEvoDataset.stages;
                          const first = stages[0];
                          const last = stages[stages.length - 1];
                          const deltas = {
                            fullMrr: fmtDelta(num(last.ablation_full_mrr) - num(first.ablation_full_mrr)),
                            r1: fmtDelta(num(last.ablation_full_r1) - num(first.ablation_full_r1)),
                            r5: fmtDelta(num(last.ablation_full_r5) - num(first.ablation_full_r5)),
                            ndcg5: fmtDelta(num(last.ablation_full_ndcg5) - num(first.ablation_full_ndcg5)),
                            noBm25: fmtDelta(num(last.ablation_no_bm25_mrr) - num(first.ablation_no_bm25_mrr)),
                            vec: fmtDelta(num(last.baseline_vector_mrr) - num(first.baseline_vector_mrr)),
                            bm25: fmtDelta(num(last.baseline_bm25_mrr) - num(first.baseline_bm25_mrr)),
                          };
                          const toneCls = (tone: "ok" | "danger" | "muted") =>
                            tone === "ok" ? "text-ok font-semibold" : tone === "danger" ? "text-danger font-semibold" : "text-muted";

                          return (
                            <div className="overflow-x-auto rounded-md border border-line">
                              <table className="w-full min-w-[680px] border-collapse text-left text-[12.5px]">
                                <thead>
                                  <tr className="border-b border-line bg-bg text-[11.5px] text-muted">
                                    <th className="px-3 py-2 font-medium">校准阶段</th>
                                    <th className="px-2.5 py-2 text-right font-medium">五信号全量 MRR</th>
                                    <th className="px-2.5 py-2 text-right font-medium">R@1</th>
                                    <th className="px-2.5 py-2 text-right font-medium">R@5</th>
                                    <th className="px-2.5 py-2 text-right font-medium">NDCG@5</th>
                                    <th className="px-2.5 py-2 text-right font-medium">去 BM25 MRR</th>
                                    <th className="px-2.5 py-2 text-right font-medium">纯向量基线 MRR</th>
                                    <th className="px-3 py-2 text-right font-medium">纯 BM25 基线 MRR</th>
                                  </tr>
                                </thead>
                                <tbody className="divide-y divide-line tabular-nums">
                                  {stages.map((st, idx) => {
                                    const isLatest = idx === stages.length - 1;
                                    return (
                                      <tr
                                        key={`${st.stage}-${idx}`}
                                        className={isLatest ? "bg-accent-soft/25" : "hover:bg-subtle/40"}
                                      >
                                        <td className="px-3 py-2">
                                          <div className="font-medium text-ink">{st.label}</div>
                                          <div className="text-[11px] text-muted">{st.stage}</div>
                                        </td>
                                        <td className="px-2.5 py-2 text-right font-semibold text-accent">
                                          {pct(st.ablation_full_mrr)}
                                        </td>
                                        <td className="px-2.5 py-2 text-right">{pct(st.ablation_full_r1)}</td>
                                        <td className="px-2.5 py-2 text-right">{pct(st.ablation_full_r5)}</td>
                                        <td className="px-2.5 py-2 text-right">{pct(st.ablation_full_ndcg5)}</td>
                                        <td className="px-2.5 py-2 text-right">{pct(st.ablation_no_bm25_mrr)}</td>
                                        <td className="px-2.5 py-2 text-right text-muted">{pct(st.baseline_vector_mrr)}</td>
                                        <td className="px-3 py-2 text-right text-muted">{pct(st.baseline_bm25_mrr)}</td>
                                      </tr>
                                    );
                                  })}
                                  <tr className="bg-bg/80 font-medium">
                                    <td className="px-3 py-2 text-ink">
                                      首尾阶段增益 Δ
                                      <span className="ml-1.5 text-[11px] font-normal text-muted">
                                        ({first.label} → {last.label})
                                      </span>
                                    </td>
                                    <td className={`px-2.5 py-2 text-right ${toneCls(deltas.fullMrr.tone)}`}>{deltas.fullMrr.text}</td>
                                    <td className={`px-2.5 py-2 text-right ${toneCls(deltas.r1.tone)}`}>{deltas.r1.text}</td>
                                    <td className={`px-2.5 py-2 text-right ${toneCls(deltas.r5.tone)}`}>{deltas.r5.text}</td>
                                    <td className={`px-2.5 py-2 text-right ${toneCls(deltas.ndcg5.tone)}`}>{deltas.ndcg5.text}</td>
                                    <td className={`px-2.5 py-2 text-right ${toneCls(deltas.noBm25.tone)}`}>{deltas.noBm25.text}</td>
                                    <td className={`px-2.5 py-2 text-right ${toneCls(deltas.vec.tone)}`}>{deltas.vec.text}</td>
                                    <td className={`px-3 py-2 text-right ${toneCls(deltas.bm25.tone)}`}>{deltas.bm25.text}</td>
                                  </tr>
                                </tbody>
                              </table>
                            </div>
                          );
                        })()}
                      </>
                    ) : activeEvoDataset.stages.length === 1 ? (
                      (() => {
                        const s = activeEvoDataset.stages[0];
                        const vecDelta = fmtDelta(num(s.ablation_full_mrr) - num(s.baseline_vector_mrr));
                        const bm25Delta = fmtDelta(num(s.ablation_full_mrr) - num(s.baseline_bm25_mrr));
                        const noBm25Delta = fmtDelta(num(s.ablation_full_mrr) - num(s.ablation_no_bm25_mrr));
                        const toneCls = (tone: "ok" | "danger" | "muted") =>
                          tone === "ok" ? "text-ok" : tone === "danger" ? "text-danger" : "text-muted";

                        return (
                          <div className="space-y-3">
                            <div className="flex flex-wrap items-center gap-2 text-[12px]">
                              <span className="inline-flex items-center rounded border border-line bg-bg px-2 py-0.5 font-medium text-ink">
                                二阶段校准后首次接入官方公开基准
                              </span>
                              {isOfficialLocomo(activeEvoDataset.dataset) && (
                                <span className="inline-flex items-center rounded border border-accent/35 bg-accent-soft/60 px-2 py-0.5 text-[11px] font-medium text-accent">
                                  {OFFICIAL_LOCOMO_BADGE}
                                </span>
                              )}
                              <span className="text-[11.5px] text-muted">当前阶段：{s.label}</span>
                            </div>

                            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                              <article className="rounded-lg border border-accent/30 bg-accent-soft/25 p-3.5">
                                <div className="text-[11.5px] text-muted">五信号全量 MRR</div>
                                <div className="mt-1 text-[22px] font-semibold tabular-nums text-accent">
                                  {pct(s.ablation_full_mrr)}
                                </div>
                                <div className="mt-1 text-[11.5px] text-muted tabular-nums">
                                  {labelDatasetShort(activeEvoDataset.dataset, activeEvoDataset.label)} · {activeEvoDataset.num_queries} 问
                                </div>
                              </article>

                              <article className="rounded-lg border border-line bg-bg p-3.5">
                                <div className="text-[11.5px] text-muted">vs 纯向量基线（MRR）</div>
                                <div className={`mt-1 text-[20px] font-semibold tabular-nums ${toneCls(vecDelta.tone)}`}>
                                  {vecDelta.text}
                                </div>
                                <div className="mt-1 text-[11.5px] text-muted tabular-nums">
                                  纯向量基线 {pct(s.baseline_vector_mrr)}
                                </div>
                              </article>

                              <article className="rounded-lg border border-line bg-bg p-3.5">
                                <div className="text-[11.5px] text-muted">vs 纯 BM25 基线（MRR）</div>
                                <div className={`mt-1 text-[20px] font-semibold tabular-nums ${toneCls(bm25Delta.tone)}`}>
                                  {bm25Delta.text}
                                </div>
                                <div className="mt-1 text-[11.5px] text-muted tabular-nums">
                                  纯 BM25 基线 {pct(s.baseline_bm25_mrr)}
                                </div>
                              </article>
                            </div>

                            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                              <div className="rounded-md border border-line bg-surface px-3 py-2">
                                <div className="text-[11px] text-muted">Recall@1</div>
                                <div className="mt-0.5 text-[15px] font-semibold tabular-nums text-ink">{pct(s.ablation_full_r1)}</div>
                              </div>
                              <div className="rounded-md border border-line bg-surface px-3 py-2">
                                <div className="text-[11px] text-muted">Recall@5</div>
                                <div className="mt-0.5 text-[15px] font-semibold tabular-nums text-ink">{pct(s.ablation_full_r5)}</div>
                              </div>
                              <div className="rounded-md border border-line bg-surface px-3 py-2">
                                <div className="text-[11px] text-muted">NDCG@5</div>
                                <div className="mt-0.5 text-[15px] font-semibold tabular-nums text-ink">{pct(s.ablation_full_ndcg5)}</div>
                              </div>
                              <div className="rounded-md border border-line bg-surface px-3 py-2">
                                <div className="text-[11px] text-muted">去 BM25 MRR</div>
                                <div className="mt-0.5 flex items-baseline gap-1.5 tabular-nums">
                                  <span className="text-[15px] font-semibold text-ink">{pct(s.ablation_no_bm25_mrr)}</span>
                                  <span className={`text-[11px] ${toneCls(noBm25Delta.tone)}`}>({noBm25Delta.text})</span>
                                </div>
                              </div>
                            </div>
                          </div>
                        );
                      })()
                    ) : null}
                  </section>
                ) : evolutionStatus === "unavailable" ? (
                  <section className="card px-3.5 py-2.5 text-[12px] text-muted" aria-label="科研校准三阶段演进对比">
                    <div className="flex flex-wrap items-center gap-2">
                      <Info size={14} className="shrink-0 text-muted" aria-hidden />
                      <span>
                        科研校准三阶段演进对比暂未就绪（后端尚未提供 <code className="rounded bg-subtle px-1 text-[11.5px]">/api/evaluation/evolution</code> 数据），当前消融看板展示不受影响。
                      </span>
                    </div>
                  </section>
                ) : null}

                {/* 2. 消融配置分组柱状图 */}
                <section className="card p-4" aria-label="消融配置对比图">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-[14px] font-semibold">各检索配置核心指标对比</h2>
                      <p className="text-[12px] text-muted">对比五信号全量、单信号消融组与纯向量 / 纯 BM25 基线的 MRR、R@1、R@5 与 NDCG@5。</p>
                    </div>
                  </div>
                  <EChart option={ablationBarOption} height={330} ariaLabel="检索消融配置对比分组柱状图" />
                </section>

                {/* 3. 精确消融数据表 */}
                <section className="card overflow-hidden" aria-label="消融精确指标数据表">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-2.5">
                    <h2 className="text-[13.5px] font-semibold">精确指标明细表</h2>
                    <span className="inline-flex items-center gap-1 text-[11.5px] text-muted">
                      <Info size={13} className="shrink-0" aria-hidden />
                      延迟说明：首组含 BGE-M3 查询冷编码耗时，后续消融组复用热嵌入缓存故延迟更低。
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[680px] border-collapse text-left text-[12.5px]">
                      <thead>
                        <tr className="border-b border-line bg-bg text-[11.5px] text-muted">
                          <th className="px-3.5 py-2 font-medium">配置组</th>
                          <th className="px-3 py-2 text-right font-medium">R@1</th>
                          <th className="px-3 py-2 text-right font-medium">R@5</th>
                          <th className="px-3 py-2 text-right font-medium">R@10</th>
                          <th className="px-3 py-2 text-right font-medium">MRR</th>
                          <th className="px-3 py-2 text-right font-medium">NDCG@5</th>
                          <th className="px-3 py-2 text-right font-medium">NDCG@10</th>
                          <th className="px-3.5 py-2 text-right font-medium" title="首组包含 BGE-M3 冷编码，后续组命中查询向量热缓存">
                            平均延迟 (ms)
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-line tabular-nums">
                        {activeReport.ablations.map((row, idx) => {
                          const isFull = row.method_name === "ablation_full" || row.method_name === "hybrid_full";
                          const isBest = (val: unknown, max: number) => typeof val === "number" && max > 0 && Math.abs(val - max) < 1e-4;
                          return (
                            <tr key={`${row.method_name ?? idx}-${idx}`} className={isFull ? "bg-accent-soft/35" : "hover:bg-subtle/50"}>
                              <td className="px-3.5 py-2">
                                <div className="font-medium text-ink">{labelMethod(row.method_name)}</div>
                                <div className="text-[11px] text-muted">{row.method_name ?? "default"}</div>
                              </td>
                              <td className={`px-3 py-2 text-right ${isBest(row.recall_at_1, bestColumn.r1) ? "font-semibold text-accent" : ""}`}>
                                {pct(row.recall_at_1)}
                              </td>
                              <td className={`px-3 py-2 text-right ${isBest(row.recall_at_5, bestColumn.r5) ? "font-semibold text-accent" : ""}`}>
                                {pct(row.recall_at_5)}
                              </td>
                              <td className={`px-3 py-2 text-right ${isBest(row.recall_at_10, bestColumn.r10) ? "font-semibold text-accent" : ""}`}>
                                {pct(row.recall_at_10)}
                              </td>
                              <td className={`px-3 py-2 text-right ${isBest(row.mrr, bestColumn.mrr) ? "font-semibold text-accent" : ""}`}>
                                {pct(row.mrr)}
                              </td>
                              <td className={`px-3 py-2 text-right ${isBest(row.ndcg_at_5, bestColumn.n5) ? "font-semibold text-accent" : ""}`}>
                                {pct(row.ndcg_at_5)}
                              </td>
                              <td className={`px-3 py-2 text-right ${isBest(row.ndcg_at_10, bestColumn.n10) ? "font-semibold text-accent" : ""}`}>
                                {pct(row.ndcg_at_10)}
                              </td>
                              <td className="px-3.5 py-2 text-right text-muted">
                                {typeof row.avg_latency_ms === "number" ? row.avg_latency_ms.toFixed(1) : "–"}
                                {idx === 0 && activeReport.ablations.length > 1 && (
                                  <span className="ml-1 rounded bg-subtle px-1 py-0.5 text-[10px]">冷编码</span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </section>

                {/* 4. 分维度 category_breakdown 热力矩阵 */}
                <section className="card p-4" aria-label="分维度表现热力矩阵">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-[14px] font-semibold">分维度检索能力热力矩阵</h2>
                      <p className="text-[12px] text-muted">展示各检索配置在不同查询维度（category_breakdown）上的细粒度得分。</p>
                    </div>
                    {heatmapData && (
                      <div className="inline-flex rounded-md border border-line bg-bg p-0.5" role="group" aria-label="热力矩阵指标切换">
                        {(
                          [
                            { key: "mrr", label: "MRR" },
                            { key: "recall_at_1", label: "R@1" },
                            { key: "recall_at_5", label: "R@5" },
                          ] as { key: HeatmapMetric; label: string }[]
                        ).map((m) => (
                          <button
                            key={m.key}
                            type="button"
                            onClick={() => setHeatmapMetric(m.key)}
                            className={`rounded px-2.5 py-0.5 text-[12px] transition-colors ${
                              heatmapMetric === m.key ? "bg-surface font-medium text-accent shadow-sm" : "text-muted hover:text-ink"
                            }`}
                          >
                            {m.label}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  {!heatmapData ? (
                    <Empty title="当前报告不含分维度指标（category_breakdown）" hint="可切换至中文长期记忆基准、官方 LoCoMo 公开子集或 LoCoMo 兼容子集消融报告查看分维度热力矩阵。" />
                  ) : (
                    <EChart
                      option={heatmapOption}
                      height={Math.max(240, heatmapData.methods.length * 40 + 96)}
                      ariaLabel="各检索配置在分维度上的表现热力矩阵"
                    />
                  )}
                </section>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
