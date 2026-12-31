import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from "d3-force";
import {
  ArrowRight,
  Check,
  Crosshair,
  Eraser,
  Info,
  Maximize2,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Wand2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api } from "../api/client";
import { useRefreshHealth } from "../components/AppShell";
import { Empty, ErrorBox, LAYER_LABEL, LayerBadge, Loading, Modal, RetrievabilityBar, fmtTime } from "../components/ui";
import { useAsync, useIsDark, useReducedMotion } from "../hooks/hooks";
import type { ActivationResult, EdgeRelation, FilterLayer, GraphEdge, MemoryView } from "../types/api";

interface SimNode extends SimulationNodeDatum {
  id: string;
  x: number;
  y: number;
  radius: number;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  source: string | SimNode;
  target: string | SimNode;
}

const LAYER_FILTERS: { value: FilterLayer; label: string }[] = [
  { value: "all", label: "全部" },
  { value: "episodic", label: "情景" },
  { value: "semantic", label: "语义" },
  { value: "archived", label: "归档" },
];

const RELATIONS: { key: EdgeRelation; label: string; desc: string }[] = [
  { key: "related", label: "相关", desc: "语义相关 (related)" },
  { key: "elaborates", label: "详述", desc: "展开说明 (elaborates)" },
  { key: "causes", label: "因果", desc: "因果关系 (causes)" },
  { key: "contradicts", label: "矛盾", desc: "矛盾冲突 (contradicts)" },
];

const RELATION_LABEL: Record<string, string> = {
  related: "相关",
  elaborates: "详述",
  causes: "因果",
  contradicts: "矛盾",
};

const isArchived = (m: MemoryView) => m.status.toLowerCase().includes("archiv");

function nodeRadius(importance: number): number {
  const clamped = Math.max(1, Math.min(10, importance || 5));
  return 9 + ((clamped - 1) / 9) * 8;
}

function truncate(text: string, max = 18): string {
  const clean = text.replace(/\s+/g, " ").trim();
  return clean.length > max ? `${clean.slice(0, max)}…` : clean;
}

function computeFitTransform(
  positions: Record<string, { x: number; y: number }>,
  ids: string[],
  width: number,
  height: number,
): { x: number; y: number; k: number } {
  const pts = ids.map((id) => positions[id]).filter(Boolean);
  if (!pts.length || width <= 0 || height <= 0) {
    return { x: width / 2, y: height / 2, k: 1 };
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const pad = 64;
  const spanX = Math.max(80, maxX - minX + pad * 2);
  const spanY = Math.max(80, maxY - minY + pad * 2);
  const k = Math.max(0.35, Math.min(1.6, Math.min(width / spanX, height / spanY)));
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  return { x: width / 2 - cx * k, y: height / 2 - cy * k, k };
}

function pickBestMultiHopSeed(nodes: MemoryView[], edges: GraphEdge[]): string | null {
  if (!nodes.length) return null;
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const adj = new Map<string, Set<string>>();
  for (const n of nodes) adj.set(n.id, new Set());
  for (const e of edges) {
    if (adj.has(e.source) && adj.has(e.target) && e.source !== e.target) {
      adj.get(e.source)!.add(e.target);
      adj.get(e.target)!.add(e.source);
    }
  }

  let bestId: string | null = null;
  let bestScore: [number, number, number, number, number] = [-1, -1, -1, -1, -1];

  for (const n of nodes) {
    const degree = adj.get(n.id)?.size ?? 0;
    if (degree === 0) continue;

    // 轻量 3 跳 BFS 评估多跳可达性
    const dist = new Map<string, number>([[n.id, 0]]);
    const queue: string[] = [n.id];
    let head = 0;
    let multiHopCount = 0;
    let maxDepth = 0;
    while (head < queue.length) {
      const cur = queue[head++];
      const d = dist.get(cur) ?? 0;
      if (d >= 3) continue;
      for (const nb of adj.get(cur) ?? []) {
        if (!dist.has(nb)) {
          const nd = d + 1;
          dist.set(nb, nd);
          if (nd > maxDepth) maxDepth = nd;
          if (nd >= 2) multiHopCount += 1;
          queue.push(nb);
        }
      }
    }

    const totalReachable = dist.size - 1;
    const score: [number, number, number, number, number] = [
      multiHopCount > 0 ? 1 : 0,
      Math.min(maxDepth, 3),
      degree,
      totalReachable,
      nodeMap.get(n.id)?.importance ?? 0,
    ];
    let better = false;
    for (let i = 0; i < score.length; i++) {
      if (score[i] !== bestScore[i]) {
        better = score[i] > bestScore[i];
        break;
      }
    }
    if (better) {
      bestScore = score;
      bestId = n.id;
    }
  }

  return bestId ?? nodes[0]?.id ?? null;
}

export default function GraphPage() {
  const refreshHealth = useRefreshHealth();
  const isDark = useIsDark();
  const reducedMotion = useReducedMotion();

  const graphRes = useAsync((signal) => api.getGraph(signal), []);
  const nodes = useMemo(() => graphRes.data?.nodes ?? [], [graphRes.data]);
  const edges = useMemo(() => graphRes.data?.edges ?? [], [graphRes.data]);
  const nodeMap = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);

  // 筛选与搜索状态
  const [layerFilter, setLayerFilter] = useState<FilterLayer>("all");
  const [enabledRelations, setEnabledRelations] = useState<Record<string, boolean>>({
    related: true,
    elaborates: true,
    causes: true,
    contradicts: true,
  });
  const [searchText, setSearchText] = useState("");
  const [searchIdx, setSearchIdx] = useState(0);

  // 节点选中、多种子与 BFS 激活扩散状态
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [seedIds, setSeedIds] = useState<string[]>([]);
  const [maxHops, setMaxHops] = useState(3);
  const [decay, setDecay] = useState(0.6);
  const [activating, setActivating] = useState(false);
  const [activateError, setActivateError] = useState<unknown>(null);
  const [activation, setActivation] = useState<ActivationResult | null>(null);
  const [playHop, setPlayHop] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const activateAbortRef = useRef<AbortController | null>(null);

  // 重建图谱弹窗与状态
  const [rebuildOpen, setRebuildOpen] = useState(false);
  const [rebuilding, setRebuilding] = useState(false);
  const [rebuildError, setRebuildError] = useState<unknown>(null);
  const [toast, setToast] = useState<string | null>(null);

  // 力导向坐标与画布变换
  const canvasWrapRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [viewport, setViewport] = useState({ width: 760, height: 540 });
  const [positions, setPositions] = useState<Record<string, { x: number; y: number }>>({});
  const [transform, setTransform] = useState({ x: 380, y: 270, k: 1 });
  const [draggingNodeId, setDraggingNodeId] = useState<string | null>(null);
  const dragStateRef = useRef<
    | { mode: "pan"; pointerId: number; startX: number; startY: number; origX: number; origY: number; moved: boolean; captured: boolean }
    | {
        mode: "node";
        id: string;
        pointerId: number;
        startClientX: number;
        startClientY: number;
        origX: number;
        origY: number;
        moved: boolean;
        captured: boolean;
        shiftKey: boolean;
      }
    | null
  >(null);
  const suppressClickUntilRef = useRef(0);
  const lastPointerSelectRef = useRef<{ id: string; time: number } | null>(null);
  const lastTapRef = useRef<{ id: string; time: number } | null>(null);
  const lastDblActivateRef = useRef<{ id: string; time: number } | null>(null);

  // 监测画布尺寸变化
  useEffect(() => {
    const el = canvasWrapRef.current;
    if (!el) return;
    const sync = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setViewport({ width: rect.width, height: rect.height });
      }
    };
    sync();
    const ro = new ResizeObserver(sync);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // 清理未完成的激活请求
  useEffect(() => () => activateAbortRef.current?.abort(), []);

  // 自动清除 toast
  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(t);
  }, [toast]);

  // 当图谱数据更新时，运行确定性 d3-force 预计算布局
  useEffect(() => {
    if (!nodes.length) {
      setPositions({});
      return;
    }
    const simNodes: SimNode[] = nodes.map((n, idx) => {
      const angle = (idx / Math.max(1, nodes.length)) * Math.PI * 2;
      const spread = Math.min(260, 48 + Math.sqrt(nodes.length) * 24);
      return {
        id: n.id,
        x: Math.cos(angle) * spread,
        y: Math.sin(angle) * spread,
        radius: nodeRadius(n.importance),
      };
    });
    const idSet = new Set(simNodes.map((n) => n.id));
    const simLinks: SimLink[] = edges
      .filter((e) => idSet.has(e.source) && idSet.has(e.target))
      .map((e) => ({ source: e.source, target: e.target }));

    const sim = forceSimulation<SimNode>(simNodes)
      .force(
        "link",
        forceLink<SimNode, SimLink>(simLinks)
          .id((d) => d.id)
          .distance(108)
          .strength(0.55),
      )
      .force("charge", forceManyBody<SimNode>().strength(nodes.length > 80 ? -180 : -280))
      .force("center", forceCenter(0, 0))
      .force("x", forceX(0).strength(0.06))
      .force("y", forceY(0).strength(0.06))
      .force("collide", forceCollide<SimNode>((d) => d.radius + 16))
      .stop();

    const ticks = Math.min(220, Math.max(120, nodes.length * 3));
    for (let i = 0; i < ticks; i++) sim.tick();

    const nextPos: Record<string, { x: number; y: number }> = {};
    for (const n of simNodes) {
      nextPos[n.id] = { x: Number.isFinite(n.x) ? n.x : 0, y: Number.isFinite(n.y) ? n.y : 0 };
    }
    setPositions(nextPos);

    const wrap = canvasWrapRef.current;
    const rect = wrap?.getBoundingClientRect();
    const w = rect?.width || viewport.width || 760;
    const h = rect?.height || viewport.height || 540;
    setTransform(computeFitTransform(nextPos, simNodes.map((n) => n.id), w, h));

    // 保留仍然存在的选中节点与种子
    setSelectedId((prev) => (prev && idSet.has(prev) ? prev : null));
    setSeedIds((prev) => prev.filter((id) => idSet.has(id)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodes, edges]);

  // 滚轮缩放（以指针位置为中心）
  useEffect(() => {
    const el = canvasWrapRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
      setTransform((t) => {
        const nextK = Math.max(0.25, Math.min(3.5, t.k * factor));
        const ratio = nextK / t.k;
        return {
          x: mx - (mx - t.x) * ratio,
          y: my - (my - t.y) * ratio,
          k: nextK,
        };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // 过滤可见节点与边
  const visibleNodes = useMemo(() => {
    return nodes.filter((n) => {
      const archived = isArchived(n);
      if (layerFilter === "archived") return archived;
      if (layerFilter === "episodic") return !archived && n.layer === "episodic";
      if (layerFilter === "semantic") return !archived && n.layer === "semantic";
      return true;
    });
  }, [nodes, layerFilter]);

  const visibleNodeIds = useMemo(() => new Set(visibleNodes.map((n) => n.id)), [visibleNodes]);

  const visibleEdges = useMemo(() => {
    return edges.filter((e) => {
      if (!visibleNodeIds.has(e.source) || !visibleNodeIds.has(e.target)) return false;
      const rel = e.relation in enabledRelations ? e.relation : "related";
      return enabledRelations[rel] !== false;
    });
  }, [edges, visibleNodeIds, enabledRelations]);

  // 搜索匹配节点
  const searchMatches = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    if (!q) return [];
    return visibleNodes.filter(
      (n) =>
        n.content.toLowerCase().includes(q) ||
        n.id.toLowerCase().includes(q) ||
        n.tags.some((t) => t.toLowerCase().includes(q)) ||
        n.keywords.some((k) => k.toLowerCase().includes(q)),
    );
  }, [visibleNodes, searchText]);

  const searchMatchSet = useMemo(() => new Set(searchMatches.map((n) => n.id)), [searchMatches]);

  useEffect(() => {
    setSearchIdx(0);
  }, [searchText, layerFilter]);

  const focusNode = useCallback(
    (id: string) => {
      const pos = positions[id];
      if (!pos) return;
      setSelectedId(id);
      setTransform((t) => {
        const targetK = Math.max(t.k, 1.15);
        return {
          x: viewport.width / 2 - pos.x * targetK,
          y: viewport.height / 2 - pos.y * targetK,
          k: targetK,
        };
      });
    },
    [positions, viewport.width, viewport.height],
  );

  const handleSearchLocate = () => {
    if (!searchMatches.length) return;
    const idx = searchIdx % searchMatches.length;
    const target = searchMatches[idx];
    focusNode(target.id);
    setSearchIdx((idx + 1) % searchMatches.length);
  };

  const resetView = () => {
    const ids = visibleNodes.length ? visibleNodes.map((n) => n.id) : nodes.map((n) => n.id);
    setTransform(computeFitTransform(positions, ids, viewport.width, viewport.height));
  };

  const zoomBy = (factor: number) => {
    const cx = viewport.width / 2;
    const cy = viewport.height / 2;
    setTransform((t) => {
      const nextK = Math.max(0.25, Math.min(3.5, t.k * factor));
      const ratio = nextK / t.k;
      return { x: cx - (cx - t.x) * ratio, y: cy - (cy - t.y) * ratio, k: nextK };
    });
  };

  // 计算本次扩散最大跳数
  const maxObservedHop = useMemo(() => {
    if (!activation) return 0;
    const hops = Object.values(activation.min_hops);
    return hops.length ? Math.max(...hops) : 0;
  }, [activation]);

  // 逐跳动画播放
  useEffect(() => {
    if (!isPlaying || !activation) return;
    if (reducedMotion || playHop >= maxObservedHop) {
      setPlayHop(maxObservedHop);
      setIsPlaying(false);
      return;
    }
    const timer = setTimeout(() => {
      setPlayHop((h) => {
        const next = h + 1;
        if (next >= maxObservedHop) setIsPlaying(false);
        return Math.min(maxObservedHop, next);
      });
    }, 560);
    return () => clearTimeout(timer);
  }, [isPlaying, playHop, maxObservedHop, activation, reducedMotion]);

  const toggleSeed = useCallback((id: string) => {
    setSeedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, []);

  const selectNodeFromInteraction = useCallback(
    (id: string, shiftKey: boolean) => {
      setSelectedId(id);
      if (shiftKey) {
        toggleSeed(id);
      } else {
        setSeedIds([id]);
      }
    },
    [toggleSeed],
  );

  const runActivation = useCallback(
    async (overrideSeeds?: string[]) => {
      const effectiveSeeds = overrideSeeds?.length ? overrideSeeds : seedIds.length ? seedIds : selectedId ? [selectedId] : [];
      if (!effectiveSeeds.length) return;
      if (overrideSeeds?.length) {
        setSeedIds(overrideSeeds);
      } else if (!seedIds.length && selectedId) {
        setSeedIds([selectedId]);
      }
      activateAbortRef.current?.abort();
      const ac = new AbortController();
      activateAbortRef.current = ac;
      setActivating(true);
      setActivateError(null);
      try {
        const res = await api.activateGraph({ seed_ids: effectiveSeeds, max_hops: maxHops, decay }, ac.signal);
        if (ac.signal.aborted) return;
        const mergedHops: Record<string, number> = { ...res.min_hops };
        const mergedActs: Record<string, number> = { ...res.activations };
        for (const sid of res.seed_ids) {
          mergedHops[sid] = 0;
          if (mergedActs[sid] === undefined || mergedActs[sid] <= 0) {
            mergedActs[sid] = 1.0;
          }
        }
        const normalized: ActivationResult = {
          seed_ids: res.seed_ids,
          activations: mergedActs,
          min_hops: mergedHops,
        };
        setActivation(normalized);
        const maxH = Object.values(mergedHops).reduce((m, v) => Math.max(m, v), 0);
        if (reducedMotion || maxH === 0) {
          setPlayHop(maxH);
          setIsPlaying(false);
        } else {
          setPlayHop(0);
          setIsPlaying(true);
        }
      } catch (e) {
        if ((e as Error).name !== "AbortError") setActivateError(e);
      } finally {
        if (activateAbortRef.current === ac) {
          setActivating(false);
        }
      }
    },
    [seedIds, selectedId, maxHops, decay, reducedMotion],
  );

  const activateSingleNode = useCallback(
    (id: string) => {
      setSelectedId(id);
      setSeedIds([id]);
      void runActivation([id]);
    },
    [runActivation],
  );

  const handleNodeClick = (id: string, shiftKey: boolean) => {
    const now = Date.now();
    if (now < suppressClickUntilRef.current) {
      suppressClickUntilRef.current = 0;
      return;
    }
    const last = lastPointerSelectRef.current;
    if (last && last.id === id && now - last.time < 260) {
      lastPointerSelectRef.current = null;
      return;
    }
    selectNodeFromInteraction(id, shiftKey);
  };

  const handleNodeDoubleClick = (id: string) => {
    const now = Date.now();
    if (now < suppressClickUntilRef.current) return;
    const lastDbl = lastDblActivateRef.current;
    if (lastDbl && lastDbl.id === id && now - lastDbl.time < 420) {
      return;
    }
    lastDblActivateRef.current = { id, time: now };
    lastTapRef.current = null;
    activateSingleNode(id);
  };

  const runDemoMultiHop = () => {
    if (!nodes.length || activating) return;
    let demoId = pickBestMultiHopSeed(visibleNodes, visibleEdges);
    const hasVisibleEdge = demoId
      ? visibleEdges.some((e) => e.source === demoId || e.target === demoId)
      : false;
    if (!hasVisibleEdge && edges.length > 0) {
      const globalBest = pickBestMultiHopSeed(nodes, edges);
      if (globalBest) {
        demoId = globalBest;
        setLayerFilter("all");
        setEnabledRelations({ related: true, elaborates: true, causes: true, contradicts: true });
      }
    }
    if (!demoId) return;
    setSelectedId(demoId);
    setSeedIds([demoId]);
    void runActivation([demoId]);
  };

  const clearActivation = () => {
    activateAbortRef.current?.abort();
    setActivation(null);
    setActivateError(null);
    setPlayHop(0);
    setIsPlaying(false);
  };

  const replayActivation = () => {
    if (!activation) return;
    if (reducedMotion || maxObservedHop === 0) {
      setPlayHop(maxObservedHop);
      setIsPlaying(false);
      return;
    }
    setPlayHop(0);
    setIsPlaying(true);
  };

  const handleRebuild = async () => {
    if (rebuilding) return;
    setRebuilding(true);
    setRebuildError(null);
    try {
      const res = await api.rebuildGraph();
      setRebuildOpen(false);
      clearActivation();
      refreshHealth();
      graphRes.reload();
      setToast(`图谱已重建完成，共索引 ${res.nodes} 个节点`);
    } catch (e) {
      setRebuildError(e);
    } finally {
      setRebuilding(false);
    }
  };

  // 画布指针交互（拖拽画布 / 拖拽节点；仅位移超阈值后再捕获指针，绝不吞掉单击/双击）
  const onCanvasPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    dragStateRef.current = {
      mode: "pan",
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origX: transform.x,
      origY: transform.y,
      moved: false,
      captured: false,
    };
  };

  const onNodePointerDown = (e: React.PointerEvent<SVGGElement>, id: string) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    const pos = positions[id];
    if (!pos) return;
    dragStateRef.current = {
      mode: "node",
      id,
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origX: pos.x,
      origY: pos.y,
      moved: false,
      captured: false,
      shiftKey: e.shiftKey,
    };
  };

  const onCanvasPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const d = dragStateRef.current;
    if (!d || d.pointerId !== e.pointerId) return;
    if (d.mode === "pan") {
      const dx = e.clientX - d.startX;
      const dy = e.clientY - d.startY;
      if (!d.moved) {
        if (Math.hypot(dx, dy) <= 3) return;
        d.moved = true;
        if (!d.captured) {
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
            d.captured = true;
          } catch {
            /* 忽略合成事件无活跃 pointerId 时的捕获异常 */
          }
        }
      }
      setTransform((t) => ({ ...t, x: d.origX + dx, y: d.origY + dy }));
    } else {
      const screenDist = Math.hypot(e.clientX - d.startClientX, e.clientY - d.startClientY);
      if (!d.moved) {
        if (screenDist <= 4) return;
        d.moved = true;
        setDraggingNodeId(d.id);
        if (!d.captured) {
          try {
            svgRef.current?.setPointerCapture(e.pointerId);
            d.captured = true;
          } catch {
            /* 忽略合成事件无活跃 pointerId 时的捕获异常 */
          }
        }
      }
      const dx = (e.clientX - d.startClientX) / transform.k;
      const dy = (e.clientY - d.startClientY) / transform.k;
      setPositions((prev) => ({ ...prev, [d.id]: { x: d.origX + dx, y: d.origY + dy } }));
    }
  };

  const releaseDragCapture = (svgEl: SVGSVGElement, pointerId: number, captured: boolean) => {
    if (!captured) return;
    try {
      if (svgEl.hasPointerCapture(pointerId)) {
        svgEl.releasePointerCapture(pointerId);
      }
    } catch {
      /* 忽略指针已释放 */
    }
  };

  const onCanvasPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    const d = dragStateRef.current;
    dragStateRef.current = null;
    setDraggingNodeId(null);
    if (!d) return;
    releaseDragCapture(e.currentTarget, e.pointerId, d.captured);

    if (d.mode === "node") {
      if (d.moved) {
        suppressClickUntilRef.current = Date.now() + 260;
        lastTapRef.current = null;
        return;
      }
      const now = Date.now();
      const prevTap = lastTapRef.current;
      if (!d.shiftKey && prevTap && prevTap.id === d.id && now - prevTap.time < 360) {
        lastTapRef.current = null;
        lastPointerSelectRef.current = { id: d.id, time: now };
        lastDblActivateRef.current = { id: d.id, time: now };
        activateSingleNode(d.id);
      } else {
        lastTapRef.current = { id: d.id, time: now };
        lastPointerSelectRef.current = { id: d.id, time: now };
        selectNodeFromInteraction(d.id, d.shiftKey);
      }
    }
  };

  const onCanvasPointerCancel = (e: React.PointerEvent<SVGSVGElement>) => {
    const d = dragStateRef.current;
    dragStateRef.current = null;
    setDraggingNodeId(null);
    if (d) releaseDragCapture(e.currentTarget, e.pointerId, d.captured);
  };

  // 选中节点详情与相邻边
  const selectedNode = selectedId ? nodeMap.get(selectedId) ?? null : null;
  const adjacentEdges = useMemo(() => {
    if (!selectedId) return [];
    const list: { edge: GraphEdge; neighborId: string; direction: "out" | "in" }[] = [];
    for (const edge of edges) {
      if (edge.source === selectedId && nodeMap.has(edge.target)) {
        list.push({ edge, neighborId: edge.target, direction: "out" });
      } else if (edge.target === selectedId && nodeMap.has(edge.source)) {
        list.push({ edge, neighborId: edge.source, direction: "in" });
      }
    }
    return list.sort((a, b) => b.edge.weight - a.edge.weight);
  }, [edges, selectedId, nodeMap]);

  // 激活结果排序列表
  const rankedActivations = useMemo(() => {
    if (!activation) return [];
    return Object.entries(activation.activations)
      .filter(([, score]) => score > 0)
      .map(([id, score]) => ({
        id,
        score,
        hop: activation.min_hops[id] ?? 0,
        node: nodeMap.get(id) ?? null,
      }))
      .sort((a, b) => (b.score !== a.score ? b.score - a.score : a.hop - b.hop));
  }, [activation, nodeMap]);

  // 检测触发扩散后是否无有效非种子关联邻居
  const activationHasNoNeighbors = useMemo(() => {
    if (!activation) return false;
    const seedSet = new Set(activation.seed_ids);
    const nonSeedCount = rankedActivations.filter((item) => !seedSet.has(item.id)).length;
    if (nonSeedCount === 0) return true;
    const seedHasEdge = edges.some((e) => seedSet.has(e.source) || seedSet.has(e.target));
    return !seedHasEdge;
  }, [activation, rankedActivations, edges]);

  // 图谱统计
  const stats = graphRes.data?.statistics ?? {};
  const nodeCount = typeof stats.node_count === "number" ? stats.node_count : nodes.length;
  const edgeCount = typeof stats.edge_count === "number" ? stats.edge_count : edges.length;
  const avgDegree = typeof stats.avg_degree === "number" ? stats.avg_degree : nodes.length ? (edges.length * 2) / nodes.length : 0;
  const density = typeof stats.density === "number" ? stats.density : 0;

  // 响应式明暗色板（与 CSS tokens 一致，满足 WCAG AA 对比度）
  const palette = useMemo(
    () =>
      isDark
        ? {
            bg: "#16181c",
            grid: "#252932",
            ink: "#e8eaee",
            muted: "#9aa1ac",
            surface: "#1e2127",
            line: "#3a3f49",
            episodic: "#6eaae6",
            semantic: "#50c8a0",
            archived: "#aaa49e",
            accent: "#8ca0fa",
            accentBg: "#262c4e",
            warn: "#e6aa46",
            danger: "#f27d7d",
            relatedEdge: "#565e6d",
            elaboratesEdge: "#6eaae6",
            causesEdge: "#50c8a0",
            contradictsEdge: "#f27d7d",
            hopRings: ["#8ca0fa", "#50c8a0", "#e6aa46", "#d982b5", "#9aa1ac"],
          }
        : {
            bg: "#f7f6f3",
            grid: "#e6e3dc",
            ink: "#1f242e",
            muted: "#5c626e",
            surface: "#ffffff",
            line: "#e0ddd6",
            episodic: "#2563a0",
            semantic: "#158062",
            archived: "#6e6863",
            accent: "#3748a8",
            accentBg: "#e8ebfa",
            warn: "#a86408",
            danger: "#b92d2d",
            relatedEdge: "#9ea3ad",
            elaboratesEdge: "#2563a0",
            causesEdge: "#158062",
            contradictsEdge: "#b92d2d",
            hopRings: ["#3748a8", "#158062", "#a86408", "#8b3d88", "#5c626e"],
          },
    [isDark],
  );

  const nodeColor = (m: MemoryView) => {
    if (isArchived(m)) return palette.archived;
    return m.layer === "semantic" ? palette.semantic : palette.episodic;
  };

  const edgeStyle = (relation: string) => {
    if (relation === "elaborates") return { stroke: palette.elaboratesEdge, dash: undefined, marker: "url(#arrow-elaborates)" };
    if (relation === "causes") return { stroke: palette.causesEdge, dash: undefined, marker: "url(#arrow-causes)" };
    if (relation === "contradicts") return { stroke: palette.contradictsEdge, dash: "5 3", marker: "url(#arrow-contradicts)" };
    return { stroke: palette.relatedEdge, dash: undefined, marker: undefined };
  };

  const hasActivation = activation !== null;

  return (
    <div className="flex h-full flex-col overflow-y-auto md:overflow-hidden">
      {/* 顶部工具栏 */}
      <header className="shrink-0 space-y-2 border-b border-line bg-surface px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <h1 className="text-[14px] font-semibold">记忆图谱与多跳扩散</h1>
          <div className="flex flex-wrap items-center gap-3 text-[12px] text-muted tabular-nums" aria-label="图谱统计">
            <span>
              节点 <b className="text-ink">{graphRes.data ? nodeCount : "–"}</b>
            </span>
            <span>
              边 <b className="text-ink">{graphRes.data ? edgeCount : "–"}</b>
            </span>
            <span>
              平均度 <b className="text-ink">{graphRes.data ? avgDegree.toFixed(2) : "–"}</b>
            </span>
            <span>
              密度 <b className="text-ink">{graphRes.data ? density.toFixed(3) : "–"}</b>
            </span>
          </div>

          <div className="ml-auto flex flex-wrap items-center gap-1.5">
            <button type="button" className="btn !px-2.5 !py-1 text-[12px]" onClick={resetView} disabled={!nodes.length}>
              <Maximize2 size={13} aria-hidden /> 重置视角
            </button>
            <button type="button" className="btn !px-2.5 !py-1 text-[12px]" onClick={clearActivation} disabled={!hasActivation}>
              <Eraser size={13} aria-hidden /> 清除扩散高亮
            </button>
            <button type="button" className="btn !px-2.5 !py-1 text-[12px]" onClick={() => setRebuildOpen(true)} disabled={rebuilding}>
              <RefreshCw size={13} className={rebuilding ? "animate-spin" : ""} aria-hidden /> 重建图谱
            </button>
          </div>
        </div>

        {/* 第二行：层级筛选 + 关系类型筛选 + 搜索定位 */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-md border border-line bg-bg p-0.5" role="group" aria-label="记忆层级筛选">
            {LAYER_FILTERS.map((f) => (
              <button
                key={f.value}
                type="button"
                onClick={() => setLayerFilter(f.value)}
                className={`rounded px-2 py-0.5 text-[12px] transition-colors ${
                  layerFilter === f.value ? "bg-surface font-medium text-ink shadow-sm" : "text-muted hover:text-ink"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1" role="group" aria-label="边关系筛选">
            {RELATIONS.map((r) => {
              const active = enabledRelations[r.key];
              return (
                <button
                  key={r.key}
                  type="button"
                  title={r.desc}
                  onClick={() => setEnabledRelations((prev) => ({ ...prev, [r.key]: !prev[r.key] }))}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11.5px] transition-colors ${
                    active ? "border-line bg-surface text-ink" : "border-transparent bg-subtle/60 text-muted line-through opacity-70"
                  }`}
                >
                  <span
                    className="inline-block h-1.5 w-3 rounded-full"
                    style={{
                      backgroundColor:
                        r.key === "contradicts"
                          ? palette.contradictsEdge
                          : r.key === "causes"
                            ? palette.causesEdge
                            : r.key === "elaborates"
                              ? palette.elaboratesEdge
                              : palette.relatedEdge,
                    }}
                  />
                  {r.label}
                </button>
              );
            })}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSearchLocate();
            }}
            className="ml-auto flex w-full items-center gap-1.5 sm:w-auto"
          >
            <div className="relative flex-1 sm:w-52">
              <Search size={13} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" aria-hidden />
              <input
                type="search"
                className="input !py-1 !pl-7 !pr-2 text-[12px]"
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder="搜索节点内容或标签…"
                aria-label="搜索节点"
              />
            </div>
            <button type="submit" className="btn !px-2.5 !py-1 text-[12px]" disabled={!searchMatches.length}>
              <Crosshair size={13} aria-hidden />
              定位{searchText.trim() ? ` (${searchMatches.length})` : ""}
            </button>
          </form>
        </div>

        {toast && (
          <div role="status" className="flex items-center justify-between rounded-md border border-ok/35 bg-ok/10 px-3 py-1.5 text-[12.5px] text-ok">
            <span>{toast}</span>
            <button type="button" className="text-muted hover:text-ink" onClick={() => setToast(null)} aria-label="关闭提示">
              <X size={14} />
            </button>
          </div>
        )}
      </header>

      {/* 主体：左侧图谱画布 + 右侧检查器 */}
      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        {/* 主画布区域 */}
        <section
          ref={canvasWrapRef}
          className="relative min-h-[380px] flex-1 overflow-hidden border-b border-line bg-bg md:min-h-0 md:border-b-0 md:border-r"
          aria-label="交互式记忆图谱画布"
        >
          {graphRes.loading ? (
            <div className="p-6">
              <Loading rows={5} />
            </div>
          ) : graphRes.error ? (
            <div className="p-6">
              <ErrorBox error={graphRes.error} onRetry={graphRes.reload} />
            </div>
          ) : nodes.length === 0 ? (
            <div className="flex h-full items-center justify-center p-6">
              <Empty
                title="当前记忆图谱为空"
                hint="请先在对话或记忆库中写入记忆，或点击下方按钮根据现有记忆重建图谱。"
                action={
                  <button type="button" className="btn btn-primary mt-1" onClick={() => setRebuildOpen(true)}>
                    <RefreshCw size={14} /> 重建图谱
                  </button>
                }
              />
            </div>
          ) : visibleNodes.length === 0 ? (
            <div className="flex h-full items-center justify-center p-6">
              <Empty
                title="当前筛选条件下无节点"
                hint="可切换回「全部」层级或调整搜索条件。"
                action={
                  <button type="button" className="btn mt-1" onClick={() => setLayerFilter("all")}>
                    显示全部层级
                  </button>
                }
              />
            </div>
          ) : (
            <>
              <svg
                ref={svgRef}
                className={`block h-full w-full select-none touch-none ${draggingNodeId ? "cursor-grabbing" : "cursor-grab"}`}
                onPointerDown={onCanvasPointerDown}
                onPointerMove={onCanvasPointerMove}
                onPointerUp={onCanvasPointerUp}
                onPointerCancel={onCanvasPointerCancel}
                role="img"
                aria-label={`记忆关联图谱，当前显示 ${visibleNodes.length} 个节点和 ${visibleEdges.length} 条边`}
              >
                <defs>
                  <pattern id="graph-grid" width="24" height="24" patternUnits="userSpaceOnUse">
                    <circle cx="1" cy="1" r="1" fill={palette.grid} />
                  </pattern>
                  <marker id="arrow-causes" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill={palette.causesEdge} />
                  </marker>
                  <marker id="arrow-elaborates" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
                    <path d="M 0 2 L 10 5 L 0 8 z" fill={palette.elaboratesEdge} />
                  </marker>
                  <marker id="arrow-contradicts" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
                    <path d="M 0 2 L 10 5 L 0 8 z" fill={palette.contradictsEdge} />
                  </marker>
                </defs>

                <rect width="100%" height="100%" fill="url(#graph-grid)" />

                <g transform={`translate(${transform.x}, ${transform.y}) scale(${transform.k})`}>
                  {/* 边图层 */}
                  <g>
                    {visibleEdges.map((edge) => {
                      const p1 = positions[edge.source];
                      const p2 = positions[edge.target];
                      const targetNode = nodeMap.get(edge.target);
                      if (!p1 || !p2 || !targetNode) return null;

                      const dx = p2.x - p1.x;
                      const dy = p2.y - p1.y;
                      const dist = Math.hypot(dx, dy) || 1;
                      const rTarget = nodeRadius(targetNode.importance) + 4;
                      const x2 = p2.x - (dx / dist) * Math.min(rTarget, dist * 0.45);
                      const y2 = p2.y - (dy / dist) * Math.min(rTarget, dist * 0.45);

                      const style = edgeStyle(edge.relation);
                      let edgeOpacity = edge.relation === "related" ? 0.55 : 0.8;
                      let strokeWidth = edge.relation === "contradicts" ? 2 : 1.4;

                      if (hasActivation && activation) {
                        const hs = activation.min_hops[edge.source];
                        const ht = activation.min_hops[edge.target];
                        const bothActive = hs !== undefined && ht !== undefined && hs <= playHop && ht <= playHop;
                        const isPropagationEdge = bothActive && Math.abs(hs - ht) <= 1;
                        if (isPropagationEdge) {
                          edgeOpacity = 0.95;
                          strokeWidth = 2.4;
                        } else {
                          edgeOpacity = 0.14;
                          strokeWidth = 1;
                        }
                      } else if (selectedId && (edge.source === selectedId || edge.target === selectedId)) {
                        edgeOpacity = 1;
                        strokeWidth = 2.2;
                      }

                      return (
                        <line
                          key={`${edge.source}->${edge.target}:${edge.relation}`}
                          x1={p1.x}
                          y1={p1.y}
                          x2={x2}
                          y2={y2}
                          stroke={style.stroke}
                          strokeWidth={strokeWidth}
                          strokeDasharray={style.dash}
                          strokeOpacity={edgeOpacity}
                          markerEnd={style.marker}
                        />
                      );
                    })}
                  </g>

                  {/* 节点图层 */}
                  <g>
                    {visibleNodes.map((n) => {
                      const pos = positions[n.id];
                      if (!pos) return null;
                      const r = nodeRadius(n.importance);
                      const fill = nodeColor(n);
                      const isSelected = selectedId === n.id;
                      const isSeed = seedIds.includes(n.id);
                      const isSearchHit = searchText.trim() !== "" && searchMatchSet.has(n.id);

                      const hop = activation?.min_hops[n.id];
                      const actScore = activation?.activations[n.id];
                      const isRevealed = hasActivation && hop !== undefined && actScore !== undefined && actScore > 0 && hop <= playHop;
                      const opacity = hasActivation ? (isRevealed ? 1 : 0.22) : 1;
                      const ringColor = isRevealed ? palette.hopRings[Math.min(hop, palette.hopRings.length - 1)] : palette.accent;
                      const showLabel = isSelected || isSeed || isRevealed || isSearchHit || visibleNodes.length <= 28 || transform.k >= 1.15;

                      return (
                        <g
                          key={n.id}
                          data-node-id={n.id}
                          transform={`translate(${pos.x}, ${pos.y})`}
                          opacity={opacity}
                          className="cursor-pointer outline-none"
                          tabIndex={0}
                          role="button"
                          aria-pressed={isSelected}
                          aria-label={`记忆节点：${truncate(n.content, 24)}（${LAYER_LABEL[isArchived(n) ? "archived" : n.layer] ?? n.layer}）`}
                          onPointerDown={(e) => onNodePointerDown(e, n.id)}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleNodeClick(n.id, e.shiftKey);
                          }}
                          onDoubleClick={(e) => {
                            e.stopPropagation();
                            handleNodeDoubleClick(n.id);
                          }}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              e.stopPropagation();
                              selectNodeFromInteraction(n.id, e.shiftKey);
                            }
                          }}
                        >
                          {/* 扩散跳数/选中外环 */}
                          {(isRevealed || isSelected || isSeed || isSearchHit) && (
                            <circle
                              r={r + (isSelected ? 5 : 4)}
                              fill="none"
                              stroke={isRevealed ? ringColor : isSearchHit ? palette.warn : palette.accent}
                              strokeWidth={isSelected || isRevealed ? 2.4 : 1.8}
                              strokeDasharray={isSeed && !isRevealed ? "4 2" : undefined}
                            />
                          )}

                          <circle
                            r={r}
                            fill={fill}
                            stroke={palette.surface}
                            strokeWidth={1.8}
                          />

                          {/* 节点内部简洁标识（种子/重要度） */}
                          {isSeed && (
                            <text
                              textAnchor="middle"
                              dominantBaseline="central"
                              fontSize="9.5"
                              fontWeight="700"
                              fill="#ffffff"
                              pointerEvents="none"
                            >
                              S
                            </text>
                          )}

                          {/* 扩散跳数与激活分标签 */}
                          {isRevealed && (
                            <g transform={`translate(${r + 5}, ${-r - 2})`} pointerEvents="none">
                              <rect
                                x={-2}
                                y={-9}
                                rx={3}
                                width={hop === 0 ? 24 : 58}
                                height={15}
                                fill={palette.surface}
                                stroke={ringColor}
                                strokeWidth={1.2}
                              />
                              <text x={2} y={1.5} fontSize="10" fontWeight="600" fill={ringColor} style={{ fontVariantNumeric: "tabular-nums" }}>
                                {hop === 0 ? "H0" : `H${hop} · ${actScore.toFixed(2)}`}
                              </text>
                            </g>
                          )}

                          {/* 节点内容短标签 */}
                          {showLabel && (
                            <text
                              y={r + 13}
                              textAnchor="middle"
                              fontSize="11"
                              fontWeight={isSelected || isRevealed ? "600" : "400"}
                              fill={palette.ink}
                              stroke={palette.bg}
                              strokeWidth={3}
                              paintOrder="stroke"
                              pointerEvents="none"
                            >
                              {truncate(n.content, 14)}
                            </text>
                          )}
                        </g>
                      );
                    })}
                  </g>
                </g>
              </svg>

              {/* 扩散阶段播放条浮层（仅激活后展示） */}
              {hasActivation && (
                <div className="absolute left-3 top-3 flex flex-wrap items-center gap-1.5 rounded-md border border-line bg-surface/95 px-2.5 py-1.5 text-[12px] shadow-sm">
                  <span className="font-medium text-accent tabular-nums">
                    BFS 扩散：H{playHop} / H{maxObservedHop}
                  </span>
                  <span className="text-muted tabular-nums">· 激活 {rankedActivations.length} 节点</span>
                  <div className="ml-1 flex items-center gap-1">
                    {Array.from({ length: maxObservedHop + 1 }, (_, h) => (
                      <button
                        key={h}
                        type="button"
                        onClick={() => {
                          setIsPlaying(false);
                          setPlayHop(h);
                        }}
                        className={`rounded px-1.5 py-0.5 text-[11px] tabular-nums transition-colors ${
                          playHop === h ? "bg-accent-solid text-white" : "bg-subtle text-muted hover:text-ink"
                        }`}
                      >
                        H{h}
                      </button>
                    ))}
                    <button
                      type="button"
                      className="btn btn-ghost !px-1.5 !py-0.5 text-[11.5px]"
                      onClick={replayActivation}
                      title="重播逐跳扩散"
                    >
                      <RotateCcw size={12} /> 重播
                    </button>
                  </div>
                </div>
              )}

              {/* 右下角缩放按钮 */}
              <div className="absolute bottom-3 right-3 flex flex-col gap-1 rounded-md border border-line bg-surface/95 p-1 shadow-sm">
                <button type="button" className="btn btn-ghost !p-1" onClick={() => zoomBy(1.2)} aria-label="放大画布" title="放大">
                  <ZoomIn size={15} />
                </button>
                <button type="button" className="btn btn-ghost !p-1" onClick={() => zoomBy(1 / 1.2)} aria-label="缩小画布" title="缩小">
                  <ZoomOut size={15} />
                </button>
                <button type="button" className="btn btn-ghost !p-1" onClick={resetView} aria-label="适应窗口" title="重置视角">
                  <Maximize2 size={14} />
                </button>
              </div>

              {/* 左下角图例 */}
              <div className="pointer-events-none absolute bottom-3 left-3 hidden max-w-[72%] flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-line bg-surface/95 px-2.5 py-1.5 text-[11px] text-muted shadow-sm sm:flex">
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: palette.episodic }} /> 情景
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: palette.semantic }} /> 语义
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: palette.archived }} /> 归档
                </span>
                <span className="text-line">|</span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3.5" style={{ backgroundColor: palette.relatedEdge }} /> related
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3.5" style={{ backgroundColor: palette.elaboratesEdge }} /> elaborates
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3.5" style={{ backgroundColor: palette.causesEdge }} /> causes →
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0 w-3.5 border-t-2 border-dashed" style={{ borderColor: palette.contradictsEdge }} /> contradicts
                </span>
              </div>
            </>
          )}
        </section>

        {/* 右侧检查器侧栏 */}
        <aside className="w-full shrink-0 space-y-3 bg-surface p-3.5 md:w-80 md:overflow-y-auto lg:w-96" aria-label="图谱检查器与扩散控制">
          {/* 1. 多跳 BFS 激活扩散控制卡 */}
          <section className="card space-y-2.5 p-3">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-1.5 text-[13px] font-semibold">
                <Sparkles size={14} className="text-accent" aria-hidden /> 多跳 BFS 激活扩散
              </h2>
              {seedIds.length > 0 && (
                <button type="button" className="text-[11.5px] text-muted hover:text-ink" onClick={() => setSeedIds([])}>
                  清空种子 ({seedIds.length})
                </button>
              )}
            </div>

            <p className="text-[11.5px] leading-relaxed text-muted">
              单击节点设为种子，双击直接触发扩散；按住 <kbd className="rounded border border-line bg-subtle px-1 py-0.5 text-[10.5px]">Shift</kbd> 点击或在下方详情中可组合多个种子。
            </p>

            {/* 种子节点列表 */}
            <div className="flex min-h-[28px] flex-wrap items-center gap-1.5 rounded-md border border-line bg-bg px-2 py-1.5">
              {seedIds.length === 0 ? (
                <span className="text-[11.5px] text-muted">尚未选择种子节点</span>
              ) : (
                seedIds.map((id) => {
                  const n = nodeMap.get(id);
                  return (
                    <span
                      key={id}
                      className="inline-flex max-w-full items-center gap-1 rounded bg-accent-soft px-1.5 py-0.5 text-[11.5px] font-medium text-accent"
                    >
                      <button type="button" className="truncate max-w-[140px]" onClick={() => focusNode(id)} title={n?.content ?? id}>
                        {n ? truncate(n.content, 12) : id}
                      </button>
                      <button type="button" onClick={() => toggleSeed(id)} aria-label={`移除种子 ${id}`}>
                        <X size={11} />
                      </button>
                    </span>
                  );
                })
              )}
            </div>

            {/* 参数滑块 */}
            <div className="grid grid-cols-2 gap-3">
              <label className="block space-y-1">
                <div className="flex items-center justify-between text-[12px]">
                  <span className="text-muted">最大跳数</span>
                  <span className="font-medium tabular-nums">{maxHops} 跳</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={maxHops}
                  onChange={(e) => setMaxHops(Number(e.target.value))}
                  className="w-full"
                />
              </label>

              <label className="block space-y-1">
                <div className="flex items-center justify-between text-[12px]">
                  <span className="text-muted">衰减系数</span>
                  <span className="font-medium tabular-nums">{decay.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={decay}
                  onChange={(e) => setDecay(Number(e.target.value))}
                  className="w-full"
                />
              </label>
            </div>

            <div className="flex flex-col gap-1.5">
              <button
                type="button"
                className="btn btn-primary w-full"
                disabled={activating || (!seedIds.length && !selectedId)}
                onClick={() => void runActivation()}
              >
                <Play size={13} aria-hidden />
                {activating ? "扩散计算中…" : "触发 BFS 激活扩散"}
              </button>

              <button
                type="button"
                className="btn w-full"
                disabled={activating || !nodes.length}
                onClick={runDemoMultiHop}
              >
                <Wand2 size={13} aria-hidden />
                一键示范多跳扩散
              </button>
            </div>

            {activationHasNoNeighbors && (
              <div
                role="status"
                className="flex items-start gap-2 rounded-md border border-warn/35 bg-warn/10 px-2.5 py-2 text-[12px] leading-relaxed text-warn"
              >
                <Info size={14} className="mt-0.5 shrink-0" aria-hidden />
                <span>该节点暂无关联边，可换选带连线的节点或点击‘一键示范多跳扩散’</span>
              </div>
            )}

            {activateError !== null && <ErrorBox error={activateError} onRetry={() => void runActivation()} />}
          </section>

          {/* 2. 选中节点详情 */}
          <section className="card space-y-2.5 p-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-[13px] font-semibold">节点记忆详情</h2>
              {selectedNode && (
                <button
                  type="button"
                  className={`btn !px-2 !py-0.5 text-[11.5px] ${seedIds.includes(selectedNode.id) ? "border-accent bg-accent-soft text-accent" : ""}`}
                  onClick={() => toggleSeed(selectedNode.id)}
                >
                  {seedIds.includes(selectedNode.id) ? (
                    <>
                      <Check size={12} /> 已为种子
                    </>
                  ) : (
                    <>
                      <Plus size={12} /> 加入种子
                    </>
                  )}
                </button>
              )}
            </div>

            {!selectedNode ? (
              <p className="py-4 text-center text-[12.5px] text-muted">点击左侧图谱中的任意节点查看完整详情与邻接边。</p>
            ) : (
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <LayerBadge layer={selectedNode.layer} archived={isArchived(selectedNode)} />
                  <span className="text-[11.5px] text-muted tabular-nums">ID: {selectedNode.id.slice(0, 12)}</span>
                  {activation?.activations[selectedNode.id] !== undefined && (
                    <span className="ml-auto rounded bg-accent-soft px-1.5 py-0.5 text-[11px] font-semibold text-accent tabular-nums">
                      H{activation.min_hops[selectedNode.id] ?? 0} · {activation.activations[selectedNode.id].toFixed(2)}
                    </span>
                  )}
                </div>

                <p className="rounded-md bg-bg p-2.5 text-[12.5px] leading-relaxed">{selectedNode.content}</p>

                <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-[12px]">
                  <div className="flex items-center justify-between">
                    <dt className="text-muted">重要度</dt>
                    <dd className="font-medium tabular-nums">{selectedNode.importance.toFixed(1)} / 10</dd>
                  </div>
                  <div className="flex items-center justify-between">
                    <dt className="text-muted">稳定性 S</dt>
                    <dd className="font-medium tabular-nums">{selectedNode.stability.toFixed(2)}</dd>
                  </div>
                  <div className="flex items-center justify-between">
                    <dt className="text-muted">召回次数</dt>
                    <dd className="font-medium tabular-nums">{selectedNode.recall_count}</dd>
                  </div>
                  <div className="flex items-center justify-between">
                    <dt className="text-muted">时间</dt>
                    <dd className="truncate tabular-nums">{fmtTime(selectedNode.last_recalled || selectedNode.timestamp)}</dd>
                  </div>
                </dl>

                <div className="flex items-center justify-between text-[12px]">
                  <span className="text-muted">当前可提取度 R</span>
                  <RetrievabilityBar value={selectedNode.retrievability} />
                </div>

                {selectedNode.tags.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {selectedNode.tags.map((tag) => (
                      <span key={tag} className="rounded bg-subtle px-1.5 py-0.5 text-[11px] text-muted">
                        #{tag}
                      </span>
                    ))}
                  </div>
                )}

                {/* 相邻边列表 */}
                <div className="border-t border-line pt-2">
                  <div className="mb-1.5 flex items-center justify-between text-[12px]">
                    <span className="font-medium">相邻关联边</span>
                    <span className="tabular-nums text-muted">{adjacentEdges.length} 条</span>
                  </div>
                  {adjacentEdges.length === 0 ? (
                    <p className="text-[12px] leading-relaxed text-muted">
                      该节点暂无关联边，可换选带连线的节点或点击‘一键示范多跳扩散’。
                    </p>
                  ) : (
                    <ul className="max-h-44 space-y-1 overflow-y-auto pr-0.5">
                      {adjacentEdges.map(({ edge, neighborId, direction }, i) => {
                        const neighbor = nodeMap.get(neighborId);
                        if (!neighbor) return null;
                        const relText = RELATION_LABEL[edge.relation] ?? edge.relation;
                        return (
                          <li key={`${neighborId}-${edge.relation}-${i}`}>
                            <button
                              type="button"
                              onClick={() => focusNode(neighborId)}
                              className="flex w-full items-start gap-2 rounded-md border border-transparent bg-bg px-2 py-1.5 text-left text-[12px] transition-colors hover:border-line hover:bg-subtle"
                            >
                              <span
                                className={`mt-0.5 shrink-0 rounded px-1 py-0.2 text-[10.5px] font-medium ${
                                  edge.relation === "contradicts"
                                    ? "bg-danger/15 text-danger"
                                    : edge.relation === "causes"
                                      ? "bg-semantic/15 text-semantic"
                                      : edge.relation === "elaborates"
                                        ? "bg-episodic/15 text-episodic"
                                        : "bg-subtle text-muted"
                                }`}
                              >
                                {direction === "out" ? "出" : "入"} · {relText}
                              </span>
                              <span className="min-w-0 flex-1 line-clamp-2 leading-snug">{neighbor.content}</span>
                              <span className="shrink-0 tabular-nums text-[11px] text-muted">{edge.weight.toFixed(2)}</span>
                              <ArrowRight size={12} className="mt-0.5 shrink-0 text-muted" aria-hidden />
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* 3. 扩散结果排序列表 */}
          {hasActivation && (
            <section className="card space-y-2 p-3">
              <div className="flex items-center justify-between">
                <h2 className="text-[13px] font-semibold">扩散激活排序</h2>
                <span className="text-[11.5px] text-muted tabular-nums">共 {rankedActivations.length} 个</span>
              </div>
              {rankedActivations.length === 0 ? (
                <p className="py-2 text-[12px] text-muted">未扩散到关联节点。</p>
              ) : (
                <ul className="max-h-60 space-y-1 overflow-y-auto pr-0.5">
                  {rankedActivations.map((item, idx) => (
                    <li key={item.id}>
                      <button
                        type="button"
                        onClick={() => focusNode(item.id)}
                        className={`flex w-full items-start gap-2 rounded-md border px-2 py-1.5 text-left text-[12px] transition-colors ${
                          selectedId === item.id ? "border-accent bg-accent-soft/60" : "border-transparent bg-bg hover:border-line hover:bg-subtle"
                        }`}
                      >
                        <span className="w-4 shrink-0 text-[11px] font-semibold text-muted tabular-nums">#{idx + 1}</span>
                        <span className="shrink-0 rounded bg-subtle px-1 py-0.5 text-[10.5px] font-semibold text-accent tabular-nums">
                          H{item.hop}
                        </span>
                        <span className="min-w-0 flex-1 line-clamp-2 leading-snug">{item.node?.content ?? item.id}</span>
                        <span className="shrink-0 font-semibold tabular-nums">{item.score.toFixed(2)}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}
        </aside>
      </div>

      {/* 重建图谱确认弹窗 */}
      {rebuildOpen && (
        <Modal
          title="重建记忆图谱"
          onClose={() => !rebuilding && setRebuildOpen(false)}
          footer={
            <>
              <button type="button" className="btn" onClick={() => setRebuildOpen(false)} disabled={rebuilding}>
                取消
              </button>
              <button type="button" className="btn btn-primary" onClick={handleRebuild} disabled={rebuilding}>
                {rebuilding ? "重建中…" : "确认重建"}
              </button>
            </>
          }
        >
          <p className="text-[13px] leading-relaxed text-ink">
            将根据当前记忆库中的所有有效记忆重新计算相似度建边并持久化图谱文件。原有手动调整的画布位置将重置。
          </p>
          {rebuildError !== null && <ErrorBox error={rebuildError} />}
        </Modal>
      )}
    </div>
  );
}
