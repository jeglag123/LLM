import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type { Health } from "../types/api";

export function useTheme() {
  const [dark, setDark] = useState(() => {
    try {
      return localStorage.getItem("theme") === "dark";
    } catch {
      return false;
    }
  });
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("theme", dark ? "dark" : "light");
    } catch {
      /* 忽略受限存储环境 */
    }
  }, [dark]);
  return { dark, toggle: () => setDark((d) => !d) };
}

export function useHealth(intervalMs = 15000) {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.health(signal);
      if (!signal?.aborted) {
        setHealth(data);
        setError(null);
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError" && !signal?.aborted) setError(e as Error);
    }
  }, []);
  useEffect(() => {
    const ac = new AbortController();
    void refresh(ac.signal);
    const t = setInterval(() => void refresh(ac.signal), intervalMs);
    return () => {
      ac.abort();
      clearInterval(t);
    };
  }, [refresh, intervalMs]);
  return { health, error, refresh: () => void refresh() };
}

/** 加载一个异步资源，返回 loading / error / data 与 reload。 */
export function useAsync<T>(fn: (signal: AbortSignal) => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    fn(ac.signal)
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch((e) => {
        if ((e as Error).name !== "AbortError") setError(e);
      })
      .finally(() => !ac.signal.aborted && setLoading(false));
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);
  return { data, error, loading, reload: () => setTick((t) => t + 1) };
}

export function useDebounced<T>(value: T, ms = 300): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}
