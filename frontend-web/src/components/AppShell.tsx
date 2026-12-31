import { createContext, useContext, useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { Activity, BarChart3, Brain, Database, MessageSquare, Moon, Network, PanelLeftClose, PanelLeftOpen, Sun } from "lucide-react";
import { useHealth, useTheme } from "../hooks/hooks";

const HealthCtx = createContext<{ refresh: () => void }>({ refresh: () => {} });
export const useRefreshHealth = () => useContext(HealthCtx).refresh;

const NAV = [
  { to: "/", label: "对话与检索解释", icon: MessageSquare, end: true },
  { to: "/memories", label: "记忆库管理", icon: Database },
  { to: "/diagnostics", label: "五信号检索诊断", icon: Activity },
  { to: "/graph", label: "记忆图谱", icon: Network, soon: true },
  { to: "/dashboard", label: "遗忘与评测看板", icon: BarChart3, soon: true },
];

export default function AppShell() {
  const [isMobile, setIsMobile] = useState(() => (typeof window !== "undefined" ? window.innerWidth < 768 : false));
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const { dark, toggle } = useTheme();
  const { health, error, refresh } = useHealth();
  const c = health?.counts ?? {};

  useEffect(() => {
    const mq = window.matchMedia("(max-width: 767px)");
    const onChange = (e: MediaQueryListEvent) => {
      setIsMobile(e.matches);
      if (!e.matches) setMobileOpen(false);
    };
    setIsMobile(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const isCollapsed = isMobile ? !mobileOpen : collapsed;
  const toggleSidebar = () => (isMobile ? setMobileOpen((v) => !v) : setCollapsed((v) => !v));
  const statusDot = error ? "bg-danger" : health ? "bg-ok" : "bg-muted";
  const statusText = error ? "后端未连接（点击重试）" : health ? `已连接 · ${health.model}` : "连接中…";

  return (
    <HealthCtx.Provider value={{ refresh }}>
      <div className="relative flex h-full">
        {isMobile && mobileOpen && (
          <div className="fixed inset-0 z-30 bg-black/35" onClick={() => setMobileOpen(false)} aria-hidden />
        )}
        {isMobile && mobileOpen && <div className="w-14 shrink-0" aria-hidden />}
        <aside
          className={`flex shrink-0 flex-col border-r border-line bg-surface transition-[width] ${
            isMobile && mobileOpen ? "fixed inset-y-0 left-0 z-40 w-56 shadow-xl" : isCollapsed ? "w-14" : "w-56"
          }`}
        >
          <div className="flex h-12 items-center gap-2 border-b border-line px-3">
            <Brain size={20} className="shrink-0 text-accent" aria-hidden />
            {!isCollapsed && (
              <div className="min-w-0 leading-tight">
                <div className="truncate text-[13px] font-semibold">LongMem Agent</div>
                <div className="truncate text-[11px] text-muted">长期记忆工作台</div>
              </div>
            )}
          </div>
          <nav className="flex-1 space-y-0.5 p-2" aria-label="主导航">
            {NAV.map(({ to, label, icon: Icon, end, soon }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                title={label}
                onClick={() => isMobile && setMobileOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 rounded-md px-2.5 py-2 text-[13px] ${isActive ? "bg-accent-soft font-medium text-accent" : "text-ink hover:bg-subtle"}`
                }
              >
                <Icon size={16} className="shrink-0" aria-hidden />
                {!isCollapsed && <span className="truncate">{label}</span>}
                {!isCollapsed && soon && <span className="ml-auto rounded bg-subtle px-1 text-[10px] text-muted">待上线</span>}
              </NavLink>
            ))}
          </nav>
          <div className="space-y-2 border-t border-line p-2">
            {isCollapsed ? (
              <button
                type="button"
                onClick={refresh}
                title={statusText}
                aria-label={statusText}
                className="flex w-full items-center justify-center rounded-md py-1.5 hover:bg-subtle"
              >
                <span className={`h-2.5 w-2.5 rounded-full ${statusDot}`} />
              </button>
            ) : (
              <div
                className={`rounded-md bg-subtle p-2 text-[11.5px] ${error ? "cursor-pointer hover:opacity-90" : ""}`}
                onClick={error ? refresh : undefined}
                role={error ? "button" : undefined}
                tabIndex={error ? 0 : undefined}
                onKeyDown={error ? (e) => (e.key === "Enter" || e.key === " ") && refresh() : undefined}
                aria-live="polite"
              >
                <div className="mb-1 flex items-center gap-1.5">
                  <span className={`h-2 w-2 rounded-full ${statusDot}`} />
                  <span className="font-medium">{error ? "后端未连接 · 重试" : health ? "已连接" : "连接中…"}</span>
                </div>
                {health && (
                  <>
                    <div className="truncate text-muted" title={`${health.provider} / ${health.model}`}>
                      {health.model}
                    </div>
                    <div className="mt-1 tabular-nums text-muted">
                      情景 {c.episodic ?? 0} · 语义 {c.semantic ?? 0} · 归档 {c.archived ?? 0}
                    </div>
                  </>
                )}
              </div>
            )}
            <div className={`flex ${isCollapsed ? "flex-col items-center" : ""} gap-1`}>
              <button className="btn btn-ghost !p-1.5" onClick={toggle} aria-label={dark ? "切换浅色模式" : "切换深色模式"} title={dark ? "浅色模式" : "深色模式"}>
                {dark ? <Sun size={16} /> : <Moon size={16} />}
              </button>
              <button className="btn btn-ghost !p-1.5" onClick={toggleSidebar} aria-label={isCollapsed ? "展开导航" : "折叠导航"} title={isCollapsed ? "展开导航" : "折叠导航"}>
                {isCollapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
              </button>
            </div>
          </div>
        </aside>
        <main className="min-w-0 flex-1 overflow-hidden">
          <Outlet />
        </main>
      </div>
    </HealthCtx.Provider>
  );
}
