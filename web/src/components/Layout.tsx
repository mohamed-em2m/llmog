import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  BrainCircuit,
  ChevronRight,
  Layers,
  LogOut,
  Menu,
  MonitorPlay,
  Moon,
  PenTool,
  ScanEye,
  SlidersHorizontal,
  Sun,
  X,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import { cx } from "../lib/format";
import { ServerHealthBadge } from "./ServerHealthBadge";
import { TunnelBadge } from "./TunnelBadge";
import { IconButton } from "./ui";

const NAV = [
  { to: "/endpoint", label: "Model & Endpoint", short: "Model", icon: SlidersHorizontal, title: "Model & Endpoint" },
  { to: "/batch", label: "Batch Processing", short: "Batch", icon: Layers, title: "Batch Processing" },
  { to: "/draw", label: "Draw & Recognize", short: "Draw", icon: PenTool, title: "Draw & Recognize" },
  { to: "/prompts", label: "Prompt Templates", short: "Prompts", icon: BrainCircuit, title: "Prompt Templates" },
  { to: "/realtime", label: "Real-Time Detection", short: "Live", icon: MonitorPlay, title: "Real-Time Detection" },
  { to: "/realtime-draw", label: "Real-Time Draw", short: "Live Draw", icon: ScanEye, title: "Real-Time Draw" },
];

function Brand() {
  return (
    <div className="flex items-center gap-2.5 px-2">
      <div
        className="flex h-9 w-9 items-center justify-center rounded-xl"
        style={{ background: "var(--accent)" }}
      >
        <ScanEye size={19} color="#fff8ec" />
      </div>
      <div className="leading-tight">
        <div className="text-sm font-extrabold tracking-tight" style={{ color: "var(--text)" }}>
          LLM Detection
        </div>
        <div className="text-[11px] font-semibold uppercase tracking-[0.16em]" style={{ color: "var(--muted)" }}>
          Console
        </div>
      </div>
    </div>
  );
}

function Toasts() {
  const { toasts, dismissToast } = useApp();
  return (
    <div className="pointer-events-none fixed bottom-5 right-5 z-[100] flex w-[min(92vw,380px)] flex-col gap-2">
      {toasts.map((t) => {
        const tone =
          t.kind === "success"
            ? "var(--ok)"
            : t.kind === "error"
              ? "var(--danger)"
              : "var(--accent)";
        return (
          <div
            key={t.id}
            className="pointer-events-auto flex animate-fade-in items-start justify-between gap-2 rounded-xl border px-4 py-3 text-sm font-medium shadow-lg"
            style={{
              background: "var(--surface)",
              borderColor: tone,
              color: "var(--text)",
              borderLeftWidth: 4,
            }}
          >
            <span className="min-w-0 flex-1 break-words">{t.message}</span>
            <button
              type="button"
              onClick={() => dismissToast(t.id)}
              aria-label="Dismiss notification"
              className="mt-0.5 shrink-0 opacity-60 transition-opacity hover:opacity-100"
            >
              <X size={14} />
            </button>
          </div>
        );
      })}
    </div>
  );
}

export function Layout() {
  const { theme, toggleTheme, authRequired, onLogout } = useApp();
  const location = useLocation();
  const [drawer, setDrawer] = useState(false);
  const active = NAV.find((item) => location.pathname.startsWith(item.to)) || NAV[0];

  useEffect(() => {
    setDrawer(false);
  }, [location.pathname]);

  useEffect(() => {
    if (!drawer) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawer(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawer]);

  const sidebar = (
    <div className="flex h-full flex-col gap-5 p-4">
      <Brand />
      <nav className="flex flex-1 flex-col gap-1">
        {NAV.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) => cx("nav-link", isActive && "active")}
            >
              <Icon size={17} />
              <span className="flex-1">{item.label}</span>
              <ChevronRight size={14} className="opacity-40" />
            </NavLink>
          );
        })}
      </nav>
      <div className="divider" />
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
          {theme === "dark"
            ? "Warm dark"
            : theme === "terminal"
              ? "Terminal"
              : theme === "midnight"
                ? "Midnight"
                : "Warm light"}
        </span>
        <div className="flex items-center gap-1.5">
          <IconButton onClick={toggleTheme} aria-label="Toggle theme" title="Toggle theme">
            {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
          </IconButton>
          {authRequired ? (
            <IconButton onClick={onLogout} aria-label="Log out" title="Log out">
              <LogOut size={15} />
            </IconButton>
          ) : null}
        </div>
      </div>
      <div className="text-[10px] leading-relaxed" style={{ color: "var(--muted)" }}>
        React console · Python backend · Cloudflare Tunnel
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen">
      <aside
        className="sticky top-0 hidden h-screen w-[264px] shrink-0 border-r lg:block"
        style={{ borderColor: "var(--border)", background: "var(--surface)" }}
      >
        {sidebar}
      </aside>

      {drawer ? (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div
            className="absolute inset-0"
            style={{ background: "rgba(12,9,6,0.55)" }}
            onClick={() => setDrawer(false)}
          />
          <aside
            className="absolute left-0 top-0 h-full w-[280px] border-r"
            style={{ borderColor: "var(--border)", background: "var(--surface)" }}
          >
            <div className="flex justify-end p-2">
              <IconButton onClick={() => setDrawer(false)} aria-label="Close menu">
                <X size={16} />
              </IconButton>
            </div>
            {sidebar}
          </aside>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <header
          className="sticky top-0 z-30 flex items-center gap-3 border-b px-4 py-3 backdrop-blur-md lg:px-7"
          style={{
            borderColor: "var(--border)",
            background: "color-mix(in srgb, var(--bg) 82%, transparent)",
          }}
        >
          <button
            className="lg:hidden"
            onClick={() => setDrawer(true)}
            aria-label="Open menu"
          >
            <Menu size={20} />
          </button>
          <div className="min-w-0 flex-1">
            <div className="truncate text-base font-extrabold tracking-tight" style={{ color: "var(--text)" }}>
              {active.title}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <TunnelBadge />
            <div className="hidden items-center gap-2 sm:flex">
              <ServerHealthBadge />
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1560px] flex-1 px-4 py-5 pb-20 lg:px-7 lg:py-6 lg:pb-6">
          <Outlet />
        </main>
      </div>
      <nav
        className="fixed bottom-0 left-0 right-0 z-30 flex items-center justify-around border-t px-1 py-1.5 backdrop-blur-md lg:hidden"
        style={{
          borderColor: "var(--border)",
          background: "color-mix(in srgb, var(--surface) 92%, transparent)",
        }}
        aria-label="Bottom navigation"
      >
        {NAV.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                cx(
                  "flex min-w-0 flex-1 flex-col items-center gap-0.5 rounded-xl px-1 py-1 text-[10px] font-semibold transition-colors",
                  isActive ? "text-[var(--accent)]" : "text-[var(--muted)]",
                )
              }
            >
              <Icon size={18} />
              <span className="truncate">{item.short}</span>
            </NavLink>
          );
        })}
      </nav>
      <Toasts />
    </div>
  );
}
