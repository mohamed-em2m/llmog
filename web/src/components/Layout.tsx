import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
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
  Tags,
  X,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import { cx } from "../lib/format";
import { EndpointChip } from "./ServerHealthBadge";
import { TunnelBadge } from "./TunnelBadge";
import { RunActivityChip } from "./RunActivityChip";
import { ErrorBoundary } from "./ErrorBoundary";
import { IconButton } from "./ui";

const NAV_GROUPS = [
  {
    label: "Workspace",
    items: [
      { to: "/batch", label: "Batch Processing", short: "Batch", icon: Layers, title: "Batch Processing" },
      { to: "/classify", label: "Classify", short: "Classify", icon: Tags, title: "Image Classification" },
      { to: "/draw", label: "Draw & Recognize", short: "Draw", icon: PenTool, title: "Draw & Recognize" },
    ],
  },
  {
    label: "Live",
    items: [
      { to: "/realtime", label: "Real-Time Detection", short: "Live", icon: MonitorPlay, title: "Real-Time Detection" },
      { to: "/realtime-draw", label: "Real-Time Draw", short: "Live Draw", icon: ScanEye, title: "Real-Time Draw" },
    ],
  },
  {
    label: "Setup",
    items: [
      { to: "/endpoint", label: "Model & Endpoint", short: "Model", icon: SlidersHorizontal, title: "Model & Endpoint" },
      { to: "/prompts", label: "Prompt Templates", short: "Prompts", icon: BrainCircuit, title: "Prompt Templates" },
    ],
  },
];

const NAV = NAV_GROUPS.flatMap((group) => group.items);
const MOBILE_NAV = [
  NAV.find((item) => item.to === "/batch")!,
  NAV.find((item) => item.to === "/draw")!,
  NAV.find((item) => item.to === "/realtime")!,
];

function matchesPath(pathname: string, to: string): boolean {
  return pathname === to || pathname.startsWith(`${to}/`);
}

function Brand() {
  return (
    <Link to="/batch" className="flex items-center gap-2.5 rounded-xl px-2 py-1 no-underline">
      <div
        className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl shadow-sm"
        style={{ background: "var(--accent)", color: "var(--accent-ink)" }}
      >
        <ScanEye size={19} />
      </div>
      <div className="leading-tight">
        <div className="text-sm font-extrabold tracking-tight" style={{ color: "var(--text)" }}>
          LLM Detection
        </div>
        <div className="text-[10px] font-semibold uppercase tracking-[0.18em]" style={{ color: "var(--muted)" }}>
          Console
        </div>
      </div>
    </Link>
  );
}

function Toasts() {
  const { toasts, dismissToast } = useApp();
  return (
    <div className="pointer-events-none fixed bottom-24 right-4 z-[100] flex w-[min(92vw,380px)] flex-col gap-2 lg:bottom-5 lg:right-5">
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
            role={t.kind === "error" ? "alert" : "status"}
            className="pointer-events-auto flex animate-toast-in items-start justify-between gap-2 rounded-xl border px-4 py-3 text-sm font-medium shadow-lg"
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
  const { authRequired, onLogout, theme, toggleTheme } = useApp();
  const location = useLocation();
  const [drawer, setDrawer] = useState(false);
  const active = NAV.find((item) => matchesPath(location.pathname, item.to)) || NAV[0];
  const ActiveIcon = active.icon;
  const livePaths = ["/realtime", "/realtime-draw"];
  const onLive = livePaths.some((p) => matchesPath(location.pathname, p));
  const moreActive = !MOBILE_NAV.some((item) =>
    item.to === "/realtime" ? onLive : matchesPath(location.pathname, item.to),
  );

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
    <div className="flex h-full flex-col gap-4 p-3.5">
      <Brand />
      <nav className="scroll-thin flex flex-1 flex-col gap-4 overflow-auto pr-0.5">
        {NAV_GROUPS.map((group) => (
          <div key={group.label}>
            <div
              className="mb-1 px-3 text-[10px] font-bold uppercase tracking-[0.18em]"
              style={{ color: "var(--muted)" }}
            >
              {group.label}
            </div>
            <div className="flex flex-col gap-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    className={({ isActive }) => cx("nav-link group", isActive && "active")}
                  >
                    <Icon size={17} />
                    <span className="flex-1 truncate">{item.label}</span>
                    <ChevronRight
                      size={14}
                      className="opacity-0 transition-opacity group-hover:opacity-60"
                    />
                  </NavLink>
                );
              })}
            </div>
          </div>
        ))}
      </nav>
      <div className="flex items-center justify-between gap-2 border-t pt-3" style={{ borderColor: "var(--border)" }}>
        <span className="px-1 text-[10px] leading-tight" style={{ color: "var(--muted)" }}>
          Workspace settings
        </span>
        <div className="flex items-center gap-1.5">
          <IconButton
            onClick={toggleTheme}
            aria-label="Toggle light and dark theme"
            title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
          </IconButton>
          {authRequired ? (
            <IconButton onClick={onLogout} aria-label="Log out" title="Log out">
              <LogOut size={14} />
            </IconButton>
          ) : null}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen">
      <aside
        className="sticky top-0 hidden h-screen w-[228px] shrink-0 border-r lg:block"
        style={{ borderColor: "var(--border)", background: "var(--surface)" }}
      >
        {sidebar}
      </aside>

      {drawer ? (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div
            className="animate-backdrop-in absolute inset-0"
            style={{ background: "rgba(0,0,0,0.5)" }}
            onClick={() => setDrawer(false)}
          />
          <aside
            role="dialog"
            aria-modal="true"
            aria-label="Navigation menu"
            className="animate-slide-in-left absolute left-0 top-0 flex h-full w-[276px] flex-col border-r shadow-2xl"
            style={{ borderColor: "var(--border)", background: "var(--surface)" }}
          >
            <div className="flex items-center justify-end px-3 pt-3">
              <IconButton onClick={() => setDrawer(false)} aria-label="Close menu">
                <X size={16} />
              </IconButton>
            </div>
            <div className="min-h-0 flex-1">{sidebar}</div>
          </aside>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <header
          className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b px-4 backdrop-blur-md lg:px-8"
          style={{
            borderColor: "var(--border)",
            background: "color-mix(in srgb, var(--bg) 86%, transparent)",
          }}
        >
          <button
            type="button"
            className="flex h-9 w-9 items-center justify-center rounded-lg lg:hidden"
            onClick={() => setDrawer(true)}
            aria-label="Open menu"
            style={{ background: "var(--surface-2)", color: "var(--text)" }}
          >
            <Menu size={18} />
          </button>
          <div
            className="hidden min-w-0 flex-1 items-center gap-2 text-sm font-semibold sm:flex"
            style={{ color: "var(--text)" }}
          >
            <ActiveIcon size={16} style={{ color: "var(--accent)" }} />
            <span className="truncate">{active.title}</span>
          </div>
          <div className="flex flex-1 items-center justify-end gap-1.5 sm:flex-none sm:justify-start sm:gap-2">
            <RunActivityChip />
            <div className="hidden sm:block">
              <EndpointChip />
            </div>
            <TunnelBadge />
            <IconButton
              className="lg:hidden"
              onClick={toggleTheme}
              aria-label="Toggle color theme"
              title="Toggle light and dark theme"
            >
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
            </IconButton>
          </div>
        </header>

        <main className="w-full flex-1 px-4 py-5 pb-24 lg:px-6 lg:py-6 lg:pb-8">
          <ErrorBoundary resetKey={location.pathname}>
            <div key={location.pathname} className="animate-fade-in">
              <Outlet />
            </div>
          </ErrorBoundary>
        </main>
      </div>

      <nav
        className="fixed bottom-0 left-0 right-0 z-30 flex items-center justify-around border-t px-1 py-1 backdrop-blur-md lg:hidden"
        style={{
          borderColor: "var(--border)",
          background: "color-mix(in srgb, var(--surface) 94%, transparent)",
        }}
        aria-label="Primary navigation"
      >
        {MOBILE_NAV.map((item) => {
          const Icon = item.icon;
          const isActive =
            item.to === "/realtime"
              ? onLive
              : matchesPath(location.pathname, item.to);
          return (
            <NavLink
              key={item.to}
              to={item.to === "/realtime" && location.pathname.startsWith("/realtime-draw") ? "/realtime-draw" : item.to}
              className={cx(
                "flex min-h-[48px] min-w-0 flex-1 flex-col items-center justify-center gap-0.5 rounded-xl px-1 py-1 text-[11px] font-semibold transition-colors",
                isActive ? "text-[var(--accent-fg)]" : "text-[var(--muted)]",
              )}
              style={isActive ? { background: "var(--accent-soft)" } : undefined}
            >
              <Icon size={19} />
              <span className="truncate">{item.short}</span>
            </NavLink>
          );
        })}
        <button
          type="button"
          onClick={() => setDrawer(true)}
          className={cx(
            "flex min-h-[48px] min-w-0 flex-1 flex-col items-center justify-center gap-0.5 rounded-xl px-1 py-1 text-[11px] font-semibold",
            moreActive ? "text-[var(--accent-fg)]" : "text-[var(--muted)]",
          )}
          style={moreActive ? { background: "var(--accent-soft)" } : undefined}
        >
          <Menu size={19} />
          <span className="truncate">More</span>
        </button>
      </nav>
      <Toasts />
    </div>
  );
}
