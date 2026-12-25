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
  X,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import { cx } from "../lib/format";
import { ServerHealthBadge } from "./ServerHealthBadge";
import { TunnelBadge } from "./TunnelBadge";
import { IconButton, Segmented } from "./ui";

const NAV_GROUPS = [
  {
    label: "Workspace",
    items: [
      { to: "/batch", label: "Batch Processing", short: "Batch", icon: Layers, title: "Batch Processing" },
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

function ThemeSwitch() {
  const { theme, setTheme } = useApp();
  return (
    <Segmented
      className="theme-segmented"
      value={theme}
      onChange={setTheme}
      options={[
        {
          value: "light",
          label: (
            <>
              <Sun size={12} /> Unsloth
            </>
          ),
        },
        {
          value: "dark",
          label: (
            <>
              <Moon size={12} /> Claude
            </>
          ),
        },
      ]}
    />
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
  const { authRequired, onLogout, theme, toggleTheme } = useApp();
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
      <div className="border-t pt-3" style={{ borderColor: "var(--border)" }}>
        <div
          className="mb-2 px-1 text-[10px] font-bold uppercase tracking-[0.16em]"
          style={{ color: "var(--muted)" }}
        >
          Appearance
        </div>
        <ThemeSwitch />
        <div className="mt-3 flex items-center justify-between gap-2 px-1">
          <span className="text-[10px] leading-tight" style={{ color: "var(--muted)" }}>
            React console
            <br />
            Cloudflare-ready
          </span>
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
        className="sticky top-0 hidden h-screen w-[252px] shrink-0 border-r lg:block"
        style={{ borderColor: "var(--border)", background: "var(--surface)" }}
      >
        {sidebar}
      </aside>

      {drawer ? (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div
            className="absolute inset-0"
            style={{ background: "rgba(0,0,0,0.45)" }}
            onClick={() => setDrawer(false)}
          />
          <aside
            className="absolute left-0 top-0 h-full w-[276px] border-r shadow-2xl"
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
          className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b px-4 backdrop-blur-md lg:px-8"
          style={{
            borderColor: "var(--border)",
            background: "color-mix(in srgb, var(--bg) 86%, transparent)",
          }}
        >
          <button
            className="flex h-8 w-8 items-center justify-center rounded-lg lg:hidden"
            onClick={() => setDrawer(true)}
            aria-label="Open menu"
            style={{ background: "var(--surface-2)", color: "var(--text)" }}
          >
            <Menu size={18} />
          </button>
          <div className="min-w-0 flex-1">
            <div
              className="flex items-center gap-1.5 truncate text-[11px] font-semibold uppercase tracking-[0.14em]"
              style={{ color: "var(--muted)" }}
            >
              <span>Console</span>
              <span style={{ color: "var(--border-strong)" }}>/</span>
              <span className="truncate" style={{ color: "var(--text)" }}>
                {active.title}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-1.5 sm:gap-2">
            <TunnelBadge />
            <div className="hidden items-center sm:flex">
              <ServerHealthBadge />
            </div>
            <IconButton
              className="lg:hidden"
              onClick={toggleTheme}
              aria-label="Toggle color theme"
              title={theme === "dark" ? "Switch to Unsloth light" : "Switch to Claude dark"}
            >
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
            </IconButton>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1560px] flex-1 px-4 py-5 pb-24 lg:px-8 lg:py-7 lg:pb-10">
          <Outlet />
        </main>
      </div>

      <nav
        className="fixed bottom-0 left-0 right-0 z-30 flex items-center justify-around border-t px-1 py-1.5 backdrop-blur-md lg:hidden"
        style={{
          borderColor: "var(--border)",
          background: "color-mix(in srgb, var(--surface) 94%, transparent)",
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
