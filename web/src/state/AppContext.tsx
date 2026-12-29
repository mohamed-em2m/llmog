import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  ApiError,
  authSession,
  cancelBatch,
  getMeta,
  getSettings,
  listRuns,
  saveSettings,
} from "../lib/api";
import type { BatchRun, Meta, Settings } from "../lib/types";

type ToastKind = "success" | "error" | "info";
interface Toast {
  id: number;
  message: string;
  kind: ToastKind;
}

export type ThemeId = "light" | "dark";
const THEME_ORDER: ThemeId[] = ["light", "dark"];

function prefersDark(): boolean {
  try {
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  } catch {
    return false;
  }
}

function normalizeTheme(raw: string | null): ThemeId {
  if (!raw) return prefersDark() ? "dark" : "light";
  if (raw === "dark" || raw === "terminal" || raw === "midnight") return "dark";
  return "light";
}

function readStoredTheme(): ThemeId {
  try {
    return normalizeTheme(localStorage.getItem("llmog.theme"));
  } catch {
    return prefersDark() ? "dark" : "light";
  }
}

function isActiveRun(run: BatchRun | undefined | null): boolean {
  return !!run && (run.status === "queued" || run.status === "running");
}

interface AppContextValue {
  settings: Settings | null;
  meta: Meta | null;
  loading: boolean;
  error: string | null;
  updateSettings: (patch: Partial<Settings>) => Promise<void>;
  reloadSettings: () => Promise<void>;
  theme: ThemeId;
  setTheme: (theme: ThemeId) => void;
  toggleTheme: () => void;
  toasts: Toast[];
  toast: (message: string, kind?: ToastKind) => void;
  dismissToast: (id: number) => void;
  authRequired: boolean;
  authenticated: boolean;
  onLogout: () => void;
  /** Global batch activity tracked across every page. */
  runs: BatchRun[];
  activeRun: BatchRun | null;
  queuedRuns: BatchRun[];
  refreshRuns: () => Promise<BatchRun[] | null>;
  cancelRun: (id: string) => Promise<void>;
}

const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useApp must be used inside AppProvider");
  return ctx;
}

export function AppProvider({
  children,
  authRequired,
  authenticated,
  onLogout,
}: {
  children: ReactNode;
  authRequired: boolean;
  authenticated: boolean;
  onLogout: () => void;
}) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const toastId = useRef(1);
  const [theme, setTheme] = useState<ThemeId>(readStoredTheme);
  const [runs, setRuns] = useState<BatchRun[]>([]);
  const runsRef = useRef<BatchRun[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.remove("light", "dark", "terminal", "midnight");
    root.classList.add(theme);
    root.dataset.theme = theme;
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute("content", theme === "dark" ? "#111513" : "#f4f7f5");
    }
    try {
      localStorage.setItem("llmog.theme", theme);
    } catch {
      /* ignore */
    }
  }, [theme]);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const toast = useCallback((message: string, kind: ToastKind = "info") => {
    const id = toastId.current++;
    setToasts((prev) => {
      const next = prev.filter((item) => item.message !== message).slice(-3);
      return [...next, { id, message, kind }];
    });
    const ttl = kind === "error" ? 8000 : kind === "success" ? 3600 : 4600;
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, ttl);
  }, []);

  const reloadSettings = useCallback(async () => {
    setError(null);
    try {
      const [s, m] = await Promise.all([getSettings(), getMeta()]);
      setSettings(s);
      setMeta(m);
    } catch (err) {
      const message =
        err instanceof ApiError ? err.message : "Could not load settings.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshRuns = useCallback(async () => {
    if (!authenticated) return null;
    try {
      const res = await listRuns();
      const next = res.runs || [];
      const previous = runsRef.current;
      runsRef.current = next;
      setRuns(next);
      // Notify about terminal transitions while the user is on another page.
      if (typeof window !== "undefined" && !window.location.pathname.startsWith("/batch")) {
        for (const item of next) {
          if (isActiveRun(item)) continue;
          const before = previous.find((p) => p.id === item.id);
          if (before && isActiveRun(before)) {
            if (item.status === "done") {
              toast(
                item.task === "reclassification"
                  ? "Reclassification complete."
                  : "Batch complete.",
                "success",
              );
            } else if (item.status === "error") {
              toast(item.error || "Batch failed.", "error");
            } else if (item.status === "cancelled") {
              toast("Batch cancelled.", "info");
            }
          }
        }
      }
      return next;
    } catch {
      return null;
    }
  }, [authenticated, toast]);

  useEffect(() => {
    if (!authenticated) {
      setLoading(false);
      return;
    }
    void reloadSettings();
    void refreshRuns();
  }, [authenticated, reloadSettings, refreshRuns]);

  const hasActiveRuns = useMemo(() => runs.some(isActiveRun), [runs]);
  useEffect(() => {
    if (!authenticated) return;
    const timer = window.setInterval(() => {
      void refreshRuns();
    }, hasActiveRuns ? 3000 : 8000);
    return () => window.clearInterval(timer);
  }, [authenticated, hasActiveRuns, refreshRuns]);

  const updateSettings = useCallback(
    async (patch: Partial<Settings>) => {
      const next = await saveSettings(patch);
      setSettings(next);
    },
    [],
  );

  const cancelRun = useCallback(
    async (id: string) => {
      try {
        const res = await cancelBatch(id);
        toast(res.message, res.ok ? "info" : "error");
        await refreshRuns();
      } catch (err) {
        toast(err instanceof Error ? err.message : "Cancel failed.", "error");
      }
    },
    [refreshRuns, toast],
  );

  const toggleTheme = useCallback(() => {
    setTheme((prev) => {
      const idx = THEME_ORDER.indexOf(prev);
      return THEME_ORDER[(idx + 1) % THEME_ORDER.length];
    });
  }, []);

  const activeRun = useMemo(
    () => runs.find((item) => item.status === "running") || null,
    [runs],
  );
  const queuedRuns = useMemo(
    () =>
      runs
        .filter((item) => item.status === "queued")
        .sort((a, b) => (a.started_at || 0) - (b.started_at || 0)),
    [runs],
  );

  const value = useMemo<AppContextValue>(
    () => ({
      settings,
      meta,
      loading,
      error,
      updateSettings,
      reloadSettings,
      theme,
      setTheme,
      toggleTheme,
      toasts,
      toast,
      dismissToast,
      authRequired,
      authenticated,
      onLogout,
      runs,
      activeRun,
      queuedRuns,
      refreshRuns,
      cancelRun,
    }),
    [
      settings,
      meta,
      loading,
      error,
      updateSettings,
      reloadSettings,
      theme,
      setTheme,
      toggleTheme,
      toasts,
      toast,
      dismissToast,
      authRequired,
      authenticated,
      onLogout,
      runs,
      activeRun,
      queuedRuns,
      refreshRuns,
      cancelRun,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useAuthCheck() {
  const [state, setState] = useState<{
    checking: boolean;
    required: boolean;
    authenticated: boolean;
  }>({ checking: true, required: false, authenticated: false });

  const check = useCallback(async () => {
    setState((prev) => ({ ...prev, checking: true }));
    try {
      const session = await authSession();
      setState({
        checking: false,
        required: session.required,
        authenticated: session.authenticated,
      });
    } catch {
      setState({ checking: false, required: false, authenticated: true });
    }
  }, []);

  useEffect(() => {
    void check();
  }, [check]);

  return { ...state, refresh: check };
}
