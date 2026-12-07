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
  getMeta,
  getSettings,
  saveSettings,
} from "../lib/api";
import type { Meta, Settings } from "../lib/types";

type ToastKind = "success" | "error" | "info";
interface Toast {
  id: number;
  message: string;
  kind: ToastKind;
}

interface AppContextValue {
  settings: Settings | null;
  meta: Meta | null;
  loading: boolean;
  error: string | null;
  updateSettings: (patch: Partial<Settings>) => Promise<void>;
  reloadSettings: () => Promise<void>;
  theme: "light" | "dark";
  toggleTheme: () => void;
  toasts: Toast[];
  toast: (message: string, kind?: ToastKind) => void;
  dismissToast: (id: number) => void;
  authRequired: boolean;
  authenticated: boolean;
  onLogout: () => void;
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
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    try {
      return (localStorage.getItem("llmog.theme") as "light" | "dark") || "light";
    } catch {
      return "light";
    }
  });

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("dark", theme === "dark");
    root.classList.toggle("light", theme !== "dark");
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
    setToasts((prev) => [...prev, { id, message, kind }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4600);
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

  useEffect(() => {
    if (!authenticated) {
      setLoading(false);
      return;
    }
    void reloadSettings();
  }, [authenticated, reloadSettings]);

  const updateSettings = useCallback(
    async (patch: Partial<Settings>) => {
      const next = await saveSettings(patch);
      setSettings(next);
    },
    [],
  );

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  const value = useMemo<AppContextValue>(
    () => ({
      settings,
      meta,
      loading,
      error,
      updateSettings,
      reloadSettings,
      theme,
      toggleTheme,
      toasts,
      toast,
      dismissToast,
      authRequired,
      authenticated,
      onLogout,
    }),
    [
      settings,
      meta,
      loading,
      error,
      updateSettings,
      reloadSettings,
      theme,
      toggleTheme,
      toasts,
      toast,
      dismissToast,
      authRequired,
      authenticated,
      onLogout,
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
