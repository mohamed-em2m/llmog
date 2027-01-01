import { Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { Loader2 } from "lucide-react";
import { AppProvider, useAuthCheck } from "./state/AppContext";
import { logout } from "./lib/api";
import { Layout } from "./components/Layout";
import { LoginScreen } from "./components/LoginScreen";

const EndpointPage = lazy(() =>
  import("./pages/EndpointPage").then((m) => ({ default: m.EndpointPage })),
);
const BatchPage = lazy(() =>
  import("./pages/BatchPage").then((m) => ({ default: m.BatchPage })),
);
const DrawPage = lazy(() =>
  import("./pages/DrawPage").then((m) => ({ default: m.DrawPage })),
);
const ClassifyPage = lazy(() =>
  import("./pages/ClassifyPage").then((m) => ({ default: m.ClassifyPage })),
);
const PromptsPage = lazy(() =>
  import("./pages/PromptsPage").then((m) => ({ default: m.PromptsPage })),
);
const RealtimePage = lazy(() =>
  import("./pages/RealtimePage").then((m) => ({ default: m.RealtimePage })),
);
const RealtimeDrawPage = lazy(() =>
  import("./pages/RealtimeDrawPage").then((m) => ({ default: m.RealtimeDrawPage })),
);

function Boot({ label, compact = false }: { label: string; compact?: boolean }) {
  return (
    <div
      className={
        compact
          ? "flex min-h-[40vh] flex-col items-center justify-center gap-3"
          : "flex min-h-screen flex-col items-center justify-center gap-3"
      }
    >
      <Loader2 size={26} className="animate-spin" style={{ color: "var(--accent)" }} />
      <div className="text-sm font-semibold" style={{ color: "var(--muted)" }}>
        {label}
      </div>
    </div>
  );
}

export default function App() {
  const auth = useAuthCheck();

  if (auth.checking) return <Boot label="Connecting to the console…" />;

  if (auth.required && !auth.authenticated) {
    return <LoginScreen onSuccess={auth.refresh} />;
  }

  return (
    <AppProvider
      authRequired={auth.required}
      authenticated={auth.authenticated}
      onLogout={async () => {
        await logout();
        auth.refresh();
      }}
    >
      <Suspense fallback={<Boot label="Loading page…" compact />}>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/endpoint" element={<EndpointPage />} />
            <Route path="/batch" element={<BatchPage />} />
            <Route path="/classify" element={<ClassifyPage />} />
            <Route path="/draw" element={<DrawPage />} />
            <Route path="/prompts" element={<PromptsPage />} />
            <Route path="/realtime" element={<RealtimePage />} />
            <Route path="/realtime-draw" element={<RealtimeDrawPage />} />
            <Route path="*" element={<Navigate to="/batch" replace />} />
          </Route>
        </Routes>
      </Suspense>
    </AppProvider>
  );
}
