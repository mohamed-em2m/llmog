import { Navigate, Route, Routes } from "react-router-dom";
import { Loader2 } from "lucide-react";
import { AppProvider, useAuthCheck } from "./state/AppContext";
import { logout } from "./lib/api";
import { Layout } from "./components/Layout";
import { LoginScreen } from "./components/LoginScreen";
import { EndpointPage } from "./pages/EndpointPage";
import { BatchPage } from "./pages/BatchPage";
import { DrawPage } from "./pages/DrawPage";
import { ClassifyPage } from "./pages/ClassifyPage";
import { PromptsPage } from "./pages/PromptsPage";
import { RealtimePage } from "./pages/RealtimePage";
import { RealtimeDrawPage } from "./pages/RealtimeDrawPage";

function Boot({ label }: { label: string }) {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center gap-3">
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
    </AppProvider>
  );
}
