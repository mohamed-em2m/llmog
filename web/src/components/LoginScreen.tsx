import { useState } from "react";
import { KeyRound, ScanEye, ShieldCheck } from "lucide-react";
import { login } from "../lib/api";
import { Button, Field, Spinner, TextInput } from "./ui";

export function LoginScreen({ onSuccess }: { onSuccess: () => void }) {
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!token.trim()) {
      setError("Enter the access token printed by the setup script.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await login(token.trim());
      onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center px-4 py-10">
      <div className="w-full max-w-md">
        <div className="mb-6 flex items-center gap-3">
          <div
            className="flex h-12 w-12 items-center justify-center rounded-2xl"
            style={{ background: "var(--accent)" }}
          >
            <ScanEye size={24} style={{ color: "var(--accent-ink)" }} />
          </div>
          <div>
            <div className="text-lg font-extrabold tracking-tight" style={{ color: "var(--text)" }}>
              LLM Detection Console
            </div>
            <div className="text-xs font-semibold uppercase tracking-[0.18em]" style={{ color: "var(--muted)" }}>
              Secure access
            </div>
          </div>
        </div>

        <form onSubmit={submit} className="panel flex flex-col gap-4 p-6">
          <div className="flex items-center gap-2 text-sm font-semibold" style={{ color: "var(--text)" }}>
            <ShieldCheck size={16} style={{ color: "var(--accent)" }} />
            This console is token-protected
          </div>
          <Field
            label="Access token"
            hint="Find it in the terminal output of scripts/setup_web.sh (also stored in .web_data/web_token)."
          >
            <div className="relative">
              <KeyRound
                size={15}
                className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2"
                style={{ color: "var(--muted)" }}
              />
              <TextInput
                autoFocus
                type="password"
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="Paste your token"
                className="pl-9"
              />
            </div>
          </Field>
          {error ? (
            <div
              className="rounded-lg border px-3 py-2 text-xs font-semibold"
              style={{
                borderColor: "var(--danger)",
                color: "var(--danger)",
                background: "color-mix(in srgb, var(--danger) 10%, transparent)",
              }}
            >
              {error}
            </div>
          ) : null}
          <Button type="submit" className="w-full" loading={busy}>
            {busy ? "Verifying…" : "Unlock console"}
          </Button>
          <div className="text-center text-[11px]" style={{ color: "var(--muted)" }}>
            Run setup without a token for open local access: <code>--no-auth</code>
          </div>
        </form>
        <div className="mt-4 text-center">
          <Spinner label="Static assets and the API are served from one origin." />
        </div>
      </div>
    </div>
  );
}
