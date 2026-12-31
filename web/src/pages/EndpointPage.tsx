import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Download,
  FileText,
  Globe,
  Info,
  Play,
  RefreshCw,
  Server as ServerIcon,
  SlidersHorizontal,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import {
  clearServerLogs,
  getServerLogs,
  getServerStatus,
  startServer,
  stopServer,
  subscribeSse,
  testEndpoint,
  withToken,
} from "../lib/api";
import type {
  DecisionsSettings,
  EndpointMode,
  ExternalSettings,
  LocalServerSettings,
  ServerStatus,
} from "../lib/types";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardHeader,
  Collapsible,
  Field,
  PageHeader,
  SaveBar,
  Segmented,
  Select,
  Spinner,
  TextInput,
  Toggle,
} from "../components/ui";
import { downloadUrl, formatDuration, formatTime } from "../lib/format";
import { isDirty, snapshot } from "../lib/dirty";

interface StartSnapshot {
  phase: string;
  starting: boolean;
  messages: { ts: number; text: string }[];
  error: string | null;
}

interface TestResult {
  ok: boolean;
  message: string;
  models?: string[];
  model_available?: boolean;
  box_support?: boolean;
}

const BACKENDS = [
  { label: "llama.cpp (native binary)", value: "llama_cpp" },
  { label: "llama-cpp-python (bundled)", value: "llama_cpp_python" },
  { label: "vLLM (CUDA)", value: "vllm" },
];

const EMPTY_DECISIONS: DecisionsSettings = {
  base_url: "",
  api_key: "",
  model: "",
  min_confidence: 0,
  box_min_confidence: 0.5,
  existence_threshold: 0.5,
  timeout: 90,
  retries: 3,
  max_instances: 5,
  coord_mode: "box",
  grid_cells: 10,
};

function TestResultAlert({ result }: { result: TestResult }) {
  const warnings: string[] = [];
  if (result.ok) {
    if (result.model_available === false) {
      warnings.push(
        "The configured model was not found in the provider's /models list — it may still work if the name is an alias.",
      );
    }
    if (result.box_support === false) {
      warnings.push(
        "This model does not support Box detection (requires Jev 1.14+). Classification works, but detection will fail.",
      );
    }
  }
  return (
    <div className="mt-3 flex flex-col gap-2">
      <Alert
        tone={result.ok ? (warnings.length ? "warn" : "ok") : "danger"}
        title={result.ok ? (warnings.length ? "Connected with warnings" : "Connection OK") : "Connection failed"}
      >
        {result.message}
      </Alert>
      {warnings.map((w) => (
        <div
          key={w}
          className="flex items-start gap-2 rounded-lg px-2.5 py-1.5 text-xs"
          style={{
            background: "color-mix(in srgb, var(--warn) 12%, transparent)",
            color: "var(--warn-fg)",
          }}
        >
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          <span>{w}</span>
        </div>
      ))}
    </div>
  );
}

function ModelInput({
  value,
  onChange,
  models,
  placeholder,
  listId,
}: {
  value: string;
  onChange: (value: string) => void;
  models?: string[];
  placeholder?: string;
  listId: string;
}) {
  const options = (models || []).slice(0, 100);
  return (
    <>
      <TextInput
        value={value}
        placeholder={placeholder}
        list={listId}
        onChange={(e) => onChange(e.target.value)}
      />
      {options.length ? (
        <datalist id={listId}>
          {options.map((m) => (
            <option key={m} value={m} />
          ))}
        </datalist>
      ) : null}
    </>
  );
}

export function EndpointPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const [mode, setMode] = useState<EndpointMode>("local");
  const [external, setExternal] = useState<ExternalSettings>({ url: "", api_key: "", model: "" });
  const [decisions, setDecisions] = useState<DecisionsSettings>(EMPTY_DECISIONS);
  const [local, setLocal] = useState<LocalServerSettings | undefined>(undefined);
  const [baseline, setBaseline] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [logs, setLogs] = useState("");
  const [testing, setTesting] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startEvents, setStartEvents] = useState<StartSnapshot | null>(null);
  const [testResult, setTestResult] = useState<TestResult | null>(null);
  const [liveLogs, setLiveLogs] = useState(true);
  const logRef = useRef<HTMLPreElement>(null);
  const eventsStopRef = useRef<(() => void) | null>(null);

  useEffect(() => () => eventsStopRef.current?.(), []);

  // Hydrate once (never clobber unsaved edits when settings update elsewhere).
  useEffect(() => {
    if (!settings || baseline !== null) return;
    const initial = {
      mode: settings.endpoint_mode,
      external: settings.external,
      decisions: settings.decisions,
      local: settings.local,
    };
    setMode(initial.mode);
    setExternal(initial.external);
    setDecisions(initial.decisions);
    setLocal(initial.local);
    setBaseline(snapshot(initial));
  }, [settings, baseline]);

  const draft = useMemo(
    () => ({ mode, external, decisions, local }),
    [mode, external, decisions, local],
  );
  const dirty = isDirty(snapshot(draft), baseline);

  useEffect(() => {
    if (!dirty) return;
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [dirty]);

  const refreshStatus = useCallback(async () => {
    try {
      setStatus(await getServerStatus());
    } catch {
      /* off-line */
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const timer = window.setInterval(refreshStatus, 5000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  useEffect(() => {
    if (!logRef.current) return;
    logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [logs]);

  const loadLogs = useCallback(async () => {
    try {
      const res = await getServerLogs(4000);
      setLogs(res.logs || "(no log output yet)");
      setStatus(res.status);
    } catch {
      /* ignore polling errors */
    }
  }, []);

  // Auto-tail logs while a local server is running.
  useEffect(() => {
    if (!status?.running || !liveLogs) return;
    void loadLogs();
    const timer = window.setInterval(() => void loadLogs(), 2500);
    return () => window.clearInterval(timer);
  }, [status?.running, liveLogs, loadLogs]);

  const persist = async () => {
    if (!local) return;
    setSaving(true);
    try {
      await updateSettings({
        endpoint_mode: mode,
        external,
        decisions,
        local,
      });
      setBaseline(snapshot(draft));
      toast("Endpoint settings saved.", "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not save.", "error");
    } finally {
      setSaving(false);
    }
  };

  const discard = () => {
    if (!settings) return;
    const next = {
      mode: settings.endpoint_mode,
      external: settings.external,
      decisions: settings.decisions,
      local: settings.local,
    };
    setMode(next.mode);
    setExternal(next.external);
    setDecisions(next.decisions);
    setLocal(next.local);
    setBaseline(snapshot(next));
    setTestResult(null);
  };

  const runTest = async () => {
    if (mode === "decisions") {
      setTesting(true);
      setTestResult(null);
      try {
        const result = await testEndpoint(
          decisions.base_url,
          decisions.api_key,
          decisions.model,
          "decisions",
        );
        setTestResult(result);
      } catch (err) {
        setTestResult({ ok: false, message: err instanceof Error ? err.message : "Test failed." });
      } finally {
        setTesting(false);
      }
      return;
    }
    setTesting(true);
    setTestResult(null);
    try {
      const result = await testEndpoint(external.url, external.api_key, external.model);
      setTestResult(result);
    } catch (err) {
      setTestResult({ ok: false, message: err instanceof Error ? err.message : "Test failed." });
    } finally {
      setTesting(false);
    }
  };

  const start = async () => {
    if (!local) return;
    setStarting(true);
    setStartEvents(null);
    eventsStopRef.current?.();
    try {
      const res = await startServer({ ...local, backend: local.backend });
      toast(res.message, res.ok ? "info" : "error");
      if (res.ok) {
        // Make the server we just started the active inference endpoint.
        try {
          await updateSettings({ endpoint_mode: "local", local });
          setMode("local");
          setBaseline(snapshot({ mode: "local", external, decisions, local }));
        } catch {
          /* non-fatal */
        }
        eventsStopRef.current = subscribeSse<StartSnapshot>(
          "/api/server/events",
          (snap) => {
            setStartEvents(snap);
            if (!snap.starting && ["running", "stopped", "error"].includes(snap.phase)) {
              eventsStopRef.current?.();
              eventsStopRef.current = null;
              void refreshStatus();
            }
          },
          () => undefined,
        );
      }
      await refreshStatus();
    } catch (err) {
      toast(err instanceof Error ? err.message : "Start failed.", "error");
    } finally {
      setStarting(false);
    }
  };

  const stop = async () => {
    try {
      const res = await stopServer();
      toast(res.message, res.ok ? "info" : "error");
      await refreshStatus();
      setLogs("");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Stop failed.", "error");
    }
  };

  const clearLogs = async () => {
    try {
      await clearServerLogs();
      setLogs("");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not clear logs.", "error");
    }
  };

  const serverTone = status?.healthy ? "ok" : status?.running ? "warn" : "neutral";
  const serverLabel = status?.healthy ? "Healthy" : status?.running ? "Starting" : "Stopped";
  const startMessages = startEvents?.messages?.length
    ? startEvents.messages
    : status?.start?.messages || [];
  const startError = startEvents?.error || status?.start?.error;
  const externalModels = testResult?.models;

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<SlidersHorizontal size={19} />}
        title="Model & Endpoint"
        subtitle={
          mode === "decisions"
            ? `Decisions API · ${decisions.model || "no model"} @ ${decisions.base_url || "no URL"}`
            : mode === "external"
              ? `External API · ${external.model || "no model"} @ ${external.url || "no URL"}`
              : `Local server · ${local?.backend || "llama.cpp"} · port ${local?.port ?? 8080}`
        }
        actions={
          <>
            {mode === "external" || mode === "decisions" ? (
              <Button variant="ghost" onClick={runTest} loading={testing}>
                <Zap size={15} /> Test connection
              </Button>
            ) : (
              <>
                <Button
                  onClick={start}
                  loading={starting}
                  disabled={!!status?.healthy || !!status?.running || starting}
                >
                  <Play size={15} /> Start server
                </Button>
                <Button variant="ghost" onClick={stop} disabled={!status?.running}>
                  <Square size={14} /> Stop
                </Button>
              </>
            )}
            <Button onClick={persist} loading={saving} disabled={!dirty}>
              Save settings
            </Button>
          </>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[1.15fr_1fr]">
        {/* Endpoint mode + external/local */}
        <div className="flex flex-col gap-5">
          <Card className="p-5">
            <CardHeader
              icon={<Globe size={18} />}
              title="Inference endpoint"
              subtitle="Choose a local VLM server, an OpenAI-compatible API, or the OpenRouter Decisions API."
            />
            <div className="mt-4">
              <Segmented
                value={mode}
                onChange={(next) => {
                  setMode(next as EndpointMode);
                  setTestResult(null);
                }}
                options={[
                  { value: "local", label: "Local server" },
                  { value: "external", label: "External API" },
                  { value: "decisions", label: "Decisions API" },
                ]}
              />
            </div>

            {mode === "decisions" ? (
              <div className="mt-4 flex flex-col gap-3">
                <div className="text-xs" style={{ color: "var(--muted)" }}>
                  Typed decision models (Choice / Noul / Box) for closed-set classification and
                  Jev Box detection. Single-pass: the detector/judge loop is not used.
                </div>
                <Field label="Decisions base URL" hint="OpenRouter default: https://openrouter.ai/api/v1">
                  <TextInput
                    value={decisions.base_url}
                    placeholder="https://openrouter.ai/api/v1"
                    onChange={(e) => setDecisions((prev) => ({ ...prev, base_url: e.target.value }))}
                  />
                </Field>
                <Field label="OpenRouter API key" hint="Falls back to OPENROUTER_API_KEY when empty; masked on reload.">
                  <TextInput
                    type="password"
                    value={decisions.api_key}
                    placeholder="sk-or-…"
                    onChange={(e) => setDecisions((prev) => ({ ...prev, api_key: e.target.value }))}
                  />
                </Field>
                <Field label="Decision model" hint="Box detection requires typesafe/jev-1.14 (or ~typesafe/jev-latest).">
                  <ModelInput
                    listId="decisions-models"
                    models={externalModels}
                    value={decisions.model}
                    placeholder="typesafe/jev-1.14"
                    onChange={(value) => setDecisions((prev) => ({ ...prev, model: value }))}
                  />
                </Field>
                <div className="grid gap-3 sm:grid-cols-3">
                  <Field label="Min class confidence (0–100)">
                    <TextInput
                      type="number"
                      value={decisions.min_confidence}
                      onChange={(e) =>
                        setDecisions((prev) => ({ ...prev, min_confidence: Number(e.target.value) }))
                      }
                    />
                  </Field>
                  <Field label="Box confidence (0–1)">
                    <TextInput
                      type="number"
                      step="0.05"
                      value={decisions.box_min_confidence}
                      onChange={(e) =>
                        setDecisions((prev) => ({ ...prev, box_min_confidence: Number(e.target.value) }))
                      }
                    />
                  </Field>
                  <Field label="Existence threshold (0–1)">
                    <TextInput
                      type="number"
                      step="0.05"
                      value={decisions.existence_threshold}
                      onChange={(e) =>
                        setDecisions((prev) => ({ ...prev, existence_threshold: Number(e.target.value) }))
                      }
                    />
                  </Field>
                  <Field label="Max instances / category" hint="Count pass caps coordinate questions.">
                    <TextInput
                      type="number"
                      min={1}
                      value={decisions.max_instances}
                      onChange={(e) =>
                        setDecisions((prev) => ({ ...prev, max_instances: Number(e.target.value) }))
                      }
                    />
                  </Field>
                  <Field
                    label="Coordinate mode"
                    hint="Change in Batch or Realtime → Preprocessing → Coordinate mode."
                  >
                    <div
                      className="rounded-lg border px-3 py-2 text-xs font-semibold"
                      style={{ borderColor: "var(--border)", color: "var(--muted)" }}
                    >
                      {decisions.coord_mode === "grid"
                        ? `grid · ${decisions.grid_cells}×${decisions.grid_cells}`
                        : "box"}
                    </div>
                  </Field>
                </div>
                {testResult ? <TestResultAlert result={testResult} /> : null}
              </div>
            ) : mode === "external" ? (
              <div className="mt-4 flex flex-col gap-3">
                <Field label="Base URL" hint="Include /v1 if your provider expects it.">
                  <TextInput
                    value={external.url}
                    placeholder="https://api.openai.com/v1"
                    onChange={(e) => setExternal((prev) => ({ ...prev, url: e.target.value }))}
                  />
                </Field>
                <Field label="API key" hint="Stored locally in .web_data/settings.json; masked on reload.">
                  <TextInput
                    type="password"
                    value={external.api_key}
                    placeholder="sk-…"
                    onChange={(e) => setExternal((prev) => ({ ...prev, api_key: e.target.value }))}
                  />
                </Field>
                <Field label="Model name" hint={externalModels?.length ? "Pick from the provider list or type a model name." : undefined}>
                  <ModelInput
                    listId="external-models"
                    models={externalModels}
                    value={external.model}
                    placeholder="gpt-4.1 · qwen2.5-vl · gemini-2.5-pro"
                    onChange={(value) => setExternal((prev) => ({ ...prev, model: value }))}
                  />
                </Field>
                {testResult ? <TestResultAlert result={testResult} /> : null}
              </div>
            ) : (
              <div className="mt-4 flex flex-col gap-3">
                <div className="text-xs" style={{ color: "var(--muted)" }}>
                  Use <strong>Start server</strong> or <strong>Stop</strong> in the page header. Launch options and
                  runtime tuning below apply on the next start.
                </div>
              </div>
            )}
          </Card>

          {mode === "local" && local ? (
            <Card className="p-5">
              <CardHeader
                icon={<ServerIcon size={18} />}
                title="Local server launch options"
                subtitle="Mirrors the Gradio Model/Endpoint tab defaults."
              />
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <Field label="Backend">
                  <Select value={local.backend} onChange={(e) => setLocal({ ...local, backend: e.target.value })}>
                    {BACKENDS.map((b) => (
                      <option key={b.value} value={b.value}>
                        {b.label}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Port">
                  <TextInput
                    type="number"
                    value={local.port}
                    onChange={(e) => setLocal({ ...local, port: Number(e.target.value) })}
                  />
                </Field>
                <Field label="Model (HF repo / GGUF)">
                  <TextInput value={local.model} onChange={(e) => setLocal({ ...local, model: e.target.value })} />
                </Field>
                <Field label="Preset">
                  <Select
                    value={local.preset}
                    onChange={(e) => {
                      const preset = e.target.value;
                      setLocal({
                        ...local,
                        preset,
                        model: preset === "custom" ? "" : preset,
                      });
                    }}
                  >
                    {(meta?.model_presets || []).map((preset) => (
                      <option key={preset} value={preset}>
                        {preset}
                      </option>
                    ))}
                  </Select>
                </Field>
              </div>

              <div className="mt-3">
                <Collapsible title="Runtime tuning" subtitle="Context, GPU layers, KV cache, batching, image tokens">
                  <div className="grid gap-3 sm:grid-cols-2">
                    <Field label="Host">
                      <TextInput value={local.host} onChange={(e) => setLocal({ ...local, host: e.target.value })} />
                    </Field>
                    {local.backend === "vllm" ? (
                      <>
                        <Field label="vLLM tensor parallel">
                          <TextInput
                            type="number"
                            value={local.vllm_tp}
                            onChange={(e) => setLocal({ ...local, vllm_tp: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="vLLM GPU utilisation">
                          <TextInput
                            type="number"
                            step="0.05"
                            value={local.vllm_gpu_util}
                            onChange={(e) => setLocal({ ...local, vllm_gpu_util: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="vLLM max model length">
                          <TextInput
                            type="number"
                            value={local.vllm_max_seq}
                            onChange={(e) => setLocal({ ...local, vllm_max_seq: Number(e.target.value) })}
                          />
                        </Field>
                      </>
                    ) : (
                      <>
                        <Field label="Context size">
                          <TextInput
                            type="number"
                            value={local.ctx_size}
                            onChange={(e) => setLocal({ ...local, ctx_size: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="GPU layers (-1 = all)">
                          <TextInput
                            type="number"
                            value={local.gpu_layers}
                            onChange={(e) => setLocal({ ...local, gpu_layers: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="Parallel slots">
                          <TextInput
                            type="number"
                            value={local.parallel_slots}
                            onChange={(e) => setLocal({ ...local, parallel_slots: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="KV cache type">
                          <Select
                            value={local.kv_cache}
                            onChange={(e) => setLocal({ ...local, kv_cache: e.target.value })}
                          >
                            {(meta?.kv_cache_types || ["q4_0"]).map((type) => (
                              <option key={type} value={type}>
                                {type}
                              </option>
                            ))}
                          </Select>
                        </Field>
                        <Field label="Batch size">
                          <TextInput
                            type="number"
                            value={local.batch_size}
                            onChange={(e) => setLocal({ ...local, batch_size: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="UBatch size">
                          <TextInput
                            type="number"
                            value={local.ubatch_size}
                            onChange={(e) => setLocal({ ...local, ubatch_size: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="Image min tokens">
                          <TextInput
                            type="number"
                            value={local.image_min_tokens}
                            onChange={(e) => setLocal({ ...local, image_min_tokens: Number(e.target.value) })}
                          />
                        </Field>
                        <Field label="Image max tokens">
                          <TextInput
                            type="number"
                            value={local.image_max_tokens}
                            onChange={(e) => setLocal({ ...local, image_max_tokens: Number(e.target.value) })}
                          />
                        </Field>
                      </>
                    )}
                  </div>
                  <div className="mt-3 grid gap-2 sm:grid-cols-3">
                    <Toggle
                      checked={local.thinking}
                      onChange={(v) => setLocal({ ...local, thinking: v })}
                      label="Thinking mode"
                    />
                    {local.backend !== "vllm" ? (
                      <>
                        <Toggle checked={local.mtp} onChange={(v) => setLocal({ ...local, mtp: v })} label="MTP" />
                        <Toggle
                          checked={local.disable_log}
                          onChange={(v) => setLocal({ ...local, disable_log: v })}
                          label="Disable log"
                        />
                      </>
                    ) : null}
                  </div>
                </Collapsible>
              </div>
            </Card>
          ) : null}
        </div>

        {/* Right column: local process OR active external endpoint summary */}
        <div className="flex flex-col gap-5">
          {mode === "local" ? (
            <>
              <Card className="p-5">
                <CardHeader
                  icon={<Activity size={18} />}
                  title="Local server status"
                  subtitle={status?.url ? status.url : "No active server process"}
                  actions={
                    <div className="flex items-center gap-1.5">
                      <Badge tone={serverTone as "ok" | "warn" | "neutral"}>{serverLabel}</Badge>
                      <Button variant="ghost" onClick={refreshStatus} className="!px-2 !py-1 text-xs">
                        <RefreshCw size={13} /> Refresh
                      </Button>
                    </div>
                  }
                />
                <div className="mt-4 flex flex-wrap items-center gap-1.5">
                  {status?.pid ? <span className="chip">pid {status.pid}</span> : null}
                  {status?.port ? <span className="chip">:{status.port}</span> : null}
                  {status?.uptime_s ? <span className="chip">up {formatDuration(status.uptime_s)}</span> : null}
                  {status?.health_latency_ms ? (
                    <span className="chip">{status.health_latency_ms.toFixed(0)}ms</span>
                  ) : null}
                </div>
                <div className="mt-3 grid grid-cols-2 gap-3 text-sm">
                  <div>
                    <div className="label">Model</div>
                    <div className="truncate font-semibold" style={{ color: "var(--text)" }}>
                      {status?.model || local?.model || "—"}
                    </div>
                  </div>
                  <div>
                    <div className="label">Started</div>
                    <div className="font-semibold" style={{ color: "var(--text)" }}>
                      {status?.uptime_s ? `${formatDuration(status.uptime_s)} ago` : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="label">Log lines</div>
                    <div className="font-semibold" style={{ color: "var(--text)" }}>
                      {status?.log_lines ?? 0}
                    </div>
                  </div>
                  <div>
                    <div className="label">Health latency</div>
                    <div className="font-semibold" style={{ color: "var(--text)" }}>
                      {status?.health_latency_ms ? `${status.health_latency_ms.toFixed(0)} ms` : "—"}
                    </div>
                  </div>
                </div>
                {startMessages.length ? (
                  <div className="mt-4 flex flex-col gap-1.5">
                    {startMessages.slice(-5).map((msg, i) => (
                      <div key={i} className="text-[11px]" style={{ color: "var(--muted)" }}>
                        <span className="font-semibold">{formatTime(msg.ts)}</span> · {msg.text}
                      </div>
                    ))}
                  </div>
                ) : null}
                {startError ? (
                  <div className="mt-2 text-[11px]" style={{ color: "var(--danger)" }}>
                    {startError}
                  </div>
                ) : null}
              </Card>

              <Card className="flex min-h-0 flex-1 flex-col p-5">
                <CardHeader
                  icon={<FileText size={18} />}
                  title="Server logs"
                  subtitle="Live tail from the local VLM process"
                  actions={
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Button
                        variant={liveLogs ? "primary" : "ghost"}
                        onClick={() => setLiveLogs((v) => !v)}
                        className="!px-2 !py-1 text-xs"
                      >
                        {liveLogs ? "Live tail on" : "Live tail off"}
                      </Button>
                      <Button variant="ghost" onClick={() => void loadLogs()} className="!px-2 !py-1 text-xs">
                        <RefreshCw size={13} /> Load
                      </Button>
                      <Button
                        variant="ghost"
                        onClick={() =>
                          downloadUrl(withToken("/api/server/logs/download"), "llmog-server.log")
                        }
                        className="!px-2 !py-1 text-xs"
                      >
                        <Download size={13} /> Download
                      </Button>
                      <Button variant="ghost" onClick={clearLogs} className="!px-2 !py-1 text-xs">
                        <Trash2 size={13} /> Clear
                      </Button>
                    </div>
                  }
                />
                <pre
                  ref={logRef}
                  className="code-block scroll-thin mt-3 max-h-[340px] min-h-[180px] whitespace-pre-wrap"
                >
                  {logs || "Logs appear automatically once the server is running."}
                </pre>
              </Card>
            </>
          ) : (
            <Card className="p-5">
              <CardHeader
                icon={<Info size={18} />}
                title="Active inference endpoint"
                subtitle="Used by Batch, Draw, Live, and Prompts runs."
              />
              <div className="mt-4 grid gap-3 text-sm">
                <div>
                  <div className="label">Mode</div>
                  <div className="flex items-center gap-2">
                    <Badge tone={mode === "decisions" ? "accent" : "info"}>
                      {mode === "decisions" ? "Decisions API" : "External OpenAI-compatible"}
                    </Badge>
                    {dirty ? <Badge tone="warn">unsaved changes</Badge> : null}
                  </div>
                </div>
                <div>
                  <div className="label">Base URL</div>
                  <div className="break-all font-mono text-xs" style={{ color: "var(--text)" }}>
                    {mode === "decisions" ? decisions.base_url || "—" : external.url || "—"}
                  </div>
                </div>
                <div>
                  <div className="label">Model</div>
                  <div className="font-semibold" style={{ color: "var(--text)" }}>
                    {mode === "decisions" ? decisions.model || "—" : external.model || "—"}
                  </div>
                </div>
                {mode === "decisions" ? (
                  <div className="grid grid-cols-2 gap-2 text-xs">
                    <div className="rounded-lg border p-2" style={{ borderColor: "var(--border)" }}>
                      <div style={{ color: "var(--muted)" }}>Min class conf.</div>
                      <div className="font-semibold">{decisions.min_confidence}</div>
                    </div>
                    <div className="rounded-lg border p-2" style={{ borderColor: "var(--border)" }}>
                      <div style={{ color: "var(--muted)" }}>Box conf.</div>
                      <div className="font-semibold">{decisions.box_min_confidence}</div>
                    </div>
                  </div>
                ) : null}
                {mode === "decisions" ? (
                  <Alert tone="info" title="Decisions single-pass mode">
                    Closed-set categories only (free mode is rejected, hybrid behaves strict). The
                    detector/judge loop is skipped; batches cannot use the Batch API.
                  </Alert>
                ) : (
                  <Alert tone="info" title="Compatibility">
                    Works with any OpenAI-compatible multimodal endpoint. Extra pixel limits are
                    stripped automatically.
                  </Alert>
                )}
                {testResult ? <TestResultAlert result={testResult} /> : null}
              </div>
            </Card>
          )}
          {!settings ? <Spinner label="Loading settings…" /> : null}
        </div>
      </div>

      <SaveBar
        visible={dirty}
        label="Unsaved endpoint changes"
        saving={saving}
        onSave={() => void persist()}
        onDiscard={discard}
        saveLabel="Save endpoint settings"
      />
    </div>
  );
}
