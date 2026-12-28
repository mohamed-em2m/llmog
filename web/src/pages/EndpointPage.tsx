import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Download,
  FileText,
  Globe,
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
  LocalServerSettings,
  ServerStatus,
} from "../lib/types";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Collapsible,
  Field,
  PageHeader,
  Segmented,
  Select,
  Spinner,
  TextInput,
  Toggle,
} from "../components/ui";
import { downloadUrl, formatDuration, formatTime } from "../lib/format";

interface StartSnapshot {
  phase: string;
  starting: boolean;
  messages: { ts: number; text: string }[];
  error: string | null;
}

const BACKENDS = [
  { label: "llama.cpp (native binary)", value: "llama_cpp" },
  { label: "llama-cpp-python (bundled)", value: "llama_cpp_python" },
  { label: "vLLM (CUDA)", value: "vllm" },
];

export function EndpointPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const [mode, setMode] = useState<EndpointMode>(settings?.endpoint_mode || "local");
  const [external, setExternal] = useState(settings?.external);
  const [decisions, setDecisions] = useState<DecisionsSettings | undefined>(settings?.decisions);
  const [local, setLocal] = useState<LocalServerSettings | undefined>(settings?.local);
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [logs, setLogs] = useState("");
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startEvents, setStartEvents] = useState<StartSnapshot | null>(null);
  const [testResult, setTestResult] = useState<{
    ok: boolean;
    message: string;
    models?: string[];
    model_available?: boolean;
    box_support?: boolean;
  } | null>(null);
  const logRef = useRef<HTMLPreElement>(null);
  const eventsStopRef = useRef<(() => void) | null>(null);

  useEffect(() => () => eventsStopRef.current?.(), []);

  useEffect(() => {
    if (!settings) return;
    setMode(settings.endpoint_mode);
    setExternal(settings.external);
    setDecisions(settings.decisions);
    setLocal(settings.local);
  }, [settings]);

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

  const persist = async () => {
    setSaving(true);
    try {
      await updateSettings({
        endpoint_mode: mode,
        external: external,
        decisions: decisions,
        local: local as LocalServerSettings,
      });
      toast("Endpoint settings saved.", "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not save.", "error");
    } finally {
      setSaving(false);
    }
  };

  const runTest = async () => {
    if (mode === "decisions") {
      if (!decisions) return;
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
    if (!external) return;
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
      await refreshStatus();
      if (res.ok) {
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

  const loadLogs = async () => {
    try {
      const res = await getServerLogs(4000);
      setLogs(res.logs || "(no log output yet)");
      setStatus(res.status);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not load logs.", "error");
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

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<SlidersHorizontal size={19} />}
        title="Model & Endpoint"
        subtitle={
          mode === "decisions"
            ? `Decisions API · ${decisions?.model || "no model"} @ ${decisions?.base_url || "no URL"}`
            : mode === "external"
              ? `External API · ${external?.model || "no model"} @ ${external?.url || "no URL"}`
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
                <Button onClick={start} loading={starting} disabled={!!status?.healthy}>
                  <Play size={15} /> Start server
                </Button>
                <Button variant="ghost" onClick={stop} disabled={!status?.running}>
                  <Square size={14} /> Stop
                </Button>
              </>
            )}
            <Button onClick={persist} loading={saving}>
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
                onChange={(next) => setMode(next as EndpointMode)}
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
                    value={decisions?.base_url || ""}
                    placeholder="https://openrouter.ai/api/v1"
                    onChange={(e) =>
                      setDecisions((prev) => ({
                        ...(prev || {
                          base_url: "",
                          api_key: "",
                          model: "",
                          min_confidence: 0,
                          box_min_confidence: 0.5,
                          existence_threshold: 0.5,
                          timeout: 90,
                          retries: 3,
                        }),
                        base_url: e.target.value,
                      }))
                    }
                  />
                </Field>
                <Field label="OpenRouter API key" hint="Falls back to OPENROUTER_API_KEY when empty; masked on reload.">
                  <TextInput
                    type="password"
                    value={decisions?.api_key || ""}
                    placeholder="sk-or-…"
                    onChange={(e) =>
                      setDecisions((prev) => ({
                        ...(prev || {
                          base_url: "https://openrouter.ai/api/v1",
                          api_key: "",
                          model: "",
                          min_confidence: 0,
                          box_min_confidence: 0.5,
                          existence_threshold: 0.5,
                          timeout: 90,
                          retries: 3,
                        }),
                        api_key: e.target.value,
                      }))
                    }
                  />
                </Field>
                <Field label="Decision model" hint="Box detection requires typesafe/jev-1.14 (or ~typesafe/jev-latest).">
                  <TextInput
                    value={decisions?.model || ""}
                    placeholder="typesafe/jev-1.14"
                    onChange={(e) =>
                      setDecisions((prev) => ({
                        ...(prev || {
                          base_url: "https://openrouter.ai/api/v1",
                          api_key: "",
                          model: "",
                          min_confidence: 0,
                          box_min_confidence: 0.5,
                          existence_threshold: 0.5,
                          timeout: 90,
                          retries: 3,
                        }),
                        model: e.target.value,
                      }))
                    }
                  />
                </Field>
                <div className="grid gap-3 sm:grid-cols-3">
                  <Field label="Min class confidence (0–100)">
                    <TextInput
                      type="number"
                      value={decisions?.min_confidence ?? 0}
                      onChange={(e) =>
                        setDecisions((prev) => ({ ...(prev as DecisionsSettings), min_confidence: Number(e.target.value) }))
                      }
                    />
                  </Field>
                  <Field label="Box confidence (0–1)">
                    <TextInput
                      type="number"
                      step="0.05"
                      value={decisions?.box_min_confidence ?? 0.5}
                      onChange={(e) =>
                        setDecisions((prev) => ({ ...(prev as DecisionsSettings), box_min_confidence: Number(e.target.value) }))
                      }
                    />
                  </Field>
                  <Field label="Existence threshold (0–1)">
                    <TextInput
                      type="number"
                      step="0.05"
                      value={decisions?.existence_threshold ?? 0.5}
                      onChange={(e) =>
                        setDecisions((prev) => ({ ...(prev as DecisionsSettings), existence_threshold: Number(e.target.value) }))
                      }
                    />
                  </Field>
                </div>
                {testResult ? (
                  <Badge tone={testResult.ok ? "ok" : "danger"}>
                    {testResult.ok ? <CheckCircle2 size={12} /> : null}
                    {testResult.message}
                  </Badge>
                ) : null}
                {testResult?.ok && testResult.models?.length ? (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]" style={{ color: "var(--muted)" }}>
                    <span>Decision models:</span>
                    {testResult.models.slice(0, 8).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() =>
                          setDecisions((prev) => ({ ...(prev as DecisionsSettings), model: m }))
                        }
                        className="rounded-md border px-1.5 py-0.5 font-mono text-[10px] transition-colors hover:border-[var(--accent)]"
                        style={{ borderColor: "var(--border)", background: "var(--surface-2)", color: "var(--text)" }}
                        title="Click to use this model"
                      >
                        {m}
                      </button>
                    ))}
                    {testResult.models.length > 8 ? <span>+{testResult.models.length - 8} more</span> : null}
                  </div>
                ) : null}
              </div>
            ) : mode === "external" ? (
              <div className="mt-4 flex flex-col gap-3">
                <Field label="Base URL" hint="Include /v1 if your provider expects it.">
                  <TextInput
                    value={external?.url || ""}
                    placeholder="https://api.openai.com/v1"
                    onChange={(e) =>
                      setExternal((prev) => ({ ...(prev || { url: "", api_key: "", model: "" }), url: e.target.value }))
                    }
                  />
                </Field>
                <Field label="API key" hint="Stored locally in .web_data/settings.json; masked on reload.">
                  <TextInput
                    type="password"
                    value={external?.api_key || ""}
                    placeholder="sk-…"
                    onChange={(e) =>
                      setExternal((prev) => ({ ...(prev || { url: "", api_key: "", model: "" }), api_key: e.target.value }))
                    }
                  />
                </Field>
                <Field label="Model name">
                  <TextInput
                    value={external?.model || ""}
                    placeholder="gpt-4.1 · qwen2.5-vl · gemini-2.5-pro"
                    onChange={(e) =>
                      setExternal((prev) => ({ ...(prev || { url: "", api_key: "", model: "" }), model: e.target.value }))
                    }
                  />
                </Field>
                {testResult ? (
                  <Badge tone={testResult.ok ? "ok" : "danger"}>
                    {testResult.ok ? <CheckCircle2 size={12} /> : null}
                    {testResult.message}
                  </Badge>
                ) : null}
                {testResult?.ok && testResult.models?.length ? (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]" style={{ color: "var(--muted)" }}>
                    <span>Models:</span>
                    {testResult.models.slice(0, 8).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() =>
                          setExternal((prev) => ({ ...(prev || { url: "", api_key: "", model: "" }), model: m }))
                        }
                        className="rounded-md border px-1.5 py-0.5 font-mono text-[10px] transition-colors hover:border-[var(--accent)]"
                        style={{ borderColor: "var(--border)", background: "var(--surface-2)", color: "var(--text)" }}
                        title="Click to use this model"
                      >
                        {m}
                      </button>
                    ))}
                    {testResult.models.length > 8 ? <span>+{testResult.models.length - 8} more</span> : null}
                  </div>
                ) : null}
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

        {/* Live server panel */}
        <div className="flex flex-col gap-5">
          <Card className="p-5">
            <CardHeader
              icon={<Activity size={18} />}
              title="Server status"
              subtitle={status?.url ? status.url : "No active server process"}
              actions={
                <div className="flex items-center gap-1.5">
                  <Badge tone={serverTone as "ok" | "warn" | "neutral"}>
                    {serverLabel}
                  </Badge>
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
                <div className="flex items-center gap-1.5">
                  <Button variant="ghost" onClick={loadLogs} className="!px-2 !py-1 text-xs">
                    <Download size={13} /> Load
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
              {logs || "Load logs once the server has started."}
            </pre>
          </Card>

          {!settings ? <Spinner label="Loading settings…" /> : null}
        </div>
      </div>
    </div>
  );
}
