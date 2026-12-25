import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { ChevronDown, Loader2, X } from "lucide-react";
import { cx } from "../lib/format";

export function Button({
  variant = "primary",
  className,
  loading,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "ghost" | "dark" | "danger";
  loading?: boolean;
}) {
  const cls =
    variant === "primary"
      ? "btn-primary"
      : variant === "dark"
        ? "btn-dark"
        : variant === "danger"
          ? "btn-danger"
          : "btn-ghost";
  return (
    <button className={cx(cls, className)} disabled={loading || props.disabled} {...props}>
      {loading ? <Loader2 size={16} className="animate-spin" /> : null}
      {children}
    </button>
  );
}

export function IconButton({
  className,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      className={cx(
        "inline-flex h-8 w-8 items-center justify-center rounded-lg border transition-colors hover:opacity-90",
        className,
      )}
      style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
      {...props}
    >
      {children}
    </button>
  );
}

export function Card({
  className,
  children,
  flat,
}: {
  className?: string;
  children: ReactNode;
  flat?: boolean;
}) {
  return <div className={cx(flat ? "panel-flat" : "panel", className)}>{children}</div>;
}

export function CardHeader({
  title,
  subtitle,
  icon,
  actions,
  className,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  icon?: ReactNode;
  actions?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cx("flex items-start justify-between gap-3", className)}>
      <div className="flex items-start gap-2.5">
        {icon ? <div className="mt-0.5" style={{ color: "var(--accent)" }}>{icon}</div> : null}
        <div>
          <div className="text-sm font-bold" style={{ color: "var(--text)" }}>
            {title}
          </div>
          {subtitle ? (
            <div className="mt-0.5 text-xs" style={{ color: "var(--muted)" }}>
              {subtitle}
            </div>
          ) : null}
        </div>
      </div>
      {actions ? <div className="flex items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function PageHeader({
  icon,
  title,
  subtitle,
  actions,
  children,
}: {
  icon?: ReactNode;
  title: string;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-3">
          {icon ? (
            <div
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl"
              style={{
                background: "color-mix(in srgb, var(--accent) 12%, transparent)",
                color: "var(--accent)",
              }}
            >
              {icon}
            </div>
          ) : null}
          <div className="min-w-0">
            <h1
              className="text-xl font-extrabold leading-tight tracking-tight sm:text-2xl"
              style={{ color: "var(--text)" }}
            >
              {title}
            </h1>
            {subtitle ? (
              <div className="mt-1 text-xs leading-relaxed sm:text-sm" style={{ color: "var(--muted)" }}>
                {subtitle}
              </div>
            ) : null}
          </div>
        </div>
        {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
      </div>
      {children}
    </div>
  );
}

export function Field({
  label,
  hint,
  children,
  className,
}: {
  label?: ReactNode;
  hint?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={className}>
      {label ? <label className="label">{label}</label> : null}
      {children}
      {hint ? <div className="hint">{hint}</div> : null}
    </div>
  );
}

export function TextInput(props: InputHTMLAttributes<HTMLInputElement>) {
  const { className, ...rest } = props;
  return <input className={cx("input", className)} {...rest} />;
}

export function Textarea(props: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  const { className, ...rest } = props;
  return <textarea className={cx("textarea", className)} {...rest} />;
}

export function Select({
  className,
  children,
  ...props
}: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select className={cx("select", className)} {...props}>
      {children}
    </select>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  label?: ReactNode;
  hint?: ReactNode;
}) {
  return (
    <button
      type="button"
      className="flex w-full items-center justify-between gap-3 text-left"
      onClick={() => onChange(!checked)}
    >
      <span>
        {label ? (
          <span className="block text-sm font-semibold" style={{ color: "var(--text)" }}>
            {label}
          </span>
        ) : null}
        {hint ? (
          <span className="mt-0.5 block text-xs" style={{ color: "var(--muted)" }}>
            {hint}
          </span>
        ) : null}
      </span>
      <span className={cx("toggle", checked && "on")} aria-checked={checked} role="switch" />
    </button>
  );
}

export function RangeField({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  suffix,
}: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  suffix?: string;
}) {
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between">
        <span className="label mb-0">{label}</span>
        <span className="chip">
          {value}
          {suffix ? ` ${suffix}` : ""}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "ok" | "warn" | "danger" | "accent" | "info";
}) {
  const tones: Record<string, { bg: string; fg: string }> = {
    neutral: { bg: "var(--surface-3)", fg: "var(--muted)" },
    ok: { bg: "color-mix(in srgb, var(--ok) 16%, transparent)", fg: "var(--ok)" },
    warn: { bg: "color-mix(in srgb, var(--warn) 18%, transparent)", fg: "var(--warn)" },
    danger: { bg: "color-mix(in srgb, var(--danger) 16%, transparent)", fg: "var(--danger)" },
    accent: { bg: "color-mix(in srgb, var(--accent) 16%, transparent)", fg: "var(--accent)" },
    info: { bg: "color-mix(in srgb, var(--navy) 14%, transparent)", fg: "var(--navy)" },
  };
  const t = tones[tone] || tones.neutral;
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-bold uppercase tracking-wide"
      style={{ background: t.bg, color: t.fg }}
    >
      {children}
    </span>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 text-sm" style={{ color: "var(--muted)" }}>
      <Loader2 size={16} className="animate-spin" />
      {label || "Loading…"}
    </div>
  );
}

export function ProgressBar({ percent, tone }: { percent: number; tone?: string }) {
  const pct = Math.max(0, Math.min(100, percent));
  return (
    <div
      className="h-2.5 w-full overflow-hidden rounded-full"
      style={{ background: "var(--surface-3)" }}
    >
      <div
        className="h-full rounded-full transition-[width] duration-300"
        style={{ width: `${pct}%`, background: tone || "var(--accent)" }}
      />
    </div>
  );
}

export function Collapsible({
  title,
  subtitle,
  children,
  defaultOpen = false,
  right,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  right?: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="panel-flat overflow-hidden">
      <button
        type="button"
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
        onClick={() => setOpen((v) => !v)}
      >
        <span>
          <span className="block text-sm font-semibold" style={{ color: "var(--text)" }}>
            {title}
          </span>
          {subtitle ? (
            <span className="mt-0.5 block text-xs" style={{ color: "var(--muted)" }}>
              {subtitle}
            </span>
          ) : null}
        </span>
        <span className="flex items-center gap-2">
          {right}
          <ChevronDown
            size={16}
            style={{
              color: "var(--muted)",
              transform: open ? "rotate(180deg)" : "none",
              transition: "transform 160ms ease",
            }}
          />
        </span>
      </button>
      {open ? <div className="border-t px-4 py-4" style={{ borderColor: "var(--border)" }}>{children}</div> : null}
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  className,
}: {
  value: T;
  options: { value: T; label: ReactNode }[];
  onChange: (value: T) => void;
  className?: string;
}) {
  return (
    <div className={cx("segmented", className)}>
      {options.map((opt) => (
        <button
          key={opt.value}
          type="button"
          className={cx(value === opt.value && "active")}
          onClick={() => onChange(opt.value)}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-10 text-center">
      {icon ? <div style={{ color: "var(--muted)" }}>{icon}</div> : null}
      <div className="text-sm font-semibold" style={{ color: "var(--text)" }}>
        {title}
      </div>
      {description ? (
        <div className="max-w-md text-xs" style={{ color: "var(--muted)" }}>
          {description}
        </div>
      ) : null}
      {action ? <div className="mt-2">{action}</div> : null}
    </div>
  );
}

// ── Modal ─────────────────────────────────────────────────────────────────
export function Drawer({
  open,
  onClose,
  title,
  actions,
  children,
  wide,
}: {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  wide?: boolean;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="absolute inset-0"
        style={{ background: "rgba(12, 9, 6, 0.42)", backdropFilter: "blur(2px)" }}
        onMouseDown={onClose}
      />
      <aside
        className={cx(
          "animate-fade-in relative flex h-full w-full flex-col border-l shadow-2xl",
          wide ? "max-w-5xl" : "max-w-xl",
        )}
        style={{ borderColor: "var(--border)", background: "var(--surface)" }}
        role="dialog"
        aria-modal="true"
      >
        <div
          className="flex items-center justify-between gap-3 border-b px-5 py-3"
          style={{ borderColor: "var(--border)" }}
        >
          <div className="min-w-0 truncate text-sm font-bold" style={{ color: "var(--text)" }}>
            {title}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {actions}
            <IconButton onClick={onClose} aria-label="Close">
              <X size={15} />
            </IconButton>
          </div>
        </div>
        <div className="scroll-thin flex-1 overflow-auto p-5">{children}</div>
      </aside>
    </div>
  );
}

export function Modal({
  open,
  onClose,
  title,
  children,
  wide,
}: {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  children: ReactNode;
  wide?: boolean;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: "rgba(12, 9, 6, 0.66)", backdropFilter: "blur(3px)" }}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className={cx("panel flex max-h-[88vh] w-full flex-col overflow-hidden", wide ? "max-w-5xl" : "max-w-xl")}
      >
        <div
          className="flex items-center justify-between border-b px-5 py-3"
          style={{ borderColor: "var(--border)" }}
        >
          <div className="text-sm font-bold">{title}</div>
          <IconButton onClick={onClose} aria-label="Close">
            <X size={15} />
          </IconButton>
        </div>
        <div className="scroll-thin overflow-auto p-5">{children}</div>
      </div>
    </div>
  );
}

// ── Tabs ──────────────────────────────────────────────────────────────────
const TabsCtx = createContext<{ value: string; setValue: (v: string) => void } | null>(
  null,
);

export function Tabs({
  value,
  onChange,
  children,
  className,
}: {
  value: string;
  onChange: (v: string) => void;
  children: ReactNode;
  className?: string;
}) {
  return (
    <TabsCtx.Provider value={{ value, setValue: onChange }}>
      <div className={className}>{children}</div>
    </TabsCtx.Provider>
  );
}

export function TabList({ children }: { children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-1 border-b" style={{ borderColor: "var(--border)" }}>
      {children}
    </div>
  );
}

export function Tab({ id, children }: { id: string; children: ReactNode }) {
  const ctx = useContext(TabsCtx);
  const active = ctx?.value === id;
  return (
    <button
      type="button"
      onClick={() => ctx?.setValue(id)}
      className={cx(
        "-mb-px inline-flex items-center gap-1.5 rounded-t-lg border-b-2 px-3.5 py-2 text-sm font-semibold transition-colors",
      )}
      style={{
        borderBottomColor: active ? "var(--accent)" : "transparent",
        background: active ? "color-mix(in srgb, var(--accent) 8%, transparent)" : "transparent",
        color: active ? "var(--accent)" : "var(--muted)",
      }}
    >
      {children}
    </button>
  );
}

export function TabPanel({ id, children }: { id: string; children: ReactNode }) {
  const ctx = useContext(TabsCtx);
  if (ctx?.value !== id) return null;
  return <div className="animate-fade-in">{children}</div>;
}
