import {
  cloneElement,
  createContext,
  forwardRef,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type ReactElement,
  type ReactNode,
  type RefObject,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { createPortal } from "react-dom";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  Info,
  Loader2,
  TriangleAlert,
  X,
} from "lucide-react";
import { cx } from "../lib/format";

// ── Buttons ───────────────────────────────────────────────────────────────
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
  active,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { active?: boolean }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      className={cx(
        "inline-flex h-8 w-8 items-center justify-center rounded-lg border transition-colors hover:opacity-90",
        className,
      )}
      style={
        active
          ? {
              borderColor: "color-mix(in srgb, var(--accent) 55%, var(--border))",
              background: "var(--accent-soft)",
              color: "var(--accent-fg)",
            }
          : {
              borderColor: "var(--border)",
              background: "var(--surface-2)",
              color: "var(--text)",
            }
      }
      {...props}
    >
      {children}
    </button>
  );
}

// ── Layout / cards ────────────────────────────────────────────────────────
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
      <div className="flex min-w-0 items-start gap-2.5">
        {icon ? (
          <div className="mt-0.5 shrink-0" style={{ color: "var(--accent)" }}>
            {icon}
          </div>
        ) : null}
        <div className="min-w-0">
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
      {actions ? <div className="flex shrink-0 items-center gap-2">{actions}</div> : null}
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
                background: "var(--accent-soft)",
                color: "var(--accent-fg)",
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

// ── Forms ─────────────────────────────────────────────────────────────────
const FieldCtx = createContext<{ id?: string; describedBy?: string }>({});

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
  const autoId = useId();
  const hintId = `${autoId}-hint`;
  const child = cloneElement(children as ReactElement<Record<string, unknown>>, {
    id: (children as ReactElement<Record<string, unknown>>).props?.id ?? autoId,
    "aria-describedby":
      (children as ReactElement<Record<string, unknown>>).props?.["aria-describedby"] ??
      (hint ? hintId : undefined),
  });
  return (
    <div className={className}>
      {label ? (
        <label className="label" htmlFor={autoId}>
          {label}
        </label>
      ) : null}
      <FieldCtx.Provider value={{ id: autoId, describedBy: hint ? hintId : undefined }}>
        {child}
      </FieldCtx.Provider>
      {hint ? (
        <div id={hintId} className="hint">
          {hint}
        </div>
      ) : null}
    </div>
  );
}

export function TextInput({
  className,
  ...rest
}: InputHTMLAttributes<HTMLInputElement>) {
  const ctx = useContext(FieldCtx);
  return (
    <input
      id={rest.id ?? ctx.id}
      aria-describedby={rest["aria-describedby"] ?? ctx.describedBy}
      className={cx("input", className)}
      {...rest}
    />
  );
}

export const Textarea = forwardRef<
  HTMLTextAreaElement,
  TextareaHTMLAttributes<HTMLTextAreaElement>
>(function Textarea({ className, ...rest }, ref) {
  const ctx = useContext(FieldCtx);
  return (
    <textarea
      ref={ref}
      id={rest.id ?? ctx.id}
      aria-describedby={rest["aria-describedby"] ?? ctx.describedBy}
      className={cx("textarea", className)}
      {...rest}
    />
  );
});

export function Select({
  className,
  children,
  ...rest
}: SelectHTMLAttributes<HTMLSelectElement>) {
  const ctx = useContext(FieldCtx);
  return (
    <select
      id={rest.id ?? ctx.id}
      aria-describedby={rest["aria-describedby"] ?? ctx.describedBy}
      className={cx("select", className)}
      {...rest}
    >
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
      role="switch"
      aria-checked={checked}
      className="flex w-full items-center justify-between gap-3 text-left"
      onClick={() => onChange(!checked)}
    >
      <span className="min-w-0">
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
      <span className={cx("toggle", checked && "on")} />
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
  const id = useId();
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <label htmlFor={id} className="label mb-0">
          {label}
        </label>
        <div className="flex items-center gap-1.5">
          <input
            type="number"
            aria-label={typeof label === "string" ? `${label} value` : "Value"}
            className="input !w-[74px] !px-2 !py-1 text-right text-xs font-semibold tabular-nums"
            min={min}
            max={max}
            step={step}
            value={value}
            onChange={(e) => {
              const next = Number(e.target.value);
              if (Number.isFinite(next)) onChange(next);
            }}
          />
          {suffix ? (
            <span className="text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
              {suffix}
            </span>
          ) : null}
        </div>
      </div>
      <input
        id={id}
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

// ── Status / display ──────────────────────────────────────────────────────
export function Badge({
  children,
  tone = "neutral",
  className,
}: {
  children: ReactNode;
  tone?: "neutral" | "ok" | "warn" | "danger" | "accent" | "info";
  className?: string;
}) {
  const tones: Record<string, { bg: string; fg: string }> = {
    neutral: { bg: "var(--surface-3)", fg: "var(--text-soft)" },
    ok: { bg: "color-mix(in srgb, var(--ok) 15%, transparent)", fg: "var(--ok-fg)" },
    warn: { bg: "color-mix(in srgb, var(--warn) 16%, transparent)", fg: "var(--warn-fg)" },
    danger: { bg: "color-mix(in srgb, var(--danger) 15%, transparent)", fg: "var(--danger-fg)" },
    accent: { bg: "var(--accent-soft)", fg: "var(--accent-fg)" },
    info: { bg: "var(--info-bg)", fg: "var(--info-fg)" },
  };
  const t = tones[tone] || tones.neutral;
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-1 text-[11px] font-bold uppercase tracking-wide",
        className,
      )}
      style={{ background: t.bg, color: t.fg }}
    >
      {children}
    </span>
  );
}

export function Alert({
  tone = "info",
  title,
  children,
  action,
  className,
}: {
  tone?: "info" | "ok" | "warn" | "danger";
  title?: ReactNode;
  children?: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  const tones: Record<
    string,
    { color: string; bg: string; icon: ReactNode }
  > = {
    info: { color: "var(--info-fg)", bg: "var(--info-bg)", icon: <Info size={15} /> },
    ok: { color: "var(--ok-fg)", bg: "color-mix(in srgb, var(--ok) 12%, transparent)", icon: <CheckCircle2 size={15} /> },
    warn: {
      color: "var(--warn-fg)",
      bg: "color-mix(in srgb, var(--warn) 13%, transparent)",
      icon: <TriangleAlert size={15} />,
    },
    danger: {
      color: "var(--danger-fg)",
      bg: "color-mix(in srgb, var(--danger) 12%, transparent)",
      icon: <AlertCircle size={15} />,
    },
  };
  const t = tones[tone] || tones.info;
  return (
    <div
      role={tone === "danger" || tone === "warn" ? "alert" : "status"}
      className={cx("flex items-start gap-2.5 rounded-xl border px-3 py-2.5 text-xs", className)}
      style={{
        borderColor: `color-mix(in srgb, ${t.color} 30%, var(--border))`,
        background: t.bg,
        color: "var(--text-soft)",
      }}
    >
      <span className="mt-0.5 shrink-0" style={{ color: t.color }}>
        {t.icon}
      </span>
      <div className="min-w-0 flex-1 leading-relaxed">
        {title ? (
          <div className="font-bold" style={{ color: "var(--text)" }}>
            {title}
          </div>
        ) : null}
        {children}
      </div>
      {action ? <div className="shrink-0">{action}</div> : null}
    </div>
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
      role="progressbar"
      aria-valuenow={Math.round(pct)}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <div
        className="h-full rounded-full transition-[width] duration-300 ease-out"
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
  open,
  onOpenChange,
  className,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  right?: ReactNode;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  className?: string;
}) {
  const [innerOpen, setInnerOpen] = useState(defaultOpen);
  const isControlled = open !== undefined;
  const isOpen = isControlled ? open : innerOpen;
  const bodyId = useId();
  const setOpen = (next: boolean) => {
    if (!isControlled) setInnerOpen(next);
    onOpenChange?.(next);
  };
  return (
    <div className={cx("panel-flat overflow-hidden", className)}>
      <button
        type="button"
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
        onClick={() => setOpen(!isOpen)}
        aria-expanded={isOpen}
        aria-controls={bodyId}
      >
        <span className="min-w-0">
          <span className="block text-sm font-semibold" style={{ color: "var(--text)" }}>
            {title}
          </span>
          {subtitle ? (
            <span className="mt-0.5 block text-xs" style={{ color: "var(--muted)" }}>
              {subtitle}
            </span>
          ) : null}
        </span>
        <span className="flex shrink-0 items-center gap-2">
          {right}
          <ChevronDown
            size={16}
            style={{
              color: "var(--muted)",
              transform: isOpen ? "rotate(180deg)" : "none",
              transition: "transform 160ms ease",
            }}
          />
        </span>
      </button>
      {isOpen ? (
        <div id={bodyId} className="border-t px-4 py-4" style={{ borderColor: "var(--border)" }}>
          {children}
        </div>
      ) : null}
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  className,
  size,
}: {
  value: T;
  options: { value: T; label: ReactNode }[];
  onChange: (value: T) => void;
  className?: string;
  size?: "sm";
}) {
  return (
    <div
      className={cx("segmented", size === "sm" && "segmented-sm", className)}
      role="group"
    >
      {options.map((opt) => (
        <button
          key={opt.value}
          type="button"
          className={cx(value === opt.value && "active")}
          aria-pressed={value === opt.value}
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
        <div className="max-w-md text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
          {description}
        </div>
      ) : null}
      {action ? <div className="mt-2">{action}</div> : null}
    </div>
  );
}

// ── Dialogs (portal, scroll-lock, focus trap) ─────────────────────────────
function useDialog(
  open: boolean,
  onClose: () => void,
  ref: RefObject<HTMLDivElement | null>,
) {
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const focusFirst = () => {
      const node = ref.current;
      if (!node) return;
      const target = node.querySelector<HTMLElement>(
        "[data-autofocus], button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1'])",
      );
      (target || node).focus();
    };
    const timer = window.setTimeout(focusFirst, 0);

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose();
        return;
      }
      if (e.key !== "Tab") return;
      const node = ref.current;
      if (!node) return;
      const items = Array.from(
        node.querySelectorAll<HTMLElement>(
          "button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1'])",
        ),
      ).filter((el) => el.offsetParent !== null || el === document.activeElement);
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener("keydown", onKey, true);
      document.body.style.overflow = prevOverflow;
      if (previous && typeof previous.focus === "function") {
        previous.focus();
      }
    };
  }, [open, onClose, ref]);
}

export function Drawer({
  open,
  onClose,
  title,
  actions,
  children,
  wide,
  size,
  footer,
}: {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  wide?: boolean;
  size?: "md" | "lg" | "xl";
  footer?: ReactNode;
}) {
  const panelRef = useRef<HTMLDivElement>(null);
  useDialog(open, onClose, panelRef);
  if (!open) return null;
  const resolved = size || (wide ? "xl" : "md");
  const widthClass =
    resolved === "xl" ? "max-w-5xl" : resolved === "lg" ? "max-w-3xl" : "max-w-xl";
  return createPortal(
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="animate-backdrop-in absolute inset-0"
        style={{ background: "rgba(6, 12, 8, 0.48)", backdropFilter: "blur(2px)" }}
        onMouseDown={onClose}
      />
      <aside
        ref={panelRef}
        tabIndex={-1}
        className={cx(
          "animate-slide-in-right relative flex h-full w-full flex-col border-l shadow-2xl outline-none",
          widthClass,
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
        {footer ? (
          <div
            className="flex flex-wrap items-center justify-between gap-2 border-t px-5 py-3"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            {footer}
          </div>
        ) : null}
      </aside>
    </div>,
    document.body,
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
  const panelRef = useRef<HTMLDivElement>(null);
  useDialog(open, onClose, panelRef);
  if (!open) return null;
  return createPortal(
    <div
      className="animate-backdrop-in fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: "rgba(6, 12, 8, 0.62)", backdropFilter: "blur(3px)" }}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={panelRef}
        tabIndex={-1}
        className={cx(
          "panel animate-modal-in flex max-h-[88vh] w-full flex-col overflow-hidden outline-none",
          wide ? "max-w-5xl" : "max-w-xl",
        )}
        role="dialog"
        aria-modal="true"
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
    </div>,
    document.body,
  );
}

// ── Sticky unsaved-changes bar ─────────────────────────────────────────────
export function SaveBar({
  visible,
  label = "Unsaved changes",
  onSave,
  onDiscard,
  saving,
  saveLabel = "Save changes",
  extra,
}: {
  visible: boolean;
  label?: string;
  onSave: () => void;
  onDiscard: () => void;
  saving?: boolean;
  saveLabel?: string;
  extra?: ReactNode;
}) {
  if (!visible) return null;
  return (
    <div className="sticky bottom-20 z-20 lg:bottom-4">
      <div
        className="panel flex flex-wrap items-center justify-between gap-2 px-4 py-2.5"
        style={{ borderColor: "color-mix(in srgb, var(--accent) 40%, var(--border))" }}
      >
        <span className="flex items-center gap-2 text-xs font-semibold" style={{ color: "var(--text)" }}>
          <span
            className="inline-block h-2 w-2 rounded-full"
            style={{ background: "var(--warn)" }}
          />
          {label}
          {extra}
        </span>
        <div className="flex items-center gap-2">
          <Button variant="ghost" className="!px-3 !py-1.5 text-xs" onClick={onDiscard} disabled={saving}>
            Discard
          </Button>
          <Button className="!px-3 !py-1.5 text-xs" onClick={onSave} loading={saving}>
            {saveLabel}
          </Button>
        </div>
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
    <div
      role="tablist"
      className="scroll-thin flex flex-nowrap items-center gap-1 overflow-x-auto border-b"
      style={{ borderColor: "var(--border)" }}
    >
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
      role="tab"
      aria-selected={active}
      onClick={() => ctx?.setValue(id)}
      className={cx(
        "-mb-px inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-t-lg border-b-2 px-3.5 py-2 text-sm font-semibold transition-colors",
      )}
      style={{
        borderBottomColor: active ? "var(--accent)" : "transparent",
        background: active ? "var(--accent-soft)" : "transparent",
        color: active ? "var(--accent-fg)" : "var(--muted)",
      }}
    >
      {children}
    </button>
  );
}

export function TabPanel({ id, children }: { id: string; children: ReactNode }) {
  const ctx = useContext(TabsCtx);
  if (ctx?.value !== id) return null;
  return (
    <div role="tabpanel" className="animate-fade-in">
      {children}
    </div>
  );
}
