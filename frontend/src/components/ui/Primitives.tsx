import { useEffect, useRef, type ComponentProps, type ReactNode } from 'react';
import type { MdFilterChip } from '@material/web/chips/filter-chip.js';
import type { MdSwitch } from '@material/web/switch/switch.js';
import type { PrecisionChoice } from '@/api/schemas';
import { DecryptedText } from '@/components/motion/ReactBits';
import { cn } from '@/lib/utils';

export function Card({
  variant = 'filled',
  children,
  className,
}: {
  readonly variant?: 'filled' | 'elevated' | 'outlined';
  readonly children: ReactNode;
  readonly className?: string;
}) {
  return (
    <section
      className={cn(
        'rounded-3xl p-5 transition-colors',
        variant === 'elevated' && 'm3-card-elevated',
        variant === 'filled' && 'm3-card-filled',
        variant === 'outlined' && 'm3-card-outlined',
        className,
      )}
    >
      {variant === 'elevated' && <md-elevation />}
      {children}
    </section>
  );
}

function splitHeadlineAccent(rawTitle: string): { readonly lead: string; readonly tail: string | null } {
  const parenMatch = rawTitle.match(/^(.*?)\s*\(([^)]+)\)\s*$/);
  if (parenMatch) {
    return { lead: parenMatch[1] ?? rawTitle, tail: parenMatch[2] ?? null };
  }
  const parts = rawTitle.trim().split(/\s+/);
  if (parts.length <= 1) {
    return { lead: rawTitle, tail: null };
  }
  const tail = parts.pop() ?? null;
  return { lead: parts.join(' '), tail };
}

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  readonly eyebrow?: string;
  readonly title: string;
  readonly description: string;
  readonly actions?: ReactNode;
}) {
  const { lead, tail } = splitHeadlineAccent(title);

  return (
    <div
      className="mb-6 flex flex-col gap-3 border-b pb-5 sm:flex-row sm:items-end sm:justify-between"
      style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)' }}
    >
      <div className="min-w-0">
        {eyebrow && (
          <div
            className="mb-1.5 inline-flex items-center gap-2 rounded-full border px-3 py-0.5 font-mono text-[10px] font-semibold tracking-widest uppercase"
            style={{
              backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 80%, transparent)',
              borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
              color: 'var(--md-sys-color-primary)',
            }}
          >
            <DecryptedText text={`// ${eyebrow}`} />
          </div>
        )}
        <h1
          className="text-2xl font-black tracking-tight uppercase sm:text-3xl"
          style={{ color: 'var(--md-sys-color-on-surface)' }}
        >
          <span>{lead}</span>
          {tail && (
            <>
              {' '}
              <span
                className="font-editorial-serif font-normal italic lowercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                {tail}.
              </span>
            </>
          )}
        </h1>
        <p className="mt-1.5 max-w-2xl text-xs sm:text-sm" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
          {description}
        </p>
      </div>
      {actions && <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto sm:shrink-0">{actions}</div>}
    </div>
  );
}

export function Button({
  variant = 'tonal',
  size = 'md',
  className,
  children,
  type = 'button',
  ...props
}: ComponentProps<'button'> & {
  readonly variant?: 'primary' | 'tonal' | 'outlined' | 'text' | 'danger';
  readonly size?: 'sm' | 'md';
}) {
  const sizes = {
    sm: 'min-h-8 px-3.5 py-1 text-[11px] rounded-xl',
    md: 'min-h-10 px-5 py-2 text-xs rounded-xl',
  } as const;

  const stylesByVariant: Record<'primary' | 'tonal' | 'outlined' | 'text' | 'danger', React.CSSProperties> = {
    primary: {
      backgroundColor: 'var(--md-sys-color-primary)',
      color: 'var(--md-sys-color-on-primary)',
    },
    tonal: {
      backgroundColor: 'var(--md-sys-color-secondary-container)',
      color: 'var(--md-sys-color-on-secondary-container)',
    },
    outlined: {
      backgroundColor: 'transparent',
      color: 'var(--md-sys-color-primary)',
      borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 75%, transparent)',
      borderWidth: '1px',
      borderStyle: 'solid',
    },
    text: {
      backgroundColor: 'transparent',
      color: 'var(--md-sys-color-primary)',
    },
    danger: {
      backgroundColor: 'var(--md-sys-color-error-container)',
      color: 'var(--md-sys-color-on-error-container)',
    },
  };

  return (
    <button
      type={type}
      style={stylesByVariant[variant]}
      className={cn(
        'm3-interactive er-btn-sheen group inline-flex cursor-pointer items-center justify-center gap-2 font-mono font-bold tracking-wider uppercase transition-all duration-150 hover:-translate-y-0.5 hover:shadow-md active:translate-y-0 disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:translate-y-0 disabled:hover:shadow-none',
        sizes[size],
        className,
      )}
      {...props}
    >
      <md-ripple />
      {children}
    </button>
  );
}

export function Badge({
  tone = 'neutral',
  children,
  className,
}: {
  readonly tone?: 'neutral' | 'ok' | 'warn' | 'err' | 'info' | 'tertiary';
  readonly children: ReactNode;
  readonly className?: string;
}) {
  const toneStyle: Record<'neutral' | 'ok' | 'warn' | 'err' | 'info' | 'tertiary', React.CSSProperties> = {
    neutral: {
      backgroundColor: 'var(--md-sys-color-surface-container-highest)',
      color: 'var(--md-sys-color-on-surface-variant)',
    },
    ok: {
      backgroundColor: 'var(--md-ext-success-container)',
      color: 'var(--md-ext-on-success-container)',
    },
    warn: {
      backgroundColor: 'var(--md-ext-warn-container)',
      color: 'var(--md-ext-on-warn-container)',
    },
    err: {
      backgroundColor: 'var(--md-sys-color-error-container)',
      color: 'var(--md-sys-color-on-error-container)',
    },
    info: {
      backgroundColor: 'var(--md-sys-color-primary-container)',
      color: 'var(--md-sys-color-on-primary-container)',
    },
    tertiary: {
      backgroundColor: 'var(--md-sys-color-tertiary-container)',
      color: 'var(--md-sys-color-on-tertiary-container)',
    },
  };

  return (
    <span
      style={{
        ...toneStyle[tone],
        borderColor: 'color-mix(in srgb, currentColor 18%, transparent)',
      }}
      className={cn(
        'inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border px-2.5 py-0.5 font-mono text-[10.5px] font-semibold tracking-wide',
        className,
      )}
    >
      {children}
    </span>
  );
}

export function M3LinearProgress({
  value,
  indeterminate = false,
  className,
}: {
  readonly value?: number;
  readonly indeterminate?: boolean;
  readonly className?: string;
}) {
  return (
    <md-linear-progress
      value={value}
      indeterminate={indeterminate || undefined}
      className={cn('block w-full overflow-hidden rounded-full', className)}
    />
  );
}

export function M3CircularProgress({
  indeterminate = true,
  className,
}: {
  readonly indeterminate?: boolean;
  readonly className?: string;
}) {
  return (
    <md-circular-progress
      indeterminate={indeterminate || undefined}
      className={className}
      style={{ '--md-circular-progress-size': '18px' } as React.CSSProperties}
    />
  );
}

export function M3Switch({
  checked,
  onChange,
  label,
}: {
  readonly checked: boolean;
  readonly onChange: (next: boolean) => void;
  readonly label: string;
}) {
  const ref = useRef<MdSwitch>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.selected = checked;
    const handler = () => onChange(el.selected);
    el.addEventListener('change', handler);
    return () => el.removeEventListener('change', handler);
  }, [checked, onChange]);

  return (
    <label
      className="inline-flex cursor-pointer items-center gap-2.5 text-xs font-medium select-none"
      style={{ color: 'var(--md-sys-color-on-surface)' }}
    >
      <md-switch ref={ref} icons selected={checked || undefined} />
      <span>{label}</span>
    </label>
  );
}

export function M3FilterChip({
  label,
  selected,
  onClick,
}: {
  readonly label: string;
  readonly selected: boolean;
  readonly onClick: () => void;
}) {
  const ref = useRef<MdFilterChip>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.selected = selected;
  }, [selected]);

  return (
    <md-filter-chip
      ref={ref}
      label={label}
      selected={selected || undefined}
      onClick={onClick}
    />
  );
}

const PRECISIONS: readonly { readonly id: PrecisionChoice; readonly sub: string; readonly ratio: number }[] = [
  { id: 'f32', sub: '1x Float32', ratio: 1 },
  { id: 'f16', sub: '2x Packed', ratio: 0.5 },
  { id: 'f16_hw', sub: 'HW FP16', ratio: 0.5 },
  { id: 'i8', sub: '4x INT8', ratio: 0.25 },
  { id: 'i4', sub: '8x INT4', ratio: 0.125 },
  { id: 'q4_k', sub: '4-bit K', ratio: 0.141 },
];

export function precisionVramRatio(p: PrecisionChoice): number {
  return PRECISIONS.find((x) => x.id === p)?.ratio ?? 1;
}

export function PrecisionPicker({
  value,
  onChange,
  compact = false,
}: {
  readonly value: PrecisionChoice;
  readonly onChange: (p: PrecisionChoice) => void;
  readonly compact?: boolean;
}) {
  return (
    <div
      className={cn(
        'grid gap-2',
        compact ? 'grid-cols-2 sm:grid-cols-3' : 'grid-cols-2 sm:grid-cols-3 md:grid-cols-6',
      )}
      role="radiogroup"
      aria-label="Target weight precision"
    >
      {PRECISIONS.map((item) => {
        const active = value === item.id;
        return (
          <button
            key={item.id}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(item.id)}
            style={{
              backgroundColor: active
                ? 'var(--md-sys-color-primary-container)'
                : 'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 85%, transparent)',
              color: active
                ? 'var(--md-sys-color-on-primary-container)'
                : 'var(--md-sys-color-on-surface-variant)',
              borderColor: active
                ? 'var(--md-sys-color-primary)'
                : 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
            }}
            className="m3-interactive chamfer-corner-sm min-h-12 cursor-pointer rounded-xl border px-2.5 py-2 text-center transition-colors"
          >
            <md-ripple />
            <span className="block font-mono text-xs font-bold">{item.id}</span>
            <span className="block font-mono text-[10px] opacity-80">{item.sub}</span>
          </button>
        );
      })}
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = 'Confirm',
  onConfirm,
  onClose,
}: {
  readonly open: boolean;
  readonly title: string;
  readonly message: string;
  readonly confirmLabel?: string;
  readonly onConfirm: () => void;
  readonly onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  return (
    <dialog
      ref={ref}
      aria-labelledby="confirm-dialog-title"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}
      style={{
        backgroundColor: 'var(--md-sys-color-surface-container-high)',
        color: 'var(--md-sys-color-on-surface)',
      }}
      className="m-auto w-[min(26rem,92vw)] rounded-3xl p-6 shadow-2xl backdrop:bg-black/65 backdrop:backdrop-blur-xs"
    >
      <h2 id="confirm-dialog-title" className="text-lg font-medium">
        {title}
      </h2>
      <p className="mt-2 text-sm" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
        {message}
      </p>
      <div className="mt-6 flex justify-end gap-2">
        <Button variant="text" onClick={onClose}>
          Cancel
        </Button>
        <Button
          variant="danger"
          onClick={() => {
            onConfirm();
            onClose();
          }}
        >
          {confirmLabel}
        </Button>
      </div>
    </dialog>
  );
}
