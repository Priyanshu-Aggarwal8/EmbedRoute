import type { ComponentProps } from 'react';
import { DarkModeIcon, LightModeIcon } from '@/components/ui/Icons';
import type { ThemeMode } from '@/theme/m3Theme';
import { cn } from '@/lib/utils';

export function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

export function BeamButton({
  children,
  className,
  type = 'button',
  ...props
}: ComponentProps<'button'>) {
  return (
    <span className="uiverse-beam-wrap shadow-sm">
      <button
        type={type}
        style={{
          backgroundColor: 'var(--md-sys-color-primary-container)',
          color: 'var(--md-sys-color-on-primary-container)',
        }}
        className={cn(
          'm3-interactive er-btn-sheen group inline-flex min-h-10 cursor-pointer items-center justify-center gap-2 rounded-full px-5 py-2 text-sm font-semibold tracking-tight transition-transform hover:-translate-y-0.5 active:translate-y-0 disabled:cursor-not-allowed disabled:opacity-50',
          className,
        )}
        {...props}
      >
        <md-ripple />
        {children}
      </button>
    </span>
  );
}

export function ThemeToggleSwitch({
  mode,
  onToggle,
}: {
  readonly mode: ThemeMode;
  readonly onToggle: () => void;
}) {
  const isLight = mode === 'light';
  return (
    <button
      type="button"
      role="switch"
      aria-checked={isLight}
      aria-label={`Theme mode: ${isLight ? 'Light Vulkan Teal' : 'Dark Compute Cobalt'}. Activate to switch.`}
      onClick={onToggle}
      style={{
        background: isLight
          ? 'linear-gradient(135deg, #00796B 0%, #26A69A 100%)'
          : 'linear-gradient(135deg, #161D38 0%, #273469 100%)',
        borderColor: isLight ? '#4DB6AC' : '#4F74FF',
      }}
      className="m3-interactive relative inline-flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-full border p-1 transition-all duration-300 sm:w-[124px] sm:justify-start"
    >
      <md-ripple />
      <span
        aria-hidden="true"
        className={cn(
          'pointer-events-none absolute inset-y-0 hidden items-center font-mono text-[10px] font-semibold tracking-tight transition-opacity duration-200 sm:flex',
          isLight ? 'left-3 text-white' : 'right-3 text-slate-200',
        )}
      >
        {isLight ? 'Teal Light' : 'Cobalt Dark'}
      </span>

      <span
        aria-hidden="true"
        style={{
          transitionTimingFunction: 'cubic-bezier(0.34, 1.56, 0.64, 1)',
          backgroundColor: isLight ? '#FFFBEB' : '#B8C4FF',
          color: isLight ? '#B45309' : '#142778',
        }}
        className={cn(
          'relative z-1 grid h-7 w-7 place-items-center rounded-full shadow-md transition-transform duration-300',
          isLight ? 'sm:translate-x-[86px]' : 'sm:translate-x-0',
        )}
      >
        {isLight ? <LightModeIcon className="h-4 w-4" /> : <DarkModeIcon className="h-4 w-4" />}
      </span>
    </button>
  );
}

const MARQUEE_TOKENS = [
  'RUST 1.88 + WGPU',
  'PORTABLE WGSL COMPUTE',
  'NAGA -> SPIR-V / METAL / DX12',
  'ZERO CUDA LOCK-IN',
  'PAGED ATTENTION KV-CACHE',
  'COLBERT MAXSIM RERANK',
  'F16 / INT8 / INT4 PACKED',
  'HNSW SEMANTIC CACHE',
  'OPENAI HTTP + TONIC GRPC',
] as const;

export function KineticMarquee() {
  const renderTrack = (keyPrefix: string) => (
    <div className="flex shrink-0 items-center gap-6 px-3">
      {MARQUEE_TOKENS.map((item, i) => (
        <span
          key={`${keyPrefix}-${i}`}
          className="inline-flex items-center gap-3 font-mono text-[11px] tracking-wider whitespace-nowrap uppercase"
        >
          <span
            className="h-1.5 w-1.5 rounded-full"
            style={{ backgroundColor: 'var(--md-sys-color-primary)' }}
          />
          <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>{item}</span>
        </span>
      ))}
    </div>
  );

  return (
    <div
      className="kinetic-marquee relative overflow-hidden rounded-full border py-2.5"
      style={{
        backgroundColor: 'var(--md-sys-color-surface-container-low)',
        borderColor: 'var(--md-sys-color-outline-variant)',
      }}
      aria-label="Compute architecture highlights"
    >
      <div className="kinetic-marquee-track">
        {renderTrack('a')}
        {renderTrack('b')}
      </div>
    </div>
  );
}
