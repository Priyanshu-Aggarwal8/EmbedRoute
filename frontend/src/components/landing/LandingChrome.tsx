import { useEffect, useRef } from 'react';
import { Link } from 'react-router';
import { ThemeToggleSwitch } from '@/components/motion/MotionPrimitives';
import { Magnet } from '@/components/motion/ReactBits';
import {
  ArrowOutwardIcon,
  CloseIcon,
  MenuIcon,
} from '@/components/ui/Icons';
import type { ThemeMode } from '@/theme/m3Theme';

const OVERLAY_LINKS: readonly { readonly label: string; readonly to: string; readonly tag: string }[] = [
  { label: 'SHOWCASE', to: '/', tag: '00' },
  { label: 'CONSOLE', to: '/dashboard', tag: '01' },
  { label: 'PIPELINE STUDIO', to: '/pipeline', tag: '02' },
  { label: 'MODEL HUB', to: '/hub', tag: '03' },
  { label: 'QUANTIZATION', to: '/models', tag: '04' },
  { label: 'VISION LAB', to: '/vision', tag: '05' },
  { label: 'BENCHMARKS', to: '/benchmarks', tag: '06' },
  { label: 'GATEWAY & HA', to: '/ops', tag: '07' },
];

export function LandingTopBar({
  online,
  adapter,
  themeMode,
  onToggleTheme,
  onOpenMenu,
}: {
  readonly online: boolean;
  readonly adapter: string;
  readonly themeMode: ThemeMode;
  readonly onToggleTheme: () => void;
  readonly onOpenMenu: () => void;
}) {
  return (
    <header className="fixed inset-x-0 top-0 z-40 px-4 py-3 sm:px-8 sm:py-4">
      <div
        style={{
          backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 76%, transparent)',
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)',
        }}
        className="flex w-full items-center justify-between gap-3 rounded-2xl border px-4 py-2.5 backdrop-blur-xl sm:px-6"
      >
        {/* Left: Stacked Condensed Wordmark + Hardware Dot */}
        <Link to="/" className="group flex items-center gap-3">
          <div className="leading-[0.9] font-extrabold tracking-tight uppercase">
            <span className="block text-sm">EMBED</span>
            <span
              className="block text-sm"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              ROUTE
            </span>
          </div>
          <span
            className="hidden items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[10px] md:inline-flex"
            style={{
              borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
              color: 'var(--md-sys-color-on-surface-variant)',
            }}
          >
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{
                backgroundColor: online ? 'var(--md-ext-success)' : 'var(--md-sys-color-error)',
              }}
            />
            <span className="max-w-44 truncate">{adapter}</span>
          </span>
        </Link>

        {/* Center: Section Jumpers + Monogram */}
        <nav
          aria-label="Landing sections"
          className="hidden items-center gap-6 font-mono text-xs lg:flex"
        >
          <a
            href="#xray"
            className="transition-colors hover:opacity-100"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            X-RAY
          </a>
          <a
            href="#models"
            className="transition-colors hover:opacity-100"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            MODELS
          </a>
          <a
            href="#architecture"
            className="transition-colors hover:opacity-100"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            ENGINE
          </a>
        </nav>

        {/* Right: Theme Switch + Console CTA + Menu Button */}
        <div className="flex items-center gap-2.5">
          <div className="hidden sm:block">
            <ThemeToggleSwitch mode={themeMode} onToggle={onToggleTheme} />
          </div>

          <Magnet strength={0.18}>
            <Link
              to="/dashboard"
              style={{
                backgroundColor: 'var(--md-sys-color-primary)',
                color: 'var(--md-sys-color-on-primary)',
              }}
              className="inline-flex h-9 items-center gap-1.5 rounded-xl px-4 font-mono text-xs font-bold tracking-wider uppercase shadow-md transition-transform hover:-translate-y-0.5"
            >
              <span>Console</span>
              <ArrowOutwardIcon className="h-3.5 w-3.5" />
            </Link>
          </Magnet>

          <button
            type="button"
            onClick={onOpenMenu}
            aria-label="Open full-screen navigation menu"
            style={{
              backgroundColor: 'var(--md-sys-color-surface-container-high)',
              color: 'var(--md-sys-color-on-surface)',
              borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 65%, transparent)',
            }}
            className="grid h-9 w-9 cursor-pointer place-items-center rounded-xl border transition-colors hover:opacity-85"
          >
            <MenuIcon className="h-4 w-4" />
          </button>
        </div>
      </div>
    </header>
  );
}

export function LandingMenuOverlay({
  open,
  onClose,
  themeMode,
  onToggleTheme,
}: {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly themeMode: ThemeMode;
  readonly onToggleTheme: () => void;
}) {
  const dlgRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dlg = dlgRef.current;
    if (!dlg) return;
    if (open && !dlg.open) dlg.showModal();
    else if (!open && dlg.open) dlg.close();
  }, [open]);

  return (
    <dialog
      ref={dlgRef}
      onClose={onClose}
      aria-label="Site navigation"
      style={{
        backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
        color: 'var(--md-sys-color-on-surface)',
      }}
      className="fixed inset-0 m-0 h-dvh max-h-none w-screen max-w-none border-0 p-0 backdrop:bg-black/80"
    >
      <div className="relative flex h-full flex-col justify-between overflow-y-auto px-6 py-8 sm:px-12">
        <div className="flex items-center justify-between">
          <span className="font-mono text-xs font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
            EMBEDROUTE // NAVIGATION
          </span>
          <div className="flex items-center gap-3">
            <ThemeToggleSwitch mode={themeMode} onToggle={onToggleTheme} />
            <button
              type="button"
              onClick={onClose}
              aria-label="Close navigation menu"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-high)',
                color: 'var(--md-sys-color-on-surface)',
              }}
              className="grid h-10 w-10 cursor-pointer place-items-center rounded-xl"
            >
              <CloseIcon className="h-5 w-5" />
            </button>
          </div>
        </div>

        <nav aria-label="Full-screen menu" className="mx-auto my-8 flex w-full max-w-2xl flex-col gap-2">
          {OVERLAY_LINKS.map((item) => (
            <Link
              key={item.to}
              to={item.to}
              onClick={onClose}
              className="group flex items-baseline justify-between border-b py-3 transition-colors"
              style={{
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
              }}
            >
              <span className="flex items-baseline gap-4">
                <span className="font-mono text-xs opacity-50">{item.tag}</span>
                <span className="text-2xl font-extrabold tracking-tight transition-transform duration-200 group-hover:translate-x-3 sm:text-4xl md:text-5xl">
                  {item.label}
                </span>
              </span>
              <ArrowOutwardIcon
                className="h-5 w-5 opacity-40 transition-all group-hover:translate-x-1 group-hover:-translate-y-1 group-hover:opacity-100"
                style={{ color: 'var(--md-sys-color-primary)' }}
              />
            </Link>
          ))}
        </nav>

        <div
          className="flex flex-wrap items-center justify-between gap-4 font-mono text-xs"
          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
        >
          <span>OPEN-SOURCE RUST + WGPU COMPUTE ENGINE</span>
          <span>HTTP :8080 · TONIC GRPC :50051 · PROMETHEUS /METRICS</span>
        </div>
      </div>
    </dialog>
  );
}

export function LandingNotchedFooter({
  adapter,
  precision,
}: {
  readonly adapter: string;
  readonly precision: string;
}) {
  return (
    <footer
      style={{ backgroundColor: 'var(--md-sys-color-primary-container)' }}
      className="relative px-3 pt-6 pb-5 sm:px-6 sm:pt-8 sm:pb-6"
    >
      {/* Top Architectural Notch Card Frame */}
      <div className="w-full">
        <div
          className="mx-auto h-4 w-40 rounded-t-2xl sm:w-56"
          style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
        />
        <div
          style={{
            backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
            color: 'var(--md-sys-color-on-surface)',
          }}
          className="relative overflow-hidden rounded-3xl px-6 py-12 sm:px-12 sm:py-16"
        >
          {/* Subtle topologic rings behind statement */}
          <svg
            aria-hidden="true"
            viewBox="0 0 800 320"
            className="pointer-events-none absolute inset-0 h-full w-full opacity-20"
          >
            <ellipse
              cx="400"
              cy="170"
              rx="280"
              ry="120"
              fill="none"
              stroke="var(--md-sys-color-primary)"
              strokeWidth="1"
            />
            <ellipse
              cx="400"
              cy="170"
              rx="190"
              ry="82"
              fill="none"
              stroke="var(--md-sys-color-outline-variant)"
              strokeWidth="1"
              strokeDasharray="6 6"
            />
          </svg>

          <div className="relative z-1 grid items-center gap-8 md:grid-cols-12">
            {/* Left Links */}
            <div className="space-y-2 md:col-span-3">
              <div className="font-mono text-[10px] tracking-widest uppercase opacity-60">
                STUDIO
              </div>
              <ul className="space-y-1.5 text-sm font-bold tracking-tight uppercase">
                <li>
                  <Link to="/dashboard" className="hover:underline">Console Overview</Link>
                </li>
                <li>
                  <Link to="/hub" className="hover:underline">Model Hub</Link>
                </li>
                <li>
                  <Link to="/models" className="hover:underline">Quantization</Link>
                </li>
                <li>
                  <Link to="/benchmarks" className="hover:underline">Benchmarks</Link>
                </li>
              </ul>
            </div>

            {/* Center Display Statement + Z-Overlapped Geometric Compute Core */}
            <div className="text-center md:col-span-6">
              <div className="text-3xl font-extrabold tracking-tight uppercase sm:text-5xl">
                BUILT FOR{' '}
                <span
                  className="font-editorial-serif font-normal italic"
                  style={{ color: 'var(--md-sys-color-primary)' }}
                >
                  EVERY
                </span>{' '}
                GPU.
              </div>
              <p
                className="mx-auto mt-3 max-w-md font-mono text-xs"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                {adapter} · {precision} · ZERO CUDA LOCK-IN
              </p>

              <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
                <Magnet>
                  <Link
                    to="/dashboard"
                    style={{
                      backgroundColor: 'var(--md-sys-color-primary)',
                      color: 'var(--md-sys-color-on-primary)',
                    }}
                    className="inline-flex min-h-11 items-center gap-2 rounded-full px-6 py-2.5 font-mono text-xs font-bold tracking-wider uppercase shadow-lg"
                  >
                    <span>Launch Console</span>
                    <ArrowOutwardIcon className="h-4 w-4" />
                  </Link>
                </Magnet>
                <Link
                  to="/pipeline"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    color: 'var(--md-sys-color-on-surface)',
                  }}
                  className="inline-flex min-h-11 items-center rounded-full border px-5 py-2.5 font-mono text-xs font-semibold tracking-wider uppercase"
                >
                  Open Pipeline Studio
                </Link>
              </div>
            </div>

            {/* Right Links */}
            <div className="space-y-2 md:col-span-3 md:text-right">
              <div className="font-mono text-[10px] tracking-widest uppercase opacity-60">
                RUNTIME
              </div>
              <ul className="space-y-1.5 text-sm font-bold tracking-tight uppercase">
                <li>
                  <Link to="/pipeline" className="hover:underline">Pipeline Studio</Link>
                </li>
                <li>
                  <Link to="/models" className="hover:underline">Models &amp; Quant</Link>
                </li>
                <li>
                  <Link to="/vision" className="hover:underline">Vision Lab</Link>
                </li>
                <li>
                  <Link to="/activity" className="hover:underline">Telemetry &amp; SDK</Link>
                </li>
                <li>
                  <Link to="/ops" className="hover:underline">Gateway &amp; HA</Link>
                </li>
              </ul>
            </div>
          </div>
        </div>
      </div>

      <div
        className="mt-4 flex w-full flex-wrap items-center justify-between gap-2 px-2 font-mono text-[11px]"
        style={{ color: 'var(--md-sys-color-on-primary-container)' }}
      >
        <span>EMBEDROUTE v7.0 // OPEN-SOURCE RUST + WGPU</span>
        <span>SPIR-V · METAL · DX12</span>
      </div>
    </footer>
  );
}
