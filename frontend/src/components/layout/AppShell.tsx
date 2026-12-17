import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { Link, NavLink, useLocation } from 'react-router';
import { ThemeToggleSwitch } from '@/components/motion/MotionPrimitives';
import { AuroraContourCanvas } from '@/components/motion/ReactBits';
import { CommandPalette } from '@/components/ui/CommandPalette';
import {
  ActivityIcon,
  ArrowOutwardIcon,
  BenchmarksIcon,
  CloseIcon,
  DashboardIcon,
  HubIcon,
  KeyIcon,
  MenuIcon,
  ModelsIcon,
  PlaygroundIcon,
  RouterIcon,
  SearchIcon,
  VisionIcon,
  type IconComponent,
} from '@/components/ui/Icons';
import { useStudio } from '@/context/StudioContext';
import { Badge, Button, M3CircularProgress } from '../ui/Primitives';

interface NavItem {
  readonly to: string;
  readonly label: string;
  readonly icon: IconComponent;
  readonly end?: boolean;
}

const NAV_GROUPS: readonly { readonly heading: string; readonly items: readonly NavItem[] }[] = [
  {
    heading: 'Workspace',
    items: [
      { to: '/dashboard', label: 'Overview', icon: DashboardIcon, end: true },
      { to: '/hub', label: 'Model Hub', icon: HubIcon },
      { to: '/models', label: 'Models & Quant', icon: ModelsIcon },
      { to: '/', label: 'Showcase Home', icon: ArrowOutwardIcon, end: true },
    ],
  },
  {
    heading: 'Inference & Routing',
    items: [
      { to: '/playground', label: 'Playground', icon: PlaygroundIcon },
      { to: '/router', label: 'Semantic Router', icon: RouterIcon },
      { to: '/vision', label: 'Vision Lab', icon: VisionIcon },
    ],
  },
  {
    heading: 'Observability',
    items: [
      { to: '/benchmarks', label: 'Benchmarks', icon: BenchmarksIcon },
      { to: '/activity', label: 'Telemetry & API', icon: ActivityIcon },
    ],
  },
];

const ROUTE_TITLES: readonly { readonly prefix: string; readonly title: string }[] = [
  { prefix: '/dashboard', title: 'Console Overview' },
  { prefix: '/hub', title: 'Model Hub' },
  { prefix: '/models', title: 'Models & Quantization' },
  { prefix: '/playground', title: 'Inference Playground' },
  { prefix: '/router', title: 'Semantic Router' },
  { prefix: '/vision', title: 'Vision Lab' },
  { prefix: '/benchmarks', title: 'Hardware Benchmarks' },
  { prefix: '/activity', title: 'Telemetry & API' },
  { prefix: '/', title: 'Overview' },
];

function SidebarContent({ onNavigate }: { readonly onNavigate?: () => void }) {
  const { presets, loadedModels, downloads } = useStudio();
  const downloadedCount = presets.filter((p) => p.downloaded).length;
  const activeDownloads = downloads.filter(
    (d) => d.status === 'queued' || d.status === 'downloading',
  ).length;

  return (
    <div className="flex h-full flex-col justify-between p-3.5">
      <div>
        <Link
          to="/"
          onClick={onNavigate}
          className="m3-interactive mb-5 flex items-center justify-between gap-2 rounded-2xl border px-3 py-2.5 transition-colors"
          style={{
            borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
            backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 75%, transparent)',
          }}
        >
          <md-ripple />
          <span className="flex items-center gap-2.5">
            <span className="leading-[0.9] font-black tracking-tight uppercase">
              <span className="block text-sm" style={{ color: 'var(--md-sys-color-on-surface)' }}>
                EMBED
              </span>
              <span className="block text-sm" style={{ color: 'var(--md-sys-color-primary)' }}>
                ROUTE
              </span>
            </span>
            <Badge tone="ok" className="px-1.5 py-0 text-[10px]">
              v5.0
            </Badge>
          </span>
          <span
            className="font-mono text-[10px] opacity-70"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            Showcase ↗
          </span>
        </Link>

        <nav aria-label="Primary" className="space-y-4">
          {NAV_GROUPS.map((group) => (
            <div key={group.heading}>
              <div
                className="mb-1.5 px-3 text-[11px] font-semibold tracking-wider uppercase"
                style={{ color: 'var(--md-sys-color-outline)' }}
              >
                {group.heading}
              </div>
              <ul className="space-y-1">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  let pill: string | null = null;
                  if (item.to === '/hub') {
                    pill =
                      activeDownloads > 0
                        ? `${activeDownloads} active`
                        : presets.length > 0
                          ? `${downloadedCount}/${presets.length}`
                          : null;
                  } else if (item.to === '/models' && loadedModels.length > 0) {
                    pill = `${loadedModels.length}`;
                  }
                  return (
                    <li key={item.to}>
                      <NavLink
                        to={item.to}
                        end={item.end}
                        onClick={onNavigate}
                        style={({ isActive }) =>
                          isActive
                            ? {
                                backgroundColor:
                                  'color-mix(in srgb, var(--md-sys-color-primary-container) 78%, transparent)',
                                color: 'var(--md-sys-color-on-primary-container)',
                                borderColor:
                                  'color-mix(in srgb, var(--md-sys-color-primary) 50%, transparent)',
                              }
                            : {
                                color: 'var(--md-sys-color-on-surface-variant)',
                                borderColor: 'transparent',
                              }
                        }
                        className="m3-interactive flex min-h-10 items-center justify-between rounded-xl border px-3 py-2 text-xs font-semibold tracking-wide transition-colors"
                      >
                        <md-ripple />
                        <span className="flex items-center gap-3">
                          <Icon className="h-[18px] w-[18px]" />
                          <span>{item.label}</span>
                        </span>
                        {pill && (
                          <span
                            className="rounded-full px-2 py-0.5 font-mono text-[11px] tabular-nums"
                            style={{
                              backgroundColor: 'var(--md-sys-color-surface-container-highest)',
                              color: 'var(--md-sys-color-on-surface)',
                            }}
                          >
                            {pill}
                          </span>
                        )}
                      </NavLink>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>
      </div>

      <div
        className="chamfer-corner-sm rounded-2xl border p-3.5 text-xs"
        style={{
          backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 85%, transparent)',
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
          color: 'var(--md-sys-color-on-surface-variant)',
        }}
      >
        <div
          className="font-mono text-[10px] font-bold tracking-wider uppercase"
          style={{ color: 'var(--md-sys-color-primary)' }}
        >
          Zero-CUDA Engine
        </div>
        <p className="mt-1 text-[11px] leading-relaxed">
          Portable WGSL shaders compiled via Naga for Vulkan, Metal, and DX12.
        </p>
      </div>
    </div>
  );
}

export function AppShell({ children }: { readonly children: ReactNode }) {
  const {
    health,
    online,
    offlineReason,
    loadedModels,
    activeModel,
    setActiveModel,
    downloads,
    apiKey,
    setApiKey,
    themeMode,
    setThemeMode,
    toasts,
    dismissToast,
  } = useStudio();
  const location = useLocation();
  const drawerRef = useRef<HTMLDialogElement>(null);
  const openBtnRef = useRef<HTMLButtonElement>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const keyPopoverId = useId();

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  useEffect(() => {
    const matched =
      ROUTE_TITLES.find((r) =>
        r.prefix === '/' ? location.pathname === '/' : location.pathname.startsWith(r.prefix),
      )?.title ?? 'EmbedRoute Studio';
    document.title = `${matched} | EmbedRoute Studio`;
  }, [location.pathname]);

  useEffect(() => {
    const dlg = drawerRef.current;
    if (!dlg) return;
    if (drawerOpen && !dlg.open) {
      dlg.showModal();
    } else if (!drawerOpen && dlg.open) {
      dlg.close();
    }
  }, [drawerOpen]);

  const activeJob = downloads.find((d) => d.status === 'queued' || d.status === 'downloading');
  const activePct =
    activeJob && activeJob.total_bytes && activeJob.total_bytes > 0
      ? Math.min(100, Math.round((activeJob.bytes_downloaded / activeJob.total_bytes) * 100))
      : null;

  return (
    <div
      className="relative min-h-dvh lg:grid lg:grid-cols-[16.5rem_minmax(0,1fr)]"
      style={{
        backgroundColor: 'var(--md-sys-color-background)',
        color: 'var(--md-sys-color-on-surface)',
      }}
    >
      <AuroraContourCanvas mode={themeMode} className="fixed inset-0 z-0 opacity-45" />

      <a
        href="#main-content"
        className="visually-hidden fixed top-2 left-2 z-50 rounded-full px-4 py-2 text-sm font-semibold"
        style={{
          backgroundColor: 'var(--md-sys-color-primary)',
          color: 'var(--md-sys-color-on-primary)',
        }}
      >
        Skip to content
      </a>

      <aside
        className="relative z-10 hidden border-r backdrop-blur-xl lg:sticky lg:top-0 lg:block lg:h-dvh lg:overflow-y-auto"
        style={{
          backgroundColor:
            'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 82%, transparent)',
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
        }}
      >
        <SidebarContent />
      </aside>

      <dialog
        ref={drawerRef}
        aria-label="Navigation drawer"
        className="mobile-drawer border-r"
        style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
        onClose={() => {
          setDrawerOpen(false);
          openBtnRef.current?.focus();
        }}
        onClick={(e) => {
          if (e.target === drawerRef.current) setDrawerOpen(false);
        }}
      >
        <div className="flex h-full flex-col">
          <div className="flex shrink-0 items-center justify-end px-3 pt-2">
            <Button
              variant="text"
              size="sm"
              aria-label="Close navigation menu"
              onClick={() => setDrawerOpen(false)}
            >
              <CloseIcon className="h-4 w-4" />
            </Button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">
            <SidebarContent onNavigate={() => setDrawerOpen(false)} />
          </div>
        </div>
      </dialog>

      <div className="relative z-10 flex min-w-0 flex-col">
        <header
          className="sticky top-3 z-20 mx-4 mt-3 flex h-14 items-center justify-between gap-3 rounded-2xl border px-4 backdrop-blur-xl sm:mx-6"
          style={{
            backgroundColor:
              'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 78%, transparent)',
            borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)',
          }}
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <Button
              ref={openBtnRef}
              variant="text"
              size="sm"
              className="lg:hidden"
              aria-label="Open navigation menu"
              aria-expanded={drawerOpen}
              onClick={() => setDrawerOpen(true)}
            >
              <MenuIcon className="h-5 w-5" />
            </Button>

            <div
              className="flex min-w-0 items-center gap-2 rounded-xl px-2.5 py-1 text-[11px]"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-high)',
                color: 'var(--md-sys-color-on-surface)',
              }}
            >
            <span
              className="relative flex h-2.5 w-2.5 shrink-0 items-center justify-center"
            >
              {online && (
                <span
                  className="status-sonar absolute inset-0 rounded-full"
                  style={{ backgroundColor: 'var(--md-ext-success)' }}
                />
              )}
              <span
                className="relative h-2 w-2 rounded-full"
                style={{
                  backgroundColor: online
                    ? 'var(--md-ext-success)'
                    : 'var(--md-sys-color-error)',
                }}
              />
            </span>
              <span className="truncate font-mono">
                {online && health
                  ? `${health.adapter} · ${health.backend.toUpperCase()}`
                  : `Offline${offlineReason ? ` (${offlineReason})` : ''}`}
              </span>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {activeJob && (
              <Link
                to="/hub"
                className="hidden items-center gap-2 rounded-full px-3 py-1 font-mono text-xs sm:inline-flex"
                style={{
                  backgroundColor: 'var(--md-sys-color-tertiary-container)',
                  color: 'var(--md-sys-color-on-tertiary-container)',
                }}
              >
                <M3CircularProgress />
                <span className="max-w-32 truncate">{activeJob.repo_id.split('/').pop()}</span>
                {activePct !== null && <span className="tabular-nums">{activePct}%</span>}
              </Link>
            )}

            {loadedModels.length > 0 && (
              <div className="hidden items-center gap-2 sm:flex">
                <label
                  htmlFor="header-active-model"
                  className="visually-hidden"
                >
                  Active Model
                </label>
                <select
                  id="header-active-model"
                  value={activeModel}
                  onChange={(e) => setActiveModel(e.target.value)}
                  style={{
                    backgroundColor: 'var(--md-sys-color-surface-container-high)',
                    color: 'var(--md-sys-color-on-surface)',
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
                  }}
                  className="h-9 max-w-56 rounded-xl border px-2.5 py-0 font-mono text-[11px] leading-9"
                >
                  {loadedModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id} ({m.precision})
                    </option>
                  ))}
                </select>
              </div>
            )}

            <button
              type="button"
              onClick={() => setCmdOpen(true)}
              aria-label="Open quick command palette"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-high)',
                color: 'var(--md-sys-color-on-surface-variant)',
              }}
              className="m3-interactive hidden min-h-9 cursor-pointer items-center gap-2 rounded-xl px-3 py-1 text-xs md:inline-flex"
            >
              <md-ripple />
              <SearchIcon className="h-3.5 w-3.5" />
              <span>Quick Jump</span>
              <kbd
                className="rounded px-1.5 py-0.5 font-mono text-[10px]"
                style={{ backgroundColor: 'var(--md-sys-color-surface-container)' }}
              >
                Ctrl+K
              </kbd>
            </button>

            <ThemeToggleSwitch
              mode={themeMode}
              onToggle={() => setThemeMode(themeMode === 'dark' ? 'light' : 'dark')}
            />

            <button
              type="button"
              popoverTarget={keyPopoverId}
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-high)',
                color: 'var(--md-sys-color-on-surface)',
              }}
              className="m3-interactive inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium"
            >
              <md-ripple />
              <KeyIcon className="h-3.5 w-3.5" />
              <span className="hidden md:inline">{apiKey ? 'Key Set' : 'API Key'}</span>
            </button>

            <div
              id={keyPopoverId}
              popover="auto"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-high)',
                color: 'var(--md-sys-color-on-surface)',
                borderColor: 'var(--md-sys-color-outline-variant)',
              }}
              className="m-auto w-[min(22rem,92vw)] rounded-3xl border p-5 shadow-2xl"
            >
              <label htmlFor="bearer-key-input" className="block text-sm font-semibold">
                Bearer API Key
              </label>
              <p className="mt-1 text-xs" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Sent as an Authorization header when EMBEDROUTE_API_KEY is enabled.
              </p>
              <input
                id="bearer-key-input"
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="sk-..."
                className="m3-input mt-3 px-3 py-2 font-mono text-xs"
              />
            </div>
          </div>
        </header>

        <main id="main-content" tabIndex={-1} className="mx-auto flex w-full max-w-7xl min-w-0 flex-1 flex-col p-4 sm:p-6">
          <div className="flex-1">{children}</div>

          {/* Signature Lando Miniature Notched Console Footer */}
          <footer
            className="mt-10 rounded-2xl p-[1px]"
            style={{ backgroundColor: 'color-mix(in srgb, var(--md-sys-color-primary) 42%, var(--md-sys-color-outline-variant))' }}
          >
            <div
              className="flex flex-wrap items-center justify-between gap-3 rounded-[15px] px-4 py-2.5 font-mono text-[11px]"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                color: 'var(--md-sys-color-on-surface-variant)',
              }}
            >
              <span className="flex items-center gap-2">
                <span className="font-bold" style={{ color: 'var(--md-sys-color-primary)' }}>
                  EMBEDROUTE v5.0
                </span>
                <span className="opacity-50">//</span>
                <span>SPIR-V · METAL · DX12 · ZERO CUDA</span>
              </span>
              <span className="flex items-center gap-4">
                <Link to="/" className="hover:underline" style={{ color: 'var(--md-sys-color-primary)' }}>
                  Showcase ↗
                </Link>
                <Link to="/activity" className="hover:underline">
                  API &amp; Metrics
                </Link>
              </span>
            </div>
          </footer>
        </main>
      </div>

      <div
        aria-live="polite"
        aria-atomic="true"
        className="pointer-events-none fixed right-4 bottom-4 z-50 flex flex-col gap-2"
      >
        {toasts.map((t) => {
          const style: React.CSSProperties =
            t.tone === 'ok'
              ? {
                  backgroundColor: 'var(--md-ext-success-container)',
                  color: 'var(--md-ext-on-success-container)',
                }
              : t.tone === 'err'
                ? {
                    backgroundColor: 'var(--md-sys-color-error-container)',
                    color: 'var(--md-sys-color-on-error-container)',
                  }
                : {
                    backgroundColor: 'var(--md-sys-color-inverse-surface)',
                    color: 'var(--md-sys-color-inverse-on-surface)',
                  };
          return (
            <div
              key={t.id}
              style={style}
              className="pointer-events-auto flex items-center gap-3 rounded-xl px-4 py-3 text-xs font-medium shadow-lg"
            >
              <span>{t.message}</span>
              <button
                type="button"
                aria-label="Dismiss notification"
                onClick={() => dismissToast(t.id)}
                className="cursor-pointer opacity-80 hover:opacity-100"
              >
                <CloseIcon className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>
      <CommandPalette open={cmdOpen} onClose={() => setCmdOpen(false)} />
    </div>
  );
}
