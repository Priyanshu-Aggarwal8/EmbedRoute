import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Link, NavLink, useLocation } from 'react-router';
import { ThemeToggleSwitch } from '@/components/motion/MotionPrimitives';
import { AuroraContourCanvas } from '@/components/motion/ReactBits';
import { CommandPalette } from '@/components/ui/CommandPalette';
import {
  ActivityIcon,
  ArrowOutwardIcon,
  BenchmarksIcon,
  BoltIcon,
  CloseIcon,
  DashboardIcon,
  HubIcon,
  KeyIcon,
  LayersIcon,
  MenuIcon,
  ModelsIcon,
  PanelLeftIcon,
  SearchIcon,
  VisionIcon,
  type IconComponent,
} from '@/components/ui/Icons';
import { useStudio } from '@/context/StudioContext';
import { cn } from '@/lib/utils';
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
      { to: '/pipeline', label: 'Pipeline Studio', icon: LayersIcon },
      { to: '/', label: 'Showcase Home', icon: ArrowOutwardIcon, end: true },
    ],
  },
  {
    heading: 'Models & Hardware',
    items: [
      { to: '/hub', label: 'Model Hub', icon: HubIcon },
      { to: '/models', label: 'Models & Quant', icon: ModelsIcon },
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
  { prefix: '/pipeline', title: 'Pipeline Studio' },
  { prefix: '/vision', title: 'Vision Lab' },
  { prefix: '/benchmarks', title: 'Hardware Benchmarks' },
  { prefix: '/activity', title: 'Telemetry & API' },
  { prefix: '/', title: 'Overview' },
];

const SIDEBAR_STORAGE_KEY = 'er-sidebar-collapsed-v1';

function readInitialSidebarCollapsed(): boolean {
  try {
    return window.localStorage.getItem(SIDEBAR_STORAGE_KEY) === 'true';
  } catch {
    return false;
  }
}

interface FloatingTooltipState {
  readonly label: string;
  readonly meta?: string;
  readonly top: number;
  readonly left: number;
}

function SidebarContent({
  collapsed = false,
  onToggleCollapse,
  onNavigate,
}: {
  readonly collapsed?: boolean;
  readonly onToggleCollapse?: () => void;
  readonly onNavigate?: () => void;
}) {
  const { presets, loadedModels, downloads } = useStudio();
  const downloadedCount = presets.filter((p) => p.downloaded).length;
  const activeDownloads = downloads.filter(
    (d) => d.status === 'queued' || d.status === 'downloading',
  ).length;
  const [tooltip, setTooltip] = useState<FloatingTooltipState | null>(null);

  useEffect(() => {
    setTooltip(null);
  }, [collapsed]);

  const showTooltip = (el: HTMLElement, label: string, meta?: string) => {
    if (!collapsed) return;
    const rect = el.getBoundingClientRect();
    setTooltip({
      label,
      meta,
      top: rect.top + rect.height / 2,
      left: rect.right + 10,
    });
  };

  const hideTooltip = () => setTooltip(null);
  const canCollapse = Boolean(onToggleCollapse) && !onNavigate;

  return (
    <div className={cn('flex h-full flex-col justify-between gap-3', collapsed ? 'px-2 py-3' : 'px-3 py-3')}>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {/* Unified Top Header Row — aligns 1:1 with main top bar */}
        {collapsed ? (
          <div className="mb-3 flex h-14 items-center justify-center">
            {canCollapse && (
              <button
                type="button"
                onClick={onToggleCollapse}
                onMouseEnter={(e) => showTooltip(e.currentTarget, 'Expand sidebar', 'Ctrl+B')}
                onFocus={(e) => showTooltip(e.currentTarget, 'Expand sidebar', 'Ctrl+B')}
                onMouseLeave={hideTooltip}
                onBlur={hideTooltip}
                aria-label="Expand sidebar"
                aria-expanded={false}
                className="flex h-11 w-11 cursor-pointer items-center justify-center rounded-xl transition-colors hover:bg-[color-mix(in_srgb,var(--md-sys-color-on-surface)_8%,transparent)]"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                <PanelLeftIcon className="h-[22px] w-[22px]" />
              </button>
            )}
          </div>
        ) : (
          <div className="mb-3 flex h-14 items-center justify-between gap-1 px-1">
            <Link
              to="/"
              onClick={onNavigate}
              className="group flex min-w-0 items-center gap-2 rounded-xl px-1.5 py-1 transition-colors hover:bg-[color-mix(in_srgb,var(--md-sys-color-on-surface)_6%,transparent)]"
            >
              <span
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg font-mono text-xs font-black tracking-tight"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--md-sys-color-primary-container) 70%, transparent)',
                  color: 'var(--md-sys-color-primary)',
                }}
              >
                ER
              </span>
              <span className="text-[13px] font-black tracking-tight whitespace-nowrap uppercase">
                <span style={{ color: 'var(--md-sys-color-on-surface)' }}>Embed</span>
                <span style={{ color: 'var(--md-sys-color-primary)' }}>Route</span>
              </span>
              <Badge tone="ok" className="shrink-0 px-1.5 py-0 text-[9.5px]">
                v5.0
              </Badge>
            </Link>
            {canCollapse && (
              <button
                type="button"
                onClick={onToggleCollapse}
                title="Collapse sidebar (Ctrl+B)"
                aria-label="Collapse sidebar"
                aria-expanded={true}
                className="flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-lg transition-colors hover:bg-[color-mix(in_srgb,var(--md-sys-color-on-surface)_8%,transparent)]"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                <PanelLeftIcon className="h-[20px] w-[20px]" />
              </button>
            )}
          </div>
        )}

        <nav aria-label="Primary" className={collapsed ? 'space-y-2.5' : 'space-y-4'}>
          {NAV_GROUPS.map((group, groupIdx) => (
            <div key={group.heading}>
              {collapsed && groupIdx > 0 && (
                <div
                  className="mx-auto mb-2.5 h-px w-8"
                  style={{
                    backgroundColor:
                      'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)',
                  }}
                />
              )}
              {!collapsed && (
                <div
                  className="mb-1 px-2.5 text-[10.5px] font-semibold tracking-wider uppercase"
                  style={{ color: 'var(--md-sys-color-outline)' }}
                >
                  {group.heading}
                </div>
              )}
              <ul className={collapsed ? 'space-y-1' : 'space-y-0.5'}>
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
                  const hasActiveDot =
                    (item.to === '/hub' && activeDownloads > 0) ||
                    (item.to === '/models' && loadedModels.length > 0);
                  return (
                    <li key={item.to}>
                      <NavLink
                        to={item.to}
                        end={item.end}
                        onClick={onNavigate}
                        onMouseEnter={(e) => showTooltip(e.currentTarget, item.label, pill ?? undefined)}
                        onFocus={(e) => showTooltip(e.currentTarget, item.label, pill ?? undefined)}
                        onMouseLeave={hideTooltip}
                        onBlur={hideTooltip}
                        aria-label={collapsed ? item.label : undefined}
                        style={({ isActive }) =>
                          isActive
                            ? {
                                backgroundColor:
                                  'color-mix(in srgb, var(--md-sys-color-primary-container) 62%, transparent)',
                                color: 'var(--md-sys-color-on-primary-container)',
                              }
                            : {
                                color: 'var(--md-sys-color-on-surface-variant)',
                              }
                        }
                        className={({ isActive }) =>
                          cn(
                            'relative flex items-center rounded-xl text-[13px] font-medium transition-colors',
                            !isActive &&
                              'hover:bg-[color-mix(in_srgb,var(--md-sys-color-on-surface)_7%,transparent)] hover:text-[var(--md-sys-color-on-surface)]',
                            collapsed
                              ? 'mx-auto h-11 w-11 justify-center px-0'
                              : 'h-10 justify-between px-2.5',
                          )
                        }
                      >
                        {({ isActive }) => (
                          <>
                            {isActive && !collapsed && (
                              <span
                                className="absolute top-2 bottom-2 left-0 w-0.5 rounded-r-full"
                                style={{ backgroundColor: 'var(--md-sys-color-primary)' }}
                              />
                            )}
                            <span
                              className={cn(
                                'flex items-center',
                                collapsed ? 'justify-center' : 'min-w-0 gap-3 pl-0.5',
                              )}
                            >
                              <Icon
                                className={collapsed ? 'h-[22px] w-[22px]' : 'h-5 w-5'}
                                style={isActive ? { color: 'var(--md-sys-color-primary)' } : undefined}
                              />
                              {!collapsed && <span className="truncate whitespace-nowrap">{item.label}</span>}
                            </span>
                            {collapsed && hasActiveDot && (
                              <span
                                className="absolute top-2 right-2 h-2 w-2 rounded-full"
                                style={{
                                  backgroundColor:
                                    item.to === '/hub' && activeDownloads > 0
                                      ? 'var(--md-ext-warn)'
                                      : 'var(--md-ext-success)',
                                  boxShadow: '0 0 0 2px var(--md-sys-color-surface-container-lowest)',
                                }}
                              />
                            )}
                            {!collapsed && pill && (
                              <span
                                className="shrink-0 rounded-full px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums"
                                style={{
                                  backgroundColor: 'var(--md-sys-color-surface-container-highest)',
                                  color: 'var(--md-sys-color-on-surface-variant)',
                                }}
                              >
                                {pill}
                              </span>
                            )}
                          </>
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

      {collapsed ? (
        <div
          tabIndex={0}
          role="note"
          aria-label="Zero-CUDA Engine: Vulkan, Metal, DX12"
          onMouseEnter={(e) => showTooltip(e.currentTarget, 'Zero-CUDA Engine', 'WGSL')}
          onFocus={(e) => showTooltip(e.currentTarget, 'Zero-CUDA Engine', 'WGSL')}
          onMouseLeave={hideTooltip}
          onBlur={hideTooltip}
          className="mx-auto flex h-11 w-11 cursor-default items-center justify-center rounded-xl transition-colors hover:bg-[color-mix(in_srgb,var(--md-sys-color-on-surface)_7%,transparent)]"
          style={{ color: 'var(--md-sys-color-primary)' }}
        >
          <BoltIcon className="h-[21px] w-[21px]" />
        </div>
      ) : (
        <div
          className="rounded-xl px-3 py-2.5 text-xs"
          style={{
            backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 70%, transparent)',
            color: 'var(--md-sys-color-on-surface-variant)',
          }}
        >
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-bold tracking-wider uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
            <BoltIcon className="h-3.5 w-3.5" />
            <span>Zero-CUDA Engine</span>
          </div>
          <p className="mt-1 text-[11px] leading-snug opacity-85">
            WGSL shaders compiled via Naga for Vulkan, Metal, and DX12.
          </p>
        </div>
      )}

      {collapsed &&
        tooltip &&
        createPortal(
          <div
            role="tooltip"
            style={{
              top: tooltip.top,
              left: tooltip.left,
              transform: 'translateY(-50%)',
              backgroundColor: 'var(--md-sys-color-surface-container-highest)',
              color: 'var(--md-sys-color-on-surface)',
              borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 60%, transparent)',
            }}
            className="pointer-events-none fixed z-50 flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs font-medium whitespace-nowrap shadow-xl backdrop-blur-md"
          >
            <span>{tooltip.label}</span>
            {tooltip.meta && (
              <span
                className="rounded px-1.5 py-0.5 font-mono text-[10px]"
                style={{
                  backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  color: 'var(--md-sys-color-on-surface-variant)',
                }}
              >
                {tooltip.meta}
              </span>
            )}
          </div>,
          document.body,
        )}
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
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(readInitialSidebarCollapsed);
  const [cmdOpen, setCmdOpen] = useState(false);
  const keyPopoverId = useId();

  useEffect(() => {
    try {
      window.localStorage.setItem(SIDEBAR_STORAGE_KEY, String(sidebarCollapsed));
    } catch {
      // Ignore storage quota errors in private browsing mode
    }
  }, [sidebarCollapsed]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((prev) => !prev);
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA') return;
        e.preventDefault();
        setSidebarCollapsed((prev) => !prev);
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
      className={cn(
        'relative min-h-dvh transition-[grid-template-columns] duration-200 ease-out lg:grid',
        sidebarCollapsed
          ? 'lg:grid-cols-[4.5rem_minmax(0,1fr)]'
          : 'lg:grid-cols-[16.25rem_minmax(0,1fr)]',
      )}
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
        aria-label="Workspace sidebar"
        className="relative z-30 hidden border-r backdrop-blur-xl lg:sticky lg:top-0 lg:block lg:h-dvh"
        style={{
          backgroundColor:
            'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 88%, transparent)',
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)',
        }}
      >
        <SidebarContent
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        />
        <button
          type="button"
          tabIndex={-1}
          aria-label="Toggle sidebar rail"
          onClick={() => setSidebarCollapsed((c) => !c)}
          className="group/rail absolute inset-y-0 -right-1.5 z-30 hidden w-3 cursor-ew-resize items-center justify-center bg-transparent lg:flex"
        >
          <span
            className="h-full w-[2px] opacity-0 transition-opacity duration-150 group-hover/rail:opacity-100"
            style={{ backgroundColor: 'var(--md-sys-color-primary)' }}
          />
        </button>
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
          className="sticky top-3 z-20 mx-4 mt-3 flex min-h-14 items-center justify-between gap-2.5 rounded-2xl border px-3 py-2 backdrop-blur-xl sm:mx-6 sm:px-4"
          style={{
            backgroundColor:
              'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 78%, transparent)',
            borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)',
          }}
        >
          <div className="flex min-w-0 flex-1 items-center gap-2">
            <Button
              ref={openBtnRef}
              variant="text"
              size="sm"
              className="shrink-0 lg:hidden"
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
                  className="h-9 max-w-[14rem] truncate rounded-xl border px-3 py-1.5 font-mono text-[11px] leading-5 whitespace-nowrap"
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
              className="m3-interactive hidden min-h-9 cursor-pointer items-center gap-2 rounded-xl px-2.5 py-1 text-xs sm:inline-flex md:px-3"
            >
              <md-ripple />
              <SearchIcon className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">Quick Jump</span>
              <kbd
                className="hidden rounded px-1.5 py-0.5 font-mono text-[10px] md:inline"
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

        <main id="main-content" tabIndex={-1} className="mx-auto flex w-full max-w-[92rem] min-w-0 flex-1 flex-col p-4 sm:p-6">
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
