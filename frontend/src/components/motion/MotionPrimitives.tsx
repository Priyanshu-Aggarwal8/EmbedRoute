import { useState, type ComponentProps, type ReactNode } from 'react';
import { createEmbeddings, routeQuery } from '@/api/client';
import type { EmbeddingsResponse, RouteDecision } from '@/api/schemas';
import {
  BoltIcon,
  CheckCircleIcon,
  DarkModeIcon,
  LightModeIcon,
  PlayIcon,
  RouterIcon,
} from '@/components/ui/Icons';
import { Badge, Button, M3CircularProgress, M3LinearProgress } from '@/components/ui/Primitives';
import type { ThemeMode } from '@/theme/m3Theme';
import { cn, formatMs } from '@/lib/utils';

export function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

export function SpotlightCard({
  children,
  className,
  elevated = false,
}: {
  readonly children: ReactNode;
  readonly className?: string;
  readonly elevated?: boolean;
}) {
  const handlePointerMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    if (prefersReducedMotion()) return;
    const rect = el.getBoundingClientRect();
    el.style.setProperty('--spot-x', `${e.clientX - rect.left}px`);
    el.style.setProperty('--spot-y', `${e.clientY - rect.top}px`);
  };

  return (
    <div
      onMouseMove={handlePointerMove}
      style={{
        backgroundColor: elevated
          ? 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 84%, transparent)'
          : 'color-mix(in srgb, var(--md-sys-color-surface-container) 80%, transparent)',
        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
        ['--md-elevation-level' as string]: elevated ? '1' : '0',
      }}
      className={cn(
        'spotlight-card relative rounded-3xl border p-5 backdrop-blur-md transition-transform duration-200',
        className,
      )}
    >
      {elevated && <md-elevation />}
      <div className="relative z-1">{children}</div>
    </div>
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
      className="m3-interactive relative inline-flex h-9 w-[124px] shrink-0 cursor-pointer items-center rounded-full border p-1 transition-all duration-300"
    >
      <md-ripple />
      <span
        aria-hidden="true"
        className={cn(
          'pointer-events-none absolute inset-y-0 flex items-center font-mono text-[10px] font-semibold tracking-tight transition-opacity duration-200',
          isLight ? 'left-3 text-white' : 'right-3 text-slate-200',
        )}
      >
        {isLight ? 'Teal Light' : 'Cobalt Dark'}
      </span>

      <span
        aria-hidden="true"
        style={{
          transform: isLight ? 'translateX(86px)' : 'translateX(0px)',
          transitionTimingFunction: 'cubic-bezier(0.34, 1.56, 0.64, 1)',
          backgroundColor: isLight ? '#FFFBEB' : '#B8C4FF',
          color: isLight ? '#B45309' : '#142778',
        }}
        className="relative z-1 grid h-7 w-7 place-items-center rounded-full shadow-md transition-transform duration-300"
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

type ShowcaseTab = 'route' | 'embed' | 'shaders';

const ROUTE_PRESETS = [
  'Compile WGSL compute shaders for Metal',
  'Update corporate billing card and invoice',
  'Rotate expired API keys and OAuth2 secrets',
] as const;

export function HeroShowcaseWindow({
  adapter,
  backend,
  model,
  precision,
  apiKey,
  onExecuted,
}: {
  readonly adapter: string;
  readonly backend: string;
  readonly model: string;
  readonly precision: string;
  readonly apiKey?: string;
  readonly onExecuted?: () => Promise<void>;
}) {
  const [tab, setTab] = useState<ShowcaseTab>('route');
  const [selectedPrompt, setSelectedPrompt] = useState<string>(ROUTE_PRESETS[0]);
  const [busy, setBusy] = useState(false);
  const [routeOut, setRouteOut] = useState<{ data: RouteDecision; ms: number } | null>(null);
  const [embedOut, setEmbedOut] = useState<{ data: EmbeddingsResponse; ms: number } | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const executeRoute = async (promptText: string) => {
    setSelectedPrompt(promptText);
    setBusy(true);
    setErrMsg(null);
    try {
      const res = await routeQuery({ input: promptText, top_k: 3 }, apiKey || undefined);
      setRouteOut({ data: res.data, ms: res.latencyMs });
      if (onExecuted) await onExecuted();
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : 'Route failed');
    } finally {
      setBusy(false);
    }
  };

  const executeEmbed = async () => {
    setBusy(true);
    setErrMsg(null);
    try {
      const res = await createEmbeddings(
        {
          model: model || undefined,
          input: ['Portable WGSL attention kernels across AMD, Apple, and NVIDIA'],
        },
        apiKey || undefined,
      );
      setEmbedOut({ data: res.data, ms: res.latencyMs });
      if (onExecuted) await onExecuted();
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : 'Embed failed');
    } finally {
      setBusy(false);
    }
  };

  const isVulkan = backend.toLowerCase() === 'gpu' || adapter.toLowerCase().includes('vulkan');

  return (
    <div
      style={{
        backgroundColor: 'var(--md-sys-color-surface-container-low)',
        borderColor: 'var(--md-sys-color-outline-variant)',
      }}
      className="relative overflow-hidden rounded-2xl border shadow-2xl"
    >
      <div
        className="h-px w-full"
        style={{
          background:
            'linear-gradient(90deg, transparent, var(--md-sys-color-primary), transparent)',
        }}
      />

      <div
        className="flex flex-wrap items-center justify-between gap-3 border-b px-4 py-3"
        style={{
          backgroundColor: 'var(--md-sys-color-surface-container)',
          borderColor: 'var(--md-sys-color-outline-variant)',
        }}
      >
        <div className="flex flex-wrap items-center gap-2">
          <div className="mr-2 hidden items-center gap-1.5 sm:flex" aria-hidden="true">
            <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
            <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
            <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
          </div>
          {(
            [
              { id: 'route', label: 'POST /v1/route' },
              { id: 'embed', label: 'POST /v1/embeddings' },
              { id: 'shaders', label: 'Naga WGSL Pipeline' },
            ] as const
          ).map((t) => {
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                style={
                  active
                    ? {
                        backgroundColor: 'var(--md-sys-color-secondary-container)',
                        color: 'var(--md-sys-color-on-secondary-container)',
                      }
                    : { color: 'var(--md-sys-color-on-surface-variant)' }
                }
                className="m3-interactive cursor-pointer rounded-lg px-3 py-1.5 font-mono text-xs font-medium transition-colors"
              >
                <md-ripple />
                {t.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <Badge tone="info">{model}</Badge>
          <Badge tone="tertiary">{precision}</Badge>
        </div>
      </div>

      {tab === 'route' && (
        <div
          className="grid divide-y lg:grid-cols-2 lg:divide-x lg:divide-y-0"
          style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
        >
          <div className="flex flex-col justify-between gap-4 p-5">
            <div>
              <div className="mb-2.5 flex items-center justify-between">
                <span
                  className="font-mono text-[11px] uppercase"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  Request Payload
                </span>
                <span className="font-mono text-[11px]" style={{ color: 'var(--md-sys-color-primary)' }}>
                  OpenAI + Router JSON
                </span>
              </div>
              <pre
                style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
                className="overflow-x-auto rounded-xl p-4 font-mono text-xs leading-relaxed"
              >
                {JSON.stringify(
                  {
                    input: selectedPrompt,
                    top_k: 3,
                  },
                  null,
                  2,
                )}
              </pre>

              <div className="mt-3 flex flex-wrap gap-1.5">
                {ROUTE_PRESETS.map((preset) => {
                  const chosen = selectedPrompt === preset;
                  return (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => void executeRoute(preset)}
                      style={
                        chosen
                          ? {
                              backgroundColor: 'var(--md-sys-color-primary-container)',
                              color: 'var(--md-sys-color-on-primary-container)',
                            }
                          : {
                              backgroundColor: 'var(--md-sys-color-surface-container-high)',
                              color: 'var(--md-sys-color-on-surface-variant)',
                            }
                      }
                      className="m3-interactive cursor-pointer rounded-full px-3 py-1 text-[11px] font-medium"
                    >
                      <md-ripple />
                      {preset}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex items-center justify-between gap-3 pt-1">
              <span className="font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Click any prompt or run live dispatch
              </span>
              <Button
                variant="primary"
                size="sm"
                disabled={busy}
                onClick={() => void executeRoute(selectedPrompt)}
              >
                {busy ? <M3CircularProgress /> : <BoltIcon className="h-3.5 w-3.5" />}
                <span>Send Request</span>
              </Button>
            </div>
          </div>

          <div
            className="flex flex-col justify-between gap-4 p-5"
            style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
          >
            <div>
              <div className="mb-2.5 flex items-center justify-between">
                <span
                  className="font-mono text-[11px] uppercase"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  Live GPU Decision
                </span>
                {routeOut ? (
                  <div className="flex items-center gap-1.5">
                    <Badge tone={routeOut.data.cache_hit ? 'tertiary' : 'ok'}>
                      {routeOut.data.cache_hit ? 'CACHE HIT' : 'GPU COMPUTED'}
                    </Badge>
                    <Badge>{formatMs(routeOut.data.latency_ms)}</Badge>
                  </div>
                ) : (
                  <Badge>200 OK Ready</Badge>
                )}
              </div>

              {errMsg ? (
                <div className="rounded-xl p-4 font-mono text-xs" style={{ color: 'var(--md-sys-color-error)' }}>
                  {errMsg}
                </div>
              ) : (
                <pre
                  style={{ backgroundColor: 'var(--md-sys-color-surface-container)' }}
                  className="overflow-x-auto rounded-xl p-4 font-mono text-xs leading-relaxed"
                >
                  {JSON.stringify(
                    routeOut?.data ?? {
                      matched: true,
                      route: 'gpu_compute',
                      score: 0.8973,
                      cache_hit: false,
                      latency_ms: 14.2,
                      top_k: [
                        { route: 'gpu_compute', score: 0.8973 },
                        { route: 'auth_security', score: 0.5208 },
                      ],
                    },
                    null,
                    2,
                  )}
                </pre>
              )}
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between font-mono text-[11px]">
                <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                  Top Route Confidence ({routeOut?.data.route ?? 'gpu_compute'})
                </span>
                <span className="tabular-nums">
                  {(routeOut?.data.score ?? 0.8973).toFixed(4)}
                </span>
              </div>
              <M3LinearProgress value={routeOut?.data.score ?? 0.8973} />
            </div>
          </div>
        </div>
      )}

      {tab === 'embed' && (
        <div
          className="grid divide-y lg:grid-cols-2 lg:divide-x lg:divide-y-0"
          style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
        >
          <div className="flex flex-col justify-between gap-4 p-5">
            <div>
              <div
                className="mb-2.5 font-mono text-[11px] uppercase"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                OpenAI-Compatible Request
              </div>
              <pre
                style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
                className="overflow-x-auto rounded-xl p-4 font-mono text-xs leading-relaxed"
              >
                {JSON.stringify(
                  {
                    model,
                    input: ['Portable WGSL attention kernels across AMD, Apple, and NVIDIA'],
                    encoding_format: 'float',
                  },
                  null,
                  2,
                )}
              </pre>
            </div>
            <div className="flex justify-end">
              <Button variant="primary" size="sm" disabled={busy} onClick={() => void executeEmbed()}>
                {busy ? <M3CircularProgress /> : <PlayIcon className="h-3.5 w-3.5" />}
                <span>Run GPU Embedding</span>
              </Button>
            </div>
          </div>

          <div
            className="p-5"
            style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
          >
            <div className="mb-2.5 flex items-center justify-between">
              <span
                className="font-mono text-[11px] uppercase"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Normalized L2 Vector Response
              </span>
              {embedOut && <Badge tone="ok">{formatMs(embedOut.ms)}</Badge>}
            </div>
            <pre
              style={{ backgroundColor: 'var(--md-sys-color-surface-container)' }}
              className="overflow-x-auto rounded-xl p-4 font-mono text-xs leading-relaxed"
            >
              {JSON.stringify(
                embedOut
                  ? {
                      model: embedOut.data.model,
                      usage: embedOut.data.usage,
                      dim: Array.isArray(embedOut.data.data[0]?.embedding)
                        ? embedOut.data.data[0].embedding.length
                        : 0,
                      vector_preview: Array.isArray(embedOut.data.data[0]?.embedding)
                        ? embedOut.data.data[0].embedding
                            .slice(0, 6)
                            .map((v) => Number(v.toFixed(5)))
                        : [],
                    }
                  : {
                      model,
                      usage: { prompt_tokens: 14, total_tokens: 14 },
                      dim: 384,
                      vector_preview: [0.04128, -0.02319, 0.08841, -0.01105, 0.05612, 0.00944],
                    },
                null,
                2,
              )}
            </pre>
          </div>
        </div>
      )}

      {tab === 'shaders' && (
        <div className="grid gap-4 p-5 md:grid-cols-4">
          {[
            {
              step: '01',
              title: 'WGSL Compute Kernels',
              detail: 'Tiled MatMul, FlashAttention-2 split-K, RoPE, SwiGLU, Paged KV',
              active: true,
            },
            {
              step: '02',
              title: 'Naga Validation Gate',
              detail: 'Verified compile-time & CI checks to SPIR-V, MSL, and HLSL',
              active: true,
            },
            {
              step: '03',
              title: 'Host Backend Dispatch',
              detail: `${adapter} (${backend.toUpperCase()})`,
              active: isVulkan,
            },
            {
              step: '04',
              title: 'CPU Differential Gate',
              detail: 'Verified within 1e-4 f32 & cosine >= 0.999',
              active: true,
            },
          ].map((stage) => (
            <div
              key={stage.step}
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                borderColor: stage.active
                  ? 'var(--md-sys-color-primary)'
                  : 'var(--md-sys-color-outline-variant)',
              }}
              className="rounded-xl border p-4"
            >
              <div className="flex items-center justify-between font-mono text-[11px]">
                <span style={{ color: 'var(--md-sys-color-primary)' }}>STAGE {stage.step}</span>
                <CheckCircleIcon
                  className="h-4 w-4"
                  style={{ color: 'var(--md-ext-success)' }}
                />
              </div>
              <div className="mt-2 flex items-center gap-1.5 text-sm font-semibold">
                <RouterIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
                <span>{stage.title}</span>
              </div>
              <p
                className="mt-1.5 text-xs leading-relaxed"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                {stage.detail}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
