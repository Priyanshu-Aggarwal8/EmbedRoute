import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { Link } from 'react-router';
import { routeQuery } from '@/api/client';
import type { RouteDecision } from '@/api/schemas';
import { GpuXRayStage } from '@/components/landing/GpuXRayStage';
import { ModelGeometryGlyph } from '@/components/landing/ModelGeometryGlyph';
import {
  LandingMenuOverlay,
  LandingNotchedFooter,
  LandingTopBar,
} from '@/components/landing/LandingChrome';
import { BeamButton, KineticMarquee } from '@/components/motion/MotionPrimitives';
import {
  AuroraContourCanvas,
  BlurText,
  CountUp,
  DecryptedText,
  MagicBentoCard,
  Magnet,
  ScrollRevealWords,
  TiltedCard,
} from '@/components/motion/ReactBits';
import {
  ArrowForwardIcon,
  ArrowOutwardIcon,
  BenchmarksIcon,
  HubIcon,
  LayersIcon,
  ModelsIcon,
  PlayIcon,
  SendIcon,
  VerifyIcon,
} from '@/components/ui/Icons';
import { Badge, M3CircularProgress, M3LinearProgress } from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { HEAD_TO_HEAD_T4 } from '@/data/verifiedBenchmarks';
import { formatMs } from '@/lib/utils';

const HERO_PROMPTS: readonly { readonly label: string; readonly query: string }[] = [
  { label: 'Shaders', query: 'Compile WGSL compute shaders with Naga for Metal' },
  { label: 'Billing', query: 'Update corporate billing credit card and invoice' },
  { label: 'Auth', query: 'Rotate expired API keys and OAuth2 secrets' },
];

const KERNEL_SPECS: readonly {
  readonly code: string;
  readonly title: string;
  readonly summary: string;
  readonly detail: string;
  readonly badge: string;
}[] = [
  {
    code: '01',
    title: 'Tiled WGSL Compute',
    summary: '16x16 shared-memory workgroup matrix multiplication & fused flash attention compiled via Naga.',
    detail: 'Zero CUDA dependencies: identical WGSL source targets Vulkan SPIR-V, Apple Metal MSL, and DX12 DXIL.',
    badge: 'SPIR-V / MSL / DX12',
  },
  {
    code: '02',
    title: 'Paged KV-Cache',
    summary: 'Block-allocated key/value cache blocks eliminate contiguous VRAM fragmentation during decode.',
    detail: 'Supports continuous micro-batching for decoder generation alongside single-pass bi-encoder embeddings.',
    badge: '16-tok Blocks',
  },
  {
    code: '03',
    title: 'Sub-Byte Weight Packing',
    summary: 'Pack SafeTensors & GGUF tensors down to INT4 (8x compression) with real-time CPU cosine verification.',
    detail: 'Select f32, f16, f16_hw native subgroups, i8, i4, or q4_k per loaded model directly from Models & Quant.',
    badge: 'UP TO 8x VRAM',
  },
  {
    code: '04',
    title: 'HNSW + Semantic LRU Cache',
    summary: 'Instant normalized cosine routing across utterance policies with sub-millisecond cache recall.',
    detail: 'Hot-reload route manifests without restarting the dual HTTP (:8080) and Tonic gRPC (:50051) server.',
    badge: 'SUB-MS ROUTING',
  },
];

export function LandingPage() {
  const {
    health,
    online,
    metrics,
    loadedModels,
    presets,
    activeModel,
    quant,
    apiKey,
    themeMode,
    setThemeMode,
    refreshAll,
    notify,
  } = useStudio();

  const [menuOpen, setMenuOpen] = useState(false);
  const [promptInput, setPromptInput] = useState(HERO_PROMPTS[0]!.query);
  const [routingBusy, setRoutingBusy] = useState(false);
  const [routeResult, setRouteResult] = useState<RouteDecision | null>(null);
  const [activeKernelIdx, setActiveKernelIdx] = useState(0);

  useEffect(() => {
    document.title = 'EmbedRoute | Hardware-Agnostic GPU Embeddings & Routing';
  }, []);

  const dispatchHeroRoute = async (textToRoute: string) => {
    const trimmed = textToRoute.trim();
    if (!trimmed) return;
    if (!online) {
      notify('err', 'Backend server is currently offline.');
      return;
    }
    setRoutingBusy(true);
    try {
      const res = await routeQuery({ input: trimmed, top_k: 3 }, apiKey || undefined);
      setRouteResult(res.data);
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Route dispatch failed');
    } finally {
      setRoutingBusy(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void dispatchHeroRoute(promptInput);
  };

  const hallItems = useMemo(() => {
    const loadedIds = new Set(loadedModels.map((m) => m.id));
    const list = presets.slice(0, 8).map((p) => {
      const isLoaded = loadedIds.has(p.id) || (p.id === 'bge-small' && loadedModels.some((m) => m.id.includes('bge-small')));
      return {
        id: p.id,
        arch: p.arch.toUpperCase(),
        status: isLoaded ? 'ACTIVE VRAM' : p.downloaded ? 'ON DISK' : 'HUB PRESET',
        active: isLoaded || p.downloaded,
        to: isLoaded ? '/pipeline' : '/hub',
      };
    });
    return list;
  }, [loadedModels, presets]);

  const adapterLabel = health?.adapter ?? 'Detecting GPU Adapter';
  const backendLabel = health?.backend ?? 'wgpu';
  const activeKernel = KERNEL_SPECS[activeKernelIdx] ?? KERNEL_SPECS[0]!;

  return (
    <div
      style={{
        backgroundColor: 'var(--md-sys-color-background)',
        color: 'var(--md-sys-color-on-background)',
      }}
      className="min-h-screen overflow-x-clip"
    >
      <LandingTopBar
        online={online}
        adapter={adapterLabel}
        themeMode={themeMode}
        onToggleTheme={() => setThemeMode(themeMode === 'dark' ? 'light' : 'dark')}
        onOpenMenu={() => setMenuOpen(true)}
      />

      <LandingMenuOverlay
        open={menuOpen}
        onClose={() => setMenuOpen(false)}
        themeMode={themeMode}
        onToggleTheme={() => setThemeMode(themeMode === 'dark' ? 'light' : 'dark')}
      />

      {/* BAND 1: FULL-BLEED INTERACTIVE HERO */}
      <section className="relative flex min-h-screen flex-col justify-center px-4 pt-28 pb-16 sm:px-8">
        <AuroraContourCanvas mode={themeMode} />

        <div className="relative z-1 w-full">
          <div className="mx-auto max-w-5xl text-center">
            <div
              style={{
                backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 80%, transparent)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
                color: 'var(--md-sys-color-primary)',
              }}
              className="mb-5 inline-flex items-center gap-2 rounded-full border px-4 py-1.5 font-mono text-[11px] font-semibold tracking-wider uppercase backdrop-blur-md"
            >
              <span
                className="status-sonar h-2 w-2 rounded-full"
                style={{ backgroundColor: 'var(--md-ext-success)' }}
              />
              <DecryptedText text={`WGSL ENGINE · ${backendLabel.toUpperCase()} · ZERO CUDA LOCK-IN`} />
            </div>

            <h1 className="text-4xl font-black tracking-[-0.04em] uppercase sm:text-6xl lg:text-7xl lg:leading-[0.98]">
              <BlurText text="ZERO CUDA." />{' '}
              <span
                className="font-editorial-serif font-normal italic lowercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                <BlurText text="pure compute." delayPerWordMs={75} />
              </span>
            </h1>

            <p
              className="mx-auto mt-5 max-w-2xl text-sm leading-relaxed sm:text-base"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Run quantized SafeTensors &amp; GGUF encoders, ColBERT MaxSim reranking, and sub-millisecond
              semantic routing across AMD, Apple Silicon, and NVIDIA GPUs from one Rust binary.
            </p>

            {/* Verified Tesla T4 head-to-head strip */}
            <div
              className="mx-auto mt-6 grid max-w-3xl grid-cols-1 gap-2 sm:grid-cols-3"
              aria-label="Verified Tesla T4 head-to-head results"
            >
              {[HEAD_TO_HEAD_T4[0]!, HEAD_TO_HEAD_T4[4]!, HEAD_TO_HEAD_T4[5]!].map((row) => (
                <div
                  key={row.id}
                  style={{
                    backgroundColor: row.isEmbedRoute
                      ? 'color-mix(in srgb, var(--md-sys-color-primary-container) 55%, transparent)'
                      : 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 78%, transparent)',
                    borderColor: row.isEmbedRoute
                      ? 'var(--md-sys-color-primary)'
                      : 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)',
                  }}
                  className="rounded-2xl border px-3.5 py-2.5 text-left backdrop-blur-md"
                >
                  <div className="flex items-center justify-between gap-2 font-mono text-[10px] font-bold uppercase">
                    <span>{row.backend}</span>
                    <span className="opacity-70">{row.coldStartS.toFixed(2)}s cold</span>
                  </div>
                  <div className="mt-1 font-mono text-base font-black tabular-nums">
                    {row.vecPerSec.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} vec/s
                  </div>
                  <div className="font-mono text-[10px] opacity-75">
                    p50 {row.p50Ms.toFixed(2)} ms · p99 {row.p99Ms.toFixed(2)} ms
                  </div>
                </div>
              ))}
            </div>

            {/* Manus-Inspired Interactive Live Routing Input Bar */}
            <form
              onSubmit={handleSubmit}
              style={{
                backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 88%, transparent)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 70%, transparent)',
              }}
              className="mx-auto mt-8 max-w-3xl rounded-3xl border p-2.5 shadow-2xl backdrop-blur-xl transition-colors focus-within:border-[var(--md-sys-color-primary)]"
            >
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                <input
                  type="text"
                  aria-label="Test live semantic routing query"
                  value={promptInput}
                  onChange={(e) => setPromptInput(e.target.value)}
                  placeholder="Enter a prompt to route live on your GPU..."
                  className="min-h-11 flex-1 bg-transparent px-4 font-mono text-xs focus:outline-none sm:text-sm"
                  style={{ color: 'var(--md-sys-color-on-surface)' }}
                />

                <Magnet strength={0.16} className="flex justify-center sm:block">
                  <BeamButton type="submit" disabled={!online || routingBusy}>
                    {routingBusy ? <M3CircularProgress /> : <SendIcon className="h-4 w-4" />}
                    <span>{routingBusy ? 'Routing...' : 'Route Live'}</span>
                  </BeamButton>
                </Magnet>
              </div>

              <div
                className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t px-3 pt-2.5 text-[11px]"
                style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 40%, transparent)' }}
              >
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="font-mono opacity-65">PRESETS:</span>
                  {HERO_PROMPTS.map((item) => (
                    <button
                      key={item.label}
                      type="button"
                      disabled={routingBusy || !online}
                      onClick={() => {
                        setPromptInput(item.query);
                        void dispatchHeroRoute(item.query);
                      }}
                      style={{
                        backgroundColor: 'var(--md-sys-color-surface-container-high)',
                        color: 'var(--md-sys-color-on-surface)',
                      }}
                      className="cursor-pointer rounded-full px-2.5 py-0.5 font-mono text-[10px] font-medium transition-opacity hover:opacity-80 disabled:opacity-45"
                    >
                      {item.label}
                    </button>
                  ))}
                </div>

                <Link
                  to="/pipeline"
                  className="inline-flex items-center gap-1 font-mono font-semibold hover:underline"
                  style={{ color: 'var(--md-sys-color-primary)' }}
                >
                  <span>Full Console</span>
                  <ArrowForwardIcon className="h-3.5 w-3.5" />
                </Link>
              </div>

              {routeResult && (
                <div
                  style={{
                    backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 45%, transparent)',
                  }}
                  className="mt-2.5 rounded-2xl border p-3.5 text-left"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge tone={routeResult.matched ? 'ok' : 'warn'}>
                        {routeResult.matched ? `MATCHED: ${routeResult.route}` : 'NO ROUTE MATCH'}
                      </Badge>
                      <Badge tone={routeResult.cache_hit ? 'info' : 'tertiary'}>
                        {routeResult.cache_hit ? 'SEMANTIC CACHE HIT' : 'GPU COMPUTE PASS'}
                      </Badge>
                    </div>
                    <span className="font-mono text-xs font-bold tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                      {(routeResult.score * 100).toFixed(1)}% · {formatMs(routeResult.latency_ms)}
                    </span>
                  </div>
                  <div className="mt-2.5">
                    <M3LinearProgress value={Math.min(1, Math.max(0, routeResult.score))} />
                  </div>
                </div>
              )}
            </form>
          </div>

          {/* Interactive Lando-Inspired X-Ray Compute Fabric */}
          <div id="xray" className="mt-10">
            <GpuXRayStage
              adapter={adapterLabel}
              backend={backendLabel}
              model={activeModel || health?.model || 'bge-small-en-v1.5'}
              precision={health?.precision ?? quant}
              activeRoute={routeResult?.route ?? null}
              online={online}
            />
          </div>
        </div>
      </section>

      {/* BAND 2: KINETIC MANIFESTO & SCROLL REVEAL STATEMENT */}
      <section
        style={{ backgroundColor: 'var(--md-sys-color-surface-container-low)' }}
        className="relative border-y py-20"
      >
        <div className="w-full px-4 sm:px-8">
          <KineticMarquee />

          <div className="mx-auto mt-14 max-w-4xl text-center">
            <ScrollRevealWords
              text="One portable Rust and WGSL binary compiling once through Naga to unleash sub-millisecond embeddings and semantic routing on every GPU."
              accentWords={['portable', 'sub-millisecond', 'every']}
              className="text-2xl font-bold tracking-tight sm:text-4xl lg:text-5xl"
            />
          </div>
        </div>
      </section>

      {/* BAND 3: SPLIT ARCHITECTURAL PORTAL WITH REACTBITS TILTED CARDS */}
      <section className="w-full px-4 py-24 sm:px-8">
        <div className="grid items-center gap-8 lg:grid-cols-2">
          <TiltedCard className="p-7 sm:p-9">
            <div className="flex items-center justify-between">
              <Badge tone="info">TRACK 01 // RUNTIME</Badge>
              <LayersIcon className="h-5 w-5" style={{ color: 'var(--md-sys-color-primary)' }} />
            </div>
            <h2 className="mt-5 text-3xl font-black tracking-tight uppercase sm:text-4xl">
              ON{' '}
              <span
                className="font-editorial-serif font-normal italic lowercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                silicon.
              </span>
            </h2>
            <p
              className="mt-3 text-sm leading-relaxed"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Trace input tokenization, OpenAI-compatible embeddings, cosine semantic routing,
              reranking, and causal or grounded output in one unified Pipeline Studio.
            </p>
            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Link
                to="/pipeline"
                style={{
                  backgroundColor: 'var(--md-sys-color-primary)',
                  color: 'var(--md-sys-color-on-primary)',
                }}
                className="inline-flex min-h-10 items-center gap-2 rounded-xl px-5 py-2 font-mono text-xs font-bold uppercase"
              >
                <PlayIcon className="h-4 w-4" />
                <span>Open Pipeline Studio</span>
              </Link>
              <Link
                to="/benchmarks"
                className="font-mono text-xs font-semibold hover:underline"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                Benchmarks →
              </Link>
            </div>
          </TiltedCard>

          <TiltedCard className="p-7 sm:p-9">
            <div className="flex items-center justify-between">
              <Badge tone="tertiary">TRACK 02 // WEIGHTS</Badge>
              <ModelsIcon className="h-5 w-5" style={{ color: 'var(--md-sys-color-primary)' }} />
            </div>
            <h2 className="mt-5 text-3xl font-black tracking-tight uppercase sm:text-4xl">
              ZERO{' '}
              <span
                className="font-editorial-serif font-normal italic lowercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                lock-in.
              </span>
            </h2>
            <p
              className="mt-3 text-sm leading-relaxed"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Load SafeTensors &amp; GGUF checkpoints, pack weights to f16/i8/i4 on Vulkan, Metal,
              or DX12, hot-reload semantic manifests, and monitor Prometheus telemetry live.
            </p>
            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Link
                to="/models"
                style={{
                  backgroundColor: 'var(--md-sys-color-secondary-container)',
                  color: 'var(--md-sys-color-on-secondary-container)',
                }}
                className="inline-flex min-h-10 items-center gap-2 rounded-xl px-5 py-2 font-mono text-xs font-bold uppercase"
              >
                <ModelsIcon className="h-4 w-4" />
                <span>Models &amp; Quant</span>
              </Link>
              <Link
                to="/vision"
                className="font-mono text-xs font-semibold hover:underline"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                Vision Lab →
              </Link>
            </div>
          </TiltedCard>
        </div>
      </section>

      {/* BAND 4: STAGGERED 4-COL CHAMFERED MODEL HALL (LANDO HELMETS GRID PATTERN) */}
      <section
        id="models"
        style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
        className="border-t py-24"
      >
        <div className="w-full px-4 sm:px-8">
          <div className="mb-14 flex flex-wrap items-end justify-between gap-4">
            <div>
              <div
                className="font-mono text-xs font-semibold tracking-widest uppercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                HALL OF CHECKPOINTS
              </div>
              <h2 className="mt-2 text-3xl font-black tracking-tight uppercase sm:text-5xl">
                SUPPORTED{' '}
                <span
                  className="font-editorial-serif font-normal italic lowercase"
                  style={{ color: 'var(--md-sys-color-primary)' }}
                >
                  architectures.
                </span>
              </h2>
            </div>

            <Link
              to="/hub"
              style={{
                borderColor: 'var(--md-sys-color-outline-variant)',
                color: 'var(--md-sys-color-on-surface)',
              }}
              className="inline-flex min-h-10 items-center gap-2 rounded-full border px-5 py-2 font-mono text-xs font-semibold uppercase"
            >
              <HubIcon className="h-4 w-4" />
              <span>Browse Model Hub</span>
              <ArrowOutwardIcon className="h-3.5 w-3.5" />
            </Link>
          </div>

          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {hallItems.map((item, idx) => (
              <Link
                key={item.id}
                to={item.to}
                className={`group block ${idx % 2 === 1 ? 'lg:mt-12' : ''}`}
              >
                <div
                  style={{
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                    borderColor: item.active
                      ? 'color-mix(in srgb, var(--md-sys-color-primary) 55%, transparent)'
                      : 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)',
                  }}
                  className="chamfer-tile relative flex min-h-64 flex-col justify-between border p-5 transition-transform duration-300 group-hover:-translate-y-1.5"
                >
                  <div className="flex items-center justify-between font-mono text-[10px]">
                    <span className="opacity-65">{item.arch}</span>
                    <span
                      style={{
                        color: item.active
                          ? 'var(--md-sys-color-primary)'
                          : 'var(--md-sys-color-on-surface-variant)',
                      }}
                      className="font-bold"
                    >
                      {item.status}
                    </span>
                  </div>

                  <div className="grid place-items-center transition-transform duration-300 group-hover:scale-105">
                    <ModelGeometryGlyph index={idx} active={item.active} />
                  </div>

                  <div className="pr-8">
                    <div className="truncate font-mono text-sm font-bold">{item.id}</div>
                    <div
                      className="mt-0.5 font-mono text-[11px]"
                      style={{ color: 'var(--md-sys-color-primary)' }}
                    >
                      Inspect Checkpoint →
                    </div>
                  </div>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* BAND 5: REACTBITS MAGIC BENTO ARCHITECTURE MATRIX + COUNTUP */}
      <section id="architecture" className="w-full px-4 py-24 sm:px-8">
        <div className="mb-10 grid gap-6 lg:grid-cols-12 lg:items-end">
          <div className="lg:col-span-7">
            <div
              className="font-mono text-xs font-semibold tracking-widest uppercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              MAGIC BENTO // ENGINE INTERNALS
            </div>
            <h2 className="mt-2 text-3xl font-black tracking-tight uppercase sm:text-5xl">
              ZERO MAGIC.{' '}
              <span
                className="font-editorial-serif font-normal italic lowercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                transparent kernels.
              </span>
            </h2>
          </div>

          <div className="grid grid-cols-3 gap-2 sm:gap-4 lg:col-span-5">
            <div className="border-l pl-2.5 sm:pl-4" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
              <div className="font-mono text-xl font-black sm:text-2xl" style={{ color: 'var(--md-sys-color-primary)' }}>
                <CountUp to={metrics.vectorsTotal} />
              </div>
              <div className="font-mono text-[10px] uppercase opacity-70">Vectors Run</div>
            </div>
            <div className="border-l pl-2.5 sm:pl-4" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
              <div className="font-mono text-xl font-black sm:text-2xl">
                <CountUp to={loadedModels.length} />
              </div>
              <div className="font-mono text-[10px] uppercase opacity-70">VRAM Loaded</div>
            </div>
            <div className="border-l pl-2.5 sm:pl-4" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
              <div className="font-mono text-xl font-black sm:text-2xl">
                <CountUp to={presets.length} />
              </div>
              <div className="font-mono text-[10px] uppercase opacity-70">Hub Presets</div>
            </div>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {KERNEL_SPECS.map((spec, idx) => {
            const selected = idx === activeKernelIdx;
            return (
              <MagicBentoCard
                key={spec.code}
                onClick={() => setActiveKernelIdx(idx)}
                className={selected ? 'ring-1 ring-[var(--md-sys-color-primary)]' : ''}
              >
                <div className="flex items-center justify-between font-mono text-[11px]">
                  <span style={{ color: 'var(--md-sys-color-primary)' }}>{spec.code}</span>
                  <Badge tone={selected ? 'ok' : 'neutral'}>{spec.badge}</Badge>
                </div>
                <h3 className="mt-4 text-base font-bold tracking-tight">{spec.title}</h3>
                <p
                  className="mt-2 text-xs leading-relaxed"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  {spec.summary}
                </p>
              </MagicBentoCard>
            );
          })}
        </div>

        <div
          style={{
            backgroundColor: 'var(--md-sys-color-surface-container-low)',
            borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
          }}
          className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-3xl border px-6 py-4"
        >
          <div className="flex items-center gap-3 text-xs">
            <LayersIcon className="h-5 w-5 shrink-0" style={{ color: 'var(--md-sys-color-primary)' }} />
            <div>
              <span className="font-mono font-bold">{activeKernel.title}: </span>
              <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                {activeKernel.detail}
              </span>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
            <Link to="/models" className="inline-flex items-center gap-1 hover:underline" style={{ color: 'var(--md-sys-color-primary)' }}>
              <ModelsIcon className="h-3.5 w-3.5" />
              <span>Quantization</span>
            </Link>
            <Link to="/benchmarks" className="inline-flex items-center gap-1 hover:underline" style={{ color: 'var(--md-sys-color-primary)' }}>
              <BenchmarksIcon className="h-3.5 w-3.5" />
              <span>Benchmarks</span>
            </Link>
            <Link to="/pipeline" className="inline-flex items-center gap-1 hover:underline" style={{ color: 'var(--md-sys-color-primary)' }}>
              <VerifyIcon className="h-3.5 w-3.5" />
              <span>Console</span>
            </Link>
          </div>
        </div>
      </section>

      {/* BAND 6: Z-LAYERED INSET NOTCHED FOOTER */}
      <LandingNotchedFooter
        adapter={adapterLabel}
        precision={health?.precision ?? quant}
      />
    </div>
  );
}
