import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { animate, createScope, stagger, type Scope } from 'animejs';
import { Link } from 'react-router';
import {
  createEmbeddings,
  fetchRoutesManifest,
  loadModel,
  rerankDocuments,
  routeQuery,
  verifyParity,
} from '@/api/client';
import { RouteManifestSchema, type RouteDecision } from '@/api/schemas';
import {
  DualSplineAreaChart,
  type SplinePoint,
} from '@/components/dashboard/TelemetrySplineCharts';
import { ModelGeometryGlyph } from '@/components/landing/ModelGeometryGlyph';
import {
  BeamButton,
  KineticMarquee,
  prefersReducedMotion,
} from '@/components/motion/MotionPrimitives';
import {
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
  CancelCircleIcon,
  CheckCircleIcon,
  LayersIcon,
  ModelsIcon,
  PlayIcon,
  SendIcon,
  VerifyIcon,
} from '@/components/ui/Icons';
import {
  Badge,
  Button,
  M3CircularProgress,
  M3LinearProgress,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMs } from '@/lib/utils';

type StepState = 'idle' | 'running' | 'done' | 'error';
type ProbeMode = 'route' | 'embed';
type ChartViewMode = 'scaling' | 'live';

interface PipelineStep {
  readonly id: number;
  readonly tag: string;
  readonly label: string;
  readonly status: StepState;
  readonly metric: string;
  readonly detail: string;
}

const INITIAL_STEPS: readonly PipelineStep[] = [
  { id: 1, tag: '01 // WEIGHTS', label: 'Quantize & Load', status: 'idle', metric: 'ready', detail: 'Pack SafeTensors / GGUF' },
  { id: 2, tag: '02 // PARITY', label: 'CPU-vs-GPU Check', status: 'idle', metric: 'ready', detail: 'Cosine sim >= 0.999' },
  { id: 3, tag: '03 // KERNELS', label: 'Batch Embeddings', status: 'idle', metric: 'ready', detail: 'WGSL parallel dispatch' },
  { id: 4, tag: '04 // ROUTING', label: 'Route & MaxSim', status: 'idle', metric: 'ready', detail: 'Semantic cache recall' },
];

const QUICK_PROBES: readonly { readonly tag: string; readonly prompt: string }[] = [
  { tag: 'Shaders', prompt: 'Compile WGSL compute shaders for Metal' },
  { tag: 'Billing', prompt: 'Update corporate billing card and invoice' },
  { tag: 'Auth', prompt: 'Rotate expired API keys and OAuth2 secrets' },
];

const PRECISION_SCALING_SERIES: readonly SplinePoint[] = [
  { label: 'f32', primary: 100, secondary: 12.5, primaryText: '100% VRAM', secondaryText: '1.0x pack' },
  { label: 'f16', primary: 50, secondary: 25, primaryText: '50% VRAM', secondaryText: '2.0x pack' },
  { label: 'f16_hw', primary: 50, secondary: 50, primaryText: '50% VRAM', secondaryText: '2.0x ALU' },
  { label: 'i8', primary: 25, secondary: 72, primaryText: '25% VRAM', secondaryText: '4.0x pack' },
  { label: 'i4', primary: 12.5, secondary: 95, primaryText: '12.5% VRAM', secondaryText: '8.0x pack' },
];

export function OverviewPage() {
  const {
    health,
    online,
    metrics,
    loadedModels,
    modelsOnDisk,
    presets,
    activeModel,
    selectedModelPath,
    modelAlias,
    quant,
    maxSeqLen,
    apiKey,
    tasks,
    refreshAll,
    setActiveModel,
    notify,
  } = useStudio();

  const [steps, setSteps] = useState<readonly PipelineStep[]>(INITIAL_STEPS);
  const [runningPipeline, setRunningPipeline] = useState(false);
  const [probeMode, setProbeMode] = useState<ProbeMode>('route');
  const [promptInput, setPromptInput] = useState(QUICK_PROBES[0]!.prompt);
  const [probeBusy, setProbeBusy] = useState(false);
  const [lastProbe, setLastProbe] = useState<RouteDecision | null>(null);
  const [embedPreview, setEmbedPreview] = useState<{
    readonly dim: number;
    readonly tokens: number;
    readonly latencyMs: number;
    readonly head: string;
  } | null>(null);
  const [chartMode, setChartMode] = useState<ChartViewMode>('scaling');
  const [routeCount, setRouteCount] = useState<number>(3);
  const pageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = pageRef.current;
    if (!root || prefersReducedMotion()) return;

    const scope: Scope = createScope({ root }).add(() => {
      animate('.er-lando-reveal', {
        opacity: [0, 1],
        translateY: [14, 0],
        duration: 500,
        delay: stagger(60),
        ease: 'out(4)',
      });
    });

    return () => scope.revert();
  }, []);

  useEffect(() => {
    let active = true;
    fetchRoutesManifest(apiKey || undefined)
      .then((raw) => {
        const parsed = RouteManifestSchema.safeParse(raw);
        if (active && parsed.success && parsed.data.routes.length > 0) {
          setRouteCount(parsed.data.routes.length);
        }
      })
      .catch(() => {
        // fallback route policy count retained
      });
    return () => {
      active = false;
    };
  }, [apiKey]);

  const patchStep = (id: number, patch: Partial<PipelineStep>) => {
    setSteps((prev) => prev.map((s) => (s.id === id ? { ...s, ...patch } : s)));
  };

  const dispatchCommand = async (textToRun: string, modeOverride?: ProbeMode) => {
    const clean = textToRun.trim();
    const targetMode = modeOverride ?? probeMode;
    if (!clean || !online || probeBusy) return;
    setProbeBusy(true);
    try {
      if (targetMode === 'route') {
        const res = await routeQuery({ input: clean, top_k: 3 }, apiKey || undefined);
        setLastProbe(res.data);
        setEmbedPreview(null);
      } else {
        const res = await createEmbeddings(
          { model: activeModel || undefined, input: [clean] },
          apiKey || undefined,
        );
        const firstVec = res.data.data[0]?.embedding;
        const vecArr = Array.isArray(firstVec) ? firstVec : [];
        setEmbedPreview({
          dim: vecArr.length,
          tokens: res.data.usage.total_tokens,
          latencyMs: res.latencyMs,
          head: vecArr.slice(0, 4).map((v) => v.toFixed(4)).join(', '),
        });
        setLastProbe(null);
      }
      setChartMode('live');
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Command dispatch failed');
    } finally {
      setProbeBusy(false);
    }
  };

  const handleFormSubmit = (e: FormEvent) => {
    e.preventDefault();
    void dispatchCommand(promptInput);
  };

  const runFullPipeline = async () => {
    if (!selectedModelPath && !activeModel) {
      notify('err', 'Select or download a model checkpoint first.');
      return;
    }
    setRunningPipeline(true);
    setSteps(INITIAL_STEPS);

    let targetModel = activeModel;
    try {
      patchStep(1, { status: 'running', metric: '...', detail: `Packing (${quant})` });
      if (selectedModelPath) {
        const alias = modelAlias.trim() || `studio-${quant}`;
        const loaded = await loadModel({
          id: alias,
          model_path: selectedModelPath,
          precision: quant,
          max_seq_len: maxSeqLen,
        });
        targetModel = loaded.data.id;
        setActiveModel(loaded.data.id);
        patchStep(1, {
          status: 'done',
          metric: formatMs(loaded.latencyMs),
          detail: `${loaded.data.id} (${loaded.data.precision})`,
        });
      } else {
        patchStep(1, { status: 'done', metric: 'active', detail: targetModel });
      }

      if (selectedModelPath) {
        patchStep(2, { status: 'running', metric: '...', detail: 'CPU vs GPU check' });
        const verify = await verifyParity({
          model_path: selectedModelPath,
          precision: quant,
          max_seq_len: maxSeqLen,
        });
        patchStep(2, {
          status: verify.data.passed ? 'done' : 'error',
          metric: `cos ${verify.data.cosine_similarity.toFixed(5)}`,
          detail: `diff ${verify.data.max_abs_diff.toExponential(2)}`,
        });
      } else {
        patchStep(2, { status: 'done', metric: 'skipped', detail: 'Active VRAM mode' });
      }

      patchStep(3, { status: 'running', metric: '...', detail: 'Embedding 3 inputs' });
      const emb = await createEmbeddings({
        model: targetModel || undefined,
        input: [
          'Compile WGSL compute shaders with Naga for Vulkan and Metal',
          'Write portable GPU kernels across Apple Silicon and NVIDIA',
          'Reset my account billing credit card and invoice',
        ],
      });
      const first = emb.data.data[0]?.embedding;
      const dim = Array.isArray(first) ? first.length : 0;
      patchStep(3, {
        status: 'done',
        metric: formatMs(emb.latencyMs),
        detail: `${emb.data.data.length} vecs (${dim}d)`,
      });

      patchStep(4, { status: 'running', metric: '...', detail: 'Routing & cache verify' });
      const r1 = await routeQuery({ input: 'Compile WGSL shaders for Metal', top_k: 3 });
      const r2 = await routeQuery({ input: 'Compile WGSL shaders for Metal', top_k: 3 });
      setLastProbe(r2.data);
      await rerankDocuments({
        model: targetModel || undefined,
        query: 'How does EmbedRoute avoid CUDA vendor lock-in?',
        documents: [
          'EmbedRoute compiles WGSL shaders with Naga to SPIR-V, Metal, and DX12.',
          'Weekly team grocery shopping notes.',
        ],
        top_n: 2,
      });
      patchStep(4, {
        status: 'done',
        metric: `${r1.data.latency_ms.toFixed(1)} -> ${r2.data.latency_ms.toFixed(2)} ms`,
        detail: `${r1.data.route} (hit=${String(r2.data.cache_hit)})`,
      });

      setChartMode('live');
      notify('ok', '4-step GPU verification track completed');
      await refreshAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Pipeline failed';
      setSteps((prev) =>
        prev.map((s) => (s.status === 'running' ? { ...s, status: 'error', detail: msg } : s)),
      );
      notify('err', msg);
    } finally {
      setRunningPipeline(false);
    }
  };

  const completedSteps = steps.filter((s) => s.status === 'done').length;
  const activeLoadedModel =
    loadedModels.find((m) => m.id === activeModel) ?? loadedModels[0] ?? null;
  const activeDim = activeLoadedModel?.dim ?? 384;
  const recentTasks = useMemo(() => tasks.slice(0, 10).reverse(), [tasks]);

  const liveSplineConfig = useMemo(() => {
    if (recentTasks.length < 2) return null;
    const maxLat = Math.max(...recentTasks.map((t) => t.latency_ms), 1);
    const scaleTop = Math.ceil(maxLat * 1.15);
    const avg =
      recentTasks.reduce((acc, t) => acc + t.latency_ms, 0) / Math.max(1, recentTasks.length);

    const points: SplinePoint[] = recentTasks.map((t, idx) => {
      const slice = recentTasks.slice(0, idx + 1);
      const rolling = slice.reduce((acc, item) => acc + item.latency_ms, 0) / slice.length;
      return {
        label: `#${t.seq}`,
        primary: t.latency_ms,
        secondary: rolling || avg,
        primaryText: formatMs(t.latency_ms),
        secondaryText: `${formatMs(rolling)} avg`,
      };
    });

    const ticks = [scaleTop, scaleTop * 0.75, scaleTop * 0.5, scaleTop * 0.25, 0].map((v) =>
      v >= 100 ? `${Math.round(v)}ms` : `${v.toFixed(0)}ms`,
    );

    return { points, maxValue: scaleTop, yTicks: ticks };
  }, [recentTasks]);

  const activeChartMode: ChartViewMode =
    chartMode === 'live' && liveSplineConfig ? 'live' : 'scaling';

  const checkpointBlades = useMemo(() => {
    const blades: Array<{
      readonly id: string;
      readonly meta: string;
      readonly status: string;
      readonly active: boolean;
      readonly to: string;
    }> = loadedModels.map((m) => ({
      id: m.id,
      meta: `${m.arch.toUpperCase()} · ${m.dim}D`,
      status: m.is_default ? 'ACTIVE DEFAULT' : 'LOADED VRAM',
      active: true,
      to: '/pipeline',
    }));

    for (const d of modelsOnDisk) {
      if (blades.some((b) => b.id === d.name)) continue;
      blades.push({
        id: d.name,
        meta: `${d.kind.toUpperCase()} · ${d.size_mb.toFixed(0)} MB`,
        status: 'READY ON DISK',
        active: true,
        to: d.kind === 'vision' ? '/vision' : '/models',
      });
    }

    for (const p of presets) {
      if (blades.some((b) => b.id === p.id)) continue;
      blades.push({
        id: p.id,
        meta: `${p.kind.toUpperCase()} · ~${p.approx_mb} MB`,
        status: p.downloaded ? 'DOWNLOADED' : 'HUB PRESET',
        active: p.downloaded,
        to: '/hub',
      });
    }

    return blades.slice(0, 4);
  }, [loadedModels, modelsOnDisk, presets]);

  return (
    <div ref={pageRef} className="space-y-8">
      {/* SECTION 1: LANDO x MANUS HARDWARE COMMAND STAGE */}
      <section
        style={{
          backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 84%, transparent)',
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
        }}
        className="er-lando-reveal relative overflow-hidden rounded-3xl border p-4 backdrop-blur-xl sm:p-8"
      >
        {/* Topographic Contour Lines Watermark SVG (Lando aesthetic) */}
        <svg
          aria-hidden="true"
          viewBox="0 0 1000 420"
          className="pointer-events-none absolute inset-0 h-full w-full opacity-20"
        >
          <path
            d="M -40 120 Q 220 40 480 140 T 1040 110"
            fill="none"
            stroke="var(--md-sys-color-primary)"
            strokeWidth="1.2"
          />
          <path
            d="M -40 240 Q 300 320 560 210 T 1040 260"
            fill="none"
            stroke="var(--md-sys-color-outline-variant)"
            strokeDasharray="6 6"
            strokeWidth="1"
          />
          <ellipse
            cx="780"
            cy="210"
            rx="190"
            ry="135"
            fill="none"
            stroke="var(--md-sys-color-primary)"
            strokeOpacity="0.45"
            strokeWidth="1"
          />
        </svg>

        <div className="relative z-1 grid gap-8 lg:grid-cols-12 lg:items-center">
          {/* Left 7 cols: Statement + Manus Live Execution Prompt */}
          <div className="min-w-0 lg:col-span-7">
            <div className="mb-3 flex flex-wrap items-center gap-2">
              <span
                className="chamfer-corner-sm inline-flex items-center gap-2 rounded-lg border px-3 py-1 font-mono text-[10px] font-bold tracking-widest uppercase"
                style={{
                  backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                  borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 45%, transparent)',
                  color: 'var(--md-sys-color-primary)',
                }}
              >
                <span
                  className="status-sonar h-1.5 w-1.5 rounded-full"
                  style={{
                    backgroundColor: online ? 'var(--md-ext-success)' : 'var(--md-sys-color-error)',
                  }}
                />
                <DecryptedText
                  text={`WGSL ENGINE · ${health?.backend.toUpperCase() ?? 'WGPU'} · ZERO CUDA`}
                />
              </span>
              <span className="font-mono text-[11px] opacity-65">
                {routeCount} ROUTE POLICIES ACTIVE
              </span>
            </div>

            <h1 className="text-3xl font-black tracking-tight uppercase sm:text-5xl sm:leading-[1.02]">
              <BlurText text="SILICON-AGNOSTIC" />{' '}
              <span
                className="font-editorial-serif font-normal italic lowercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                <BlurText text="gpu command." delayPerWordMs={75} />
              </span>
            </h1>

            <p
              className="mt-3 max-w-2xl text-xs leading-relaxed sm:text-sm"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Execute portable SafeTensors &amp; GGUF embeddings, verify CPU-vs-GPU numerical parity,
              and route prompts across Vulkan, Metal, and DX12 in one click.
            </p>

            {/* Manus-Inspired Interactive Command Dock */}
            <form
              onSubmit={handleFormSubmit}
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 65%, transparent)',
              }}
              className="mt-6 rounded-2xl border p-2.5 shadow-xl focus-within:border-[var(--md-sys-color-primary)]"
            >
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                <input
                  type="text"
                  aria-label="Execute live GPU route or embedding prompt"
                  value={promptInput}
                  onChange={(e) => setPromptInput(e.target.value)}
                  placeholder="Type a prompt to dispatch live on your GPU..."
                  className="min-h-10 flex-1 bg-transparent px-3 font-mono text-xs focus:outline-none"
                  style={{ color: 'var(--md-sys-color-on-surface)' }}
                />

                <div className="flex flex-wrap items-center gap-2">
                  <div
                    className="inline-flex rounded-xl border p-0.5 font-mono text-[10px]"
                    style={{
                      backgroundColor: 'var(--md-sys-color-surface-container)',
                      borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)',
                    }}
                  >
                    {(['route', 'embed'] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setProbeMode(m)}
                        style={
                          probeMode === m
                            ? {
                                backgroundColor: 'var(--md-sys-color-primary-container)',
                                color: 'var(--md-sys-color-on-primary-container)',
                              }
                            : { color: 'var(--md-sys-color-on-surface-variant)' }
                        }
                        className="cursor-pointer rounded-lg px-2.5 py-1 font-bold uppercase transition-colors"
                      >
                        {m}
                      </button>
                    ))}
                  </div>

                  <Magnet strength={0.14}>
                    <BeamButton type="submit" disabled={!online || probeBusy}>
                      {probeBusy ? <M3CircularProgress /> : <SendIcon className="h-3.5 w-3.5" />}
                      <span>{probeBusy ? 'Running...' : 'Dispatch'}</span>
                    </BeamButton>
                  </Magnet>
                </div>
              </div>

              <div
                className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t px-2 pt-2 text-[11px]"
                style={{
                  borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 40%, transparent)',
                }}
              >
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="font-mono text-[10px] opacity-60">PRESETS:</span>
                  {QUICK_PROBES.map((q) => (
                    <button
                      key={q.tag}
                      type="button"
                      disabled={!online || probeBusy}
                      onClick={() => {
                        setPromptInput(q.prompt);
                        void dispatchCommand(q.prompt);
                      }}
                      style={{
                        backgroundColor: 'var(--md-sys-color-surface-container-high)',
                        color: 'var(--md-sys-color-on-surface)',
                      }}
                      className="cursor-pointer rounded-lg px-2.5 py-0.5 font-mono text-[10px] font-semibold hover:opacity-85 disabled:opacity-40"
                    >
                      {q.tag}
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <Link
                    to="/pipeline"
                    className="inline-flex items-center gap-1 font-mono text-[11px] font-semibold hover:underline"
                    style={{ color: 'var(--md-sys-color-primary)' }}
                  >
                    <span>Pipeline Studio</span>
                    <ArrowOutwardIcon className="h-3.5 w-3.5" />
                  </Link>
                  <Link
                    to="/hub"
                    className="inline-flex items-center gap-1 font-mono text-[11px] font-semibold opacity-80 hover:underline"
                    style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                  >
                    <span>Model Hub</span>
                    <ArrowOutwardIcon className="h-3.5 w-3.5" />
                  </Link>
                </div>
              </div>

              {lastProbe && (
                <div
                  style={{
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 45%, transparent)',
                  }}
                  className="mt-2.5 rounded-xl border p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge tone={lastProbe.matched ? 'ok' : 'warn'} className="chamfer-corner-sm">
                        ROUTE: {lastProbe.route}
                      </Badge>
                      <Badge tone={lastProbe.cache_hit ? 'info' : 'tertiary'}>
                        {lastProbe.cache_hit ? 'CACHE HIT' : 'GPU PASS'}
                      </Badge>
                    </div>
                    <span
                      className="font-mono text-xs font-bold tabular-nums"
                      style={{ color: 'var(--md-sys-color-primary)' }}
                    >
                      {(lastProbe.score * 100).toFixed(1)}% · {formatMs(lastProbe.latency_ms)}
                    </span>
                  </div>
                  <M3LinearProgress
                    value={Math.min(1, Math.max(0, lastProbe.score))}
                    className="mt-2"
                  />
                </div>
              )}

              {embedPreview && (
                <div
                  style={{
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 45%, transparent)',
                  }}
                  className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border p-3 font-mono text-[11px]"
                >
                  <div className="flex min-w-0 flex-wrap items-center gap-2">
                    <Badge tone="ok" className="chamfer-corner-sm">
                      {embedPreview.dim}D L2 VECTOR
                    </Badge>
                    <span className="truncate opacity-80">[{embedPreview.head}, ...]</span>
                  </div>
                  <span style={{ color: 'var(--md-sys-color-primary)' }} className="font-bold">
                    {embedPreview.tokens} tok · {formatMs(embedPreview.latencyMs)}
                  </span>
                </div>
              )}
            </form>
          </div>

          {/* Right 5 cols: Signature Lando Corner-Chamfered Hardware Pod */}
          <div className="lg:col-span-5">
            <div
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 45%, var(--md-sys-color-outline-variant))',
              }}
              className="chamfer-tile relative rounded-3xl border p-5 shadow-2xl"
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className="font-mono text-[10px] font-bold tracking-widest uppercase"
                  style={{ color: 'var(--md-sys-color-primary)' }}
                >
                  NEXT DISPATCH // HARDWARE HUD
                </span>
                <Badge tone="ok" className="chamfer-corner-sm">
                  {health?.precision ?? quant}
                </Badge>
              </div>

              <div className="mt-4 flex items-center gap-4">
                <ModelGeometryGlyph index={0} active={online} sizeClass="h-16 w-16 shrink-0" />
                <div className="min-w-0">
                  <div className="truncate font-mono text-sm font-black">
                    {health?.adapter ?? 'Detecting Adapter'}
                  </div>
                  <div
                    className="mt-0.5 truncate font-mono text-xs"
                    style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                  >
                    {activeLoadedModel?.id ?? health?.model ?? 'bge-small-en-v1.5'} · {activeDim}d
                  </div>
                </div>
              </div>

              {/* 4 Hairline-Separated Monospace Counters */}
              <div
                className="mt-5 grid grid-cols-2 gap-3 border-y py-3.5"
                style={{
                  borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
                }}
              >
                <div>
                  <div className="font-mono text-[10px] uppercase opacity-65">Vectors Run</div>
                  <div className="font-mono text-xl font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                    <CountUp to={metrics.vectorsTotal} />
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[10px] uppercase opacity-65">Route Hits</div>
                  <div className="font-mono text-xl font-black tabular-nums">
                    <CountUp to={metrics.routerRequestsTotal} />
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[10px] uppercase opacity-65">Cache Recall</div>
                  <div className="font-mono text-xl font-black tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
                    <CountUp to={metrics.cacheHitRatio * 100} decimals={1} suffix="%" />
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[10px] uppercase opacity-65">VRAM Slots</div>
                  <div className="font-mono text-xl font-black tabular-nums">
                    <CountUp to={loadedModels.length} />/{modelsOnDisk.length}
                  </div>
                </div>
              </div>

              <div className="mt-4 pr-6">
                <Button
                  variant="primary"
                  className="w-full"
                  disabled={runningPipeline || !online}
                  onClick={runFullPipeline}
                >
                  {runningPipeline ? <M3CircularProgress /> : <PlayIcon className="h-4 w-4" />}
                  <span>
                    {runningPipeline ? 'Verifying Pipeline...' : 'Run 4-Step Verification'}
                  </span>
                </Button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 2: KINETIC VELOCITY RIBBON */}
      <div className="er-lando-reveal">
        <KineticMarquee />
      </div>

      {/* SECTION 3: STAGGERED 4-COL CHAMFERED PARITY TRACK (LANDO HALL PATTERN) */}
      <section className="er-lando-reveal space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div
              className="font-mono text-[11px] font-bold tracking-widest uppercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              ON SILICON // VERIFICATION TRACK
            </div>
            <h2 className="mt-1 text-2xl font-black tracking-tight uppercase sm:text-3xl">
              4-STAGE PARITY{' '}
              <span
                className="font-editorial-serif font-normal italic lowercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                pipeline.
              </span>
            </h2>
          </div>

          <div className="flex items-center gap-3">
            <Badge tone={completedSteps === 4 ? 'ok' : 'info'} className="chamfer-corner-sm">
              {completedSteps} / 4 VERIFIED
            </Badge>
            <Button
              size="sm"
              variant="outlined"
              disabled={runningPipeline || !online}
              onClick={runFullPipeline}
            >
              <VerifyIcon className="h-3.5 w-3.5" />
              <span>Verify All</span>
            </Button>
          </div>
        </div>

        <M3LinearProgress
          value={runningPipeline ? undefined : completedSteps / 4}
          indeterminate={runningPipeline}
        />

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {steps.map((s, idx) => {
            const isDone = s.status === 'done';
            const isErr = s.status === 'error';
            const isRun = s.status === 'running';
            return (
              <div
                key={s.id}
                className={idx % 2 === 1 ? 'lg:mt-7' : ''}
              >
                <MagicBentoCard
                  className={`chamfer-tile flex min-h-56 flex-col justify-between p-5 ${
                    isRun ? 'ring-1 ring-[var(--md-sys-color-primary)]' : ''
                  }`}
                >
                  <div className="flex items-center justify-between font-mono text-[10px]">
                    <span style={{ color: 'var(--md-sys-color-primary)' }} className="font-bold">
                      {s.tag}
                    </span>
                    <span className="flex items-center gap-1 font-bold uppercase tabular-nums">
                      {isRun && <M3CircularProgress />}
                      {isDone && (
                        <CheckCircleIcon
                          className="h-3.5 w-3.5"
                          style={{ color: 'var(--md-ext-success)' }}
                        />
                      )}
                      {isErr && (
                        <CancelCircleIcon
                          className="h-3.5 w-3.5"
                          style={{ color: 'var(--md-sys-color-error)' }}
                        />
                      )}
                      <span>{s.metric}</span>
                    </span>
                  </div>

                  <div className="grid place-items-center">
                    <ModelGeometryGlyph index={idx} active={isDone || isRun} sizeClass="h-16 w-16" />
                  </div>

                  <div className="pr-7">
                    <div className="text-sm font-black tracking-tight uppercase">{s.label}</div>
                    <div
                      className="mt-0.5 truncate font-mono text-[11px]"
                      style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                    >
                      {s.detail}
                    </div>
                  </div>
                </MagicBentoCard>
              </div>
            );
          })}
        </div>
      </section>

      {/* SECTION 4: MIRRORED SPLIT — LIVE SPLINE TELEMETRY & RESIDENT CHECKPOINTS HALL */}
      <section className="er-lando-reveal grid gap-6 lg:grid-cols-12">
        <MagicBentoCard className="p-5 lg:col-span-6">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
            <div>
              <div
                className="font-mono text-[10px] font-bold tracking-widest uppercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                LIVE SIGNAL // GPU SCALING
              </div>
              <h2 className="mt-0.5 text-lg font-black tracking-tight uppercase">
                {activeChartMode === 'live' ? 'Request Latency' : 'VRAM Quantization'}{' '}
                <span
                  className="font-editorial-serif font-normal italic lowercase"
                  style={{ color: 'var(--md-sys-color-primary)' }}
                >
                  curve.
                </span>
              </h2>
            </div>

            <div
              className="inline-flex items-center gap-1 rounded-xl border p-1 text-xs"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
              }}
            >
              <button
                type="button"
                onClick={() => setChartMode('scaling')}
                style={
                  activeChartMode === 'scaling'
                    ? {
                        backgroundColor: 'var(--md-sys-color-secondary-container)',
                        color: 'var(--md-sys-color-on-secondary-container)',
                      }
                    : { color: 'var(--md-sys-color-on-surface-variant)' }
                }
                className="cursor-pointer rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold"
              >
                Scaling
              </button>
              <button
                type="button"
                disabled={!liveSplineConfig}
                onClick={() => setChartMode('live')}
                style={
                  activeChartMode === 'live'
                    ? {
                        backgroundColor: 'var(--md-sys-color-secondary-container)',
                        color: 'var(--md-sys-color-on-secondary-container)',
                      }
                    : { color: 'var(--md-sys-color-on-surface-variant)' }
                }
                className="cursor-pointer rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold disabled:cursor-not-allowed disabled:opacity-40"
              >
                Live ({recentTasks.length})
              </button>
            </div>
          </div>

          {activeChartMode === 'live' && liveSplineConfig ? (
            <DualSplineAreaChart
              data={liveSplineConfig.points}
              primaryLabel="Latency"
              secondaryLabel="Mean"
              yTicks={liveSplineConfig.yTicks}
              maxValue={liveSplineConfig.maxValue}
              defaultFocusIndex={liveSplineConfig.points.length - 1}
              ariaLabel="Live GPU inference request latency trace"
            />
          ) : (
            <DualSplineAreaChart
              data={PRECISION_SCALING_SERIES}
              primaryLabel="Memory"
              secondaryLabel="Packing"
              yTicks={['100%', '75%', '50%', '25%', '0%']}
              maxValue={100}
              defaultFocusIndex={1}
              ariaLabel="Precision scaling curve across f32, f16, f16_hw, i8, and i4"
            />
          )}
        </MagicBentoCard>

        <MagicBentoCard className="flex flex-col justify-between p-5 lg:col-span-6">
          <div>
            <div className="mb-4 flex items-center justify-between gap-2">
              <div>
                <div
                  className="font-mono text-[10px] font-bold tracking-widest uppercase"
                  style={{ color: 'var(--md-sys-color-primary)' }}
                >
                  CHECKPOINT ROSTER
                </div>
                <h2 className="mt-0.5 text-lg font-black tracking-tight uppercase">
                  RESIDENT{' '}
                  <span
                    className="font-editorial-serif font-normal italic lowercase"
                    style={{ color: 'var(--md-sys-color-primary)' }}
                  >
                    weights.
                  </span>
                </h2>
              </div>
              <Link
                to="/models"
                className="font-mono text-xs font-semibold hover:underline"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                Registry →
              </Link>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              {checkpointBlades.map((blade, idx) => (
                <Link key={blade.id} to={blade.to} className="group block">
                  <div
                    style={{
                      backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                      borderColor: blade.active
                        ? 'color-mix(in srgb, var(--md-sys-color-primary) 45%, transparent)'
                        : 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)',
                    }}
                    className="chamfer-tile flex min-h-32 flex-col justify-between rounded-2xl border p-3.5 transition-transform duration-200 group-hover:-translate-y-0.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="font-mono text-[10px] font-bold"
                        style={{
                          color: blade.active
                            ? 'var(--md-sys-color-primary)'
                            : 'var(--md-sys-color-on-surface-variant)',
                        }}
                      >
                        {blade.status}
                      </span>
                      <ModelGeometryGlyph index={idx} active={blade.active} sizeClass="h-8 w-8" />
                    </div>
                    <div className="pr-5">
                      <div className="truncate font-mono text-xs font-bold">{blade.id}</div>
                      <div
                        className="font-mono text-[10px]"
                        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                      >
                        {blade.meta}
                      </div>
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          </div>

          <div
            className="mt-4 flex items-center justify-between border-t pt-3 font-mono text-[11px]"
            style={{
              borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
              color: 'var(--md-sys-color-on-surface-variant)',
            }}
          >
            <span>{tasks.length} session operations logged</span>
            <Link to="/activity" className="font-semibold hover:underline" style={{ color: 'var(--md-sys-color-primary)' }}>
              Full Audit Stream →
            </Link>
          </div>
        </MagicBentoCard>
      </section>

      {/* SECTION 5: MANIFESTO REVEAL + 3D TILTED WORKSPACE PORTALS */}
      <section className="er-lando-reveal space-y-6">
        <div
          style={{
            backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 70%, transparent)',
            borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
          }}
          className="rounded-3xl border px-6 py-7 text-center"
        >
          <ScrollRevealWords
            text="Transparent WGSL compute kernels delivering deterministic embeddings and zero-lock-in routing."
            accentWords={['deterministic', 'zero-lock-in']}
            className="mx-auto max-w-3xl text-lg font-bold tracking-tight sm:text-2xl"
          />
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {[
            {
              code: '01 // PIPELINE',
              to: '/pipeline',
              lead: 'PIPELINE',
              tail: 'studio.',
              desc: 'Single-screen input, GPU embeddings, routing, model dispatch & generation.',
              Icon: LayersIcon,
            },
            {
              code: '02 // WEIGHTS',
              to: '/models',
              lead: 'MODELS &',
              tail: 'quantize.',
              desc: 'Load SafeTensors/GGUF models, pack f16/i8/i4 weights, and verify parity.',
              Icon: ModelsIcon,
            },
            {
              code: '03 // TELEMETRY',
              to: '/benchmarks',
              lead: 'HARDWARE',
              tail: 'benchmarks.',
              desc: 'Live Task Manager-style GPU monitor, benchmarks, and verified baseline graphs.',
              Icon: BenchmarksIcon,
            },
          ].map(({ code, to, lead, tail, desc, Icon }) => (
            <Link key={to} to={to} className="group block">
              <TiltedCard className="flex h-full flex-col justify-between p-5" maxTilt={6}>
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className="chamfer-corner-sm rounded-md px-2 py-0.5 font-mono text-[10px] font-bold"
                      style={{
                        backgroundColor: 'var(--md-sys-color-primary-container)',
                        color: 'var(--md-sys-color-on-primary-container)',
                      }}
                    >
                      {code}
                    </span>
                    <Icon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
                  </div>
                  <div className="mt-3 text-lg font-black tracking-tight uppercase">
                    {lead}{' '}
                    <span
                      className="font-editorial-serif font-normal italic lowercase"
                      style={{ color: 'var(--md-sys-color-primary)' }}
                    >
                      {tail}
                    </span>
                  </div>
                  <p
                    className="mt-1.5 text-xs leading-relaxed"
                    style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                  >
                    {desc}
                  </p>
                </div>
                <div
                  className="mt-4 inline-flex items-center gap-1 font-mono text-[11px] font-semibold"
                  style={{ color: 'var(--md-sys-color-primary)' }}
                >
                  <span>Open Module</span>
                  <ArrowForwardIcon className="h-3.5 w-3.5 transition-transform group-hover:translate-x-1" />
                </div>
              </TiltedCard>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
