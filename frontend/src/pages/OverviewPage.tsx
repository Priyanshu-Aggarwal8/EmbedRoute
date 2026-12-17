import { useEffect, useMemo, useRef, useState } from 'react';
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
  CompactSparklineChart,
  DualSplineAreaChart,
  type SplinePoint,
} from '@/components/dashboard/TelemetrySplineCharts';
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
  TiltedCard,
} from '@/components/motion/ReactBits';
import {
  ArrowForwardIcon,
  ArrowOutwardIcon,
  BenchmarksIcon,
  BoltIcon,
  CancelCircleIcon,
  CheckCircleIcon,
  ModelsIcon,
  MoreVertIcon,
  PlayIcon,
  PlaygroundIcon,
  RouterIcon,
  TrendingUpIcon,
  VerifyIcon,
} from '@/components/ui/Icons';
import {
  Badge,
  Button,
  Card,
  M3CircularProgress,
  M3LinearProgress,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMs } from '@/lib/utils';

type StepState = 'idle' | 'running' | 'done' | 'error';
type ChartViewMode = 'scaling' | 'live';
type TableViewMode = 'models' | 'ops';

interface PipelineStep {
  readonly id: number;
  readonly label: string;
  readonly status: StepState;
  readonly metric: string;
  readonly detail: string;
}

const INITIAL_STEPS: readonly PipelineStep[] = [
  { id: 1, label: 'Quantize & Load', status: 'idle', metric: '-', detail: 'Ready' },
  { id: 2, label: 'Verify Parity', status: 'idle', metric: '-', detail: 'Ready' },
  { id: 3, label: 'Batch Embeddings', status: 'idle', metric: '-', detail: 'Ready' },
  { id: 4, label: 'Route & Rerank', status: 'idle', metric: '-', detail: 'Ready' },
];

const QUICK_PROBES: readonly { readonly tag: string; readonly prompt: string }[] = [
  { tag: 'Shaders', prompt: 'Compile WGSL compute shaders for Metal' },
  { tag: 'Billing', prompt: 'Update corporate billing card and invoice' },
  { tag: 'Auth', prompt: 'Rotate expired API keys and OAuth2 secrets' },
];

const PRECISION_SCALING_SERIES: readonly SplinePoint[] = [
  {
    label: 'f32',
    primary: 100,
    secondary: 12.5,
    primaryText: '100% VRAM',
    secondaryText: '1.0x pack',
  },
  {
    label: 'f16',
    primary: 50,
    secondary: 25,
    primaryText: '50% VRAM',
    secondaryText: '2.0x pack',
  },
  {
    label: 'f16_hw',
    primary: 50,
    secondary: 50,
    primaryText: '50% VRAM',
    secondaryText: '2.0x ALU',
  },
  {
    label: 'i8',
    primary: 25,
    secondary: 72,
    primaryText: '25% VRAM',
    secondaryText: '4.0x pack',
  },
  {
    label: 'i4',
    primary: 12.5,
    secondary: 95,
    primaryText: '12.5% VRAM',
    secondaryText: '8.0x pack',
  },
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
  const [showPipeline, setShowPipeline] = useState(false);
  const [chartMode, setChartMode] = useState<ChartViewMode>('scaling');
  const [tableMode, setTableMode] = useState<TableViewMode>('models');
  const [routeCount, setRouteCount] = useState<number>(3);
  const [probeBusy, setProbeBusy] = useState(false);
  const [lastProbe, setLastProbe] = useState<RouteDecision | null>(null);
  const [probeHistory, setProbeHistory] = useState<readonly RouteDecision[]>([]);
  const pageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = pageRef.current;
    if (!root || prefersReducedMotion()) return;

    const scope: Scope = createScope({ root }).add(() => {
      animate('.er-dash-stagger', {
        opacity: [0, 1],
        translateY: [12, 0],
        duration: 480,
        delay: stagger(55),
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
        // fallback count retained when manifest endpoint unavailable
      });
    return () => {
      active = false;
    };
  }, [apiKey]);

  const patchStep = (id: number, patch: Partial<PipelineStep>) => {
    setSteps((prev) => prev.map((s) => (s.id === id ? { ...s, ...patch } : s)));
  };

  const runLiveProbe = async (prompt: string) => {
    if (!online || probeBusy) return;
    setProbeBusy(true);
    try {
      const res = await routeQuery({ input: prompt, top_k: 3 }, apiKey || undefined);
      setLastProbe(res.data);
      setProbeHistory((prev) => [...prev.slice(-7), res.data]);
      setChartMode('live');
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Route probe failed');
    } finally {
      setProbeBusy(false);
    }
  };

  const runFullPipeline = async () => {
    if (!selectedModelPath && !activeModel) {
      notify('err', 'Select or download a model checkpoint first.');
      return;
    }
    setShowPipeline(true);
    setRunningPipeline(true);
    setSteps(INITIAL_STEPS);

    let targetModel = activeModel;
    try {
      patchStep(1, { status: 'running', metric: '...', detail: `Loading (${quant})` });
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
        patchStep(2, { status: 'done', metric: 'skipped', detail: 'No disk path selected' });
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
      setProbeHistory((prev) => [...prev.slice(-6), r1.data, r2.data]);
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
      notify('ok', '4-step GPU verification pipeline completed');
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

  const downloadedPresets = presets.filter((p) => p.downloaded).length;
  const completedSteps = steps.filter((s) => s.status === 'done').length;
  const activeLoadedModel =
    loadedModels.find((m) => m.id === activeModel) ?? loadedModels[0] ?? null;
  const activeDim = activeLoadedModel?.dim ?? 384;
  const recentTasks = useMemo(() => tasks.slice(0, 10).reverse(), [tasks]);

  const liveSplineConfig = useMemo(() => {
    if (recentTasks.length < 2) {
      return null;
    }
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

  const latestTask = tasks[0] ?? null;
  const latencySparkValues = useMemo(() => {
    if (probeHistory.length >= 2) {
      return probeHistory.map((p) => Math.max(0.01, p.latency_ms));
    }
    if (recentTasks.length >= 2) {
      return recentTasks.map((t) => t.latency_ms);
    }
    return [94, 68, 72, 46, 51, 28];
  }, [probeHistory, recentTasks]);

  const scoreSparkValues = useMemo(() => {
    if (probeHistory.length >= 2) {
      return probeHistory.map((p) => p.score * 100);
    }
    return [62, 74, 71, 86, 82, 91];
  }, [probeHistory]);

  const unifiedCatalogRows = useMemo(() => {
    const loadedMap = new Map(loadedModels.map((m) => [m.id, m]));
    const rows: Array<{
      readonly id: string;
      readonly subtitle: string;
      readonly stateLabel: string;
      readonly stateTone: 'ok' | 'info' | 'neutral';
      readonly precisionFormat: string;
      readonly dimAdapter: string;
      readonly sizeLabel: string;
      readonly to: string;
    }> = loadedModels.map((m) => ({
      id: m.id,
      subtitle: `${m.arch} encoder`,
      stateLabel: m.is_default ? 'Active Default' : 'Loaded VRAM',
      stateTone: 'ok',
      precisionFormat: m.precision,
      dimAdapter: `${m.dim}d · ${health?.backend.toUpperCase() ?? 'WGPU'}`,
      sizeLabel: m.supports_chat ? 'Embed + Chat' : 'Embed / Route',
      to: '/playground',
    }));

    for (const disk of modelsOnDisk) {
      if (loadedMap.has(disk.name)) continue;
      rows.push({
        id: disk.name,
        subtitle: `${disk.format} checkpoint`,
        stateLabel: 'Ready on Disk',
        stateTone: 'info',
        precisionFormat: `${disk.format} · on disk`,
        dimAdapter: health ? health.adapter : 'Local storage',
        sizeLabel: `${disk.size_mb.toFixed(1)} MB`,
        to: '/models',
      });
    }

    for (const p of presets) {
      if (rows.some((r) => r.id === p.id)) continue;
      rows.push({
        id: p.id,
        subtitle: p.repo_id,
        stateLabel: p.downloaded ? 'Downloaded' : 'Hub Preset',
        stateTone: p.downloaded ? 'info' : 'neutral',
        precisionFormat: `${p.kind} · ${p.arch}`,
        dimAdapter: 'HuggingFace Hub',
        sizeLabel: `~${p.approx_mb} MB`,
        to: '/hub',
      });
    }

    return rows.slice(0, 6);
  }, [health, loadedModels, modelsOnDisk, presets]);

  const activeStepBarVisible = showPipeline || runningPipeline || completedSteps > 0;

  return (
    <div ref={pageRef} className="space-y-5">
      {/* Compact Studio Command Header */}
      <section className="er-dash-stagger flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0">
          <div className="mb-1.5 flex flex-wrap items-center gap-2 text-xs">
            <span
              className="inline-flex items-center gap-1.5 rounded-full border px-3 py-0.5 font-mono text-[10px] font-semibold tracking-widest uppercase"
              style={{
                backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 80%, transparent)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
                color: 'var(--md-sys-color-primary)',
              }}
            >
              <DecryptedText text="// WGSL COMPUTE · VULKAN / METAL / DX12" />
            </span>
            <span
              className="font-mono text-[11px]"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              ZERO CUDA LOCK-IN
            </span>
          </div>
          <h1 className="text-2xl font-black tracking-tight uppercase sm:text-3xl">
            <BlurText text="GPU EMBEDDINGS &" />{' '}
            <span
              className="font-editorial-serif font-normal italic lowercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              <BlurText text="routing." delayPerWordMs={75} />
            </span>
          </h1>
          <p
            className="mt-1 max-w-2xl text-xs sm:text-sm"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            Portable SafeTensors &amp; GGUF inference, Naga-compiled shaders, and sub-millisecond
            semantic routing across Vulkan, Metal, and DX12.
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2.5">
          <Magnet strength={0.16}>
            <BeamButton onClick={runFullPipeline} disabled={runningPipeline || !online}>
              {runningPipeline ? <M3CircularProgress /> : <PlayIcon className="h-4 w-4" />}
              <span>{runningPipeline ? 'Running Workflow...' : 'Run GPU Workflow'}</span>
            </BeamButton>
          </Magnet>

          <Button
            variant="outlined"
            size="md"
            disabled={!online || probeBusy}
            onClick={() => runLiveProbe(QUICK_PROBES[0]!.prompt)}
          >
            {probeBusy ? <M3CircularProgress /> : <RouterIcon className="h-4 w-4" />}
            <span>Probe /v1/route</span>
          </Button>

          <Link to="/hub">
            <Button variant="text" size="md">
              <span>Model Hub</span>
              <ArrowOutwardIcon className="h-4 w-4" />
            </Button>
          </Link>
        </div>
      </section>

      {/* Expandable 4-Step Verification Strip when triggered */}
      {activeStepBarVisible && (
        <Card
          variant="outlined"
          className="er-dash-stagger rounded-2xl p-4"
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold">
              <VerifyIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
              <span>End-to-End GPU Parity &amp; Routing Verification</span>
              <Badge tone={completedSteps === 4 ? 'ok' : 'info'}>{completedSteps}/4</Badge>
            </div>
            <button
              type="button"
              onClick={() => setShowPipeline(false)}
              className="cursor-pointer text-xs opacity-70 hover:opacity-100"
            >
              Collapse
            </button>
          </div>
          <M3LinearProgress
            value={runningPipeline ? undefined : completedSteps / 4}
            indeterminate={runningPipeline}
            className="mb-3"
          />
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {steps.map((s) => (
              <div
                key={s.id}
                style={{
                  backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  borderColor:
                    s.status === 'done'
                      ? 'var(--md-ext-success)'
                      : s.status === 'error'
                        ? 'var(--md-sys-color-error)'
                        : 'var(--md-sys-color-outline-variant)',
                }}
                className="rounded-xl border px-3 py-2.5"
              >
                <div className="flex items-center justify-between font-mono text-[10px] opacity-75">
                  <span>STEP {s.id}</span>
                  <span>{s.metric}</span>
                </div>
                <div className="mt-1 flex items-center gap-1.5 text-xs font-semibold">
                  {s.status === 'running' && <M3CircularProgress />}
                  {s.status === 'done' && (
                    <CheckCircleIcon className="h-3.5 w-3.5" style={{ color: 'var(--md-ext-success)' }} />
                  )}
                  {s.status === 'error' && (
                    <CancelCircleIcon className="h-3.5 w-3.5" style={{ color: 'var(--md-sys-color-error)' }} />
                  )}
                  <span>{s.label}</span>
                </div>
                <div className="mt-0.5 truncate font-mono text-[11px] opacity-75">{s.detail}</div>
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* Lando Kinetic Velocity Telemetry Ribbon */}
      <div className="er-dash-stagger">
        <KineticMarquee />
      </div>

      {/* Row 1: 4 MagicBento KPI Cards with CountUp & Chamfered Icon Badges */}
      <section aria-label="Engine metrics" className="er-dash-stagger grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          {
            title: 'Vectors Computed',
            numValue: metrics.vectorsTotal,
            decimals: 0,
            suffix: '',
            secondarySuffix: null as string | null,
            sub: `${metrics.batchesTotal} GPU micro-batches`,
            delta: 'WGSL',
            deltaTone: '#3B82F6',
            iconBg: 'rgba(59, 130, 246, 0.16)',
            iconColor: '#60A5FA',
            Icon: BoltIcon,
            to: '/playground',
            aria: 'Open Inference Playground',
          },
          {
            title: 'Route Dispatches',
            numValue: metrics.routerRequestsTotal,
            decimals: 0,
            suffix: '',
            secondarySuffix: null as string | null,
            sub: `${routeCount} semantic policies`,
            delta: 'HNSW',
            deltaTone: '#A78BFA',
            iconBg: 'rgba(139, 92, 246, 0.16)',
            iconColor: '#A78BFA',
            Icon: RouterIcon,
            to: '/router',
            aria: 'Open Semantic Router',
          },
          {
            title: 'Cache Hit Ratio',
            numValue: metrics.cacheHitRatio * 100,
            decimals: 1,
            suffix: '%',
            secondarySuffix: null as string | null,
            sub: 'Semantic LRU · 256',
            delta: metrics.cacheHitRatio > 0 ? 'Sub-ms' : 'Standby',
            deltaTone: '#34D399',
            iconBg: 'rgba(16, 185, 129, 0.16)',
            iconColor: '#34D399',
            Icon: VerifyIcon,
            to: '/activity',
            aria: 'Open Telemetry & API',
          },
          {
            title: 'VRAM Models',
            numValue: loadedModels.length,
            decimals: 0,
            suffix: '',
            secondarySuffix: ` / ${modelsOnDisk.length}`,
            sub: `${health?.precision ?? quant} · ${activeDim}d`,
            delta: health?.backend.toUpperCase() ?? 'WGPU',
            deltaTone: '#FBBF24',
            iconBg: 'rgba(245, 158, 11, 0.16)',
            iconColor: '#FBBF24',
            Icon: ModelsIcon,
            to: '/models',
            aria: 'Open Models & Quantization',
          },
        ].map(({ title, numValue, decimals, suffix, secondarySuffix, sub, delta, deltaTone, iconBg, iconColor, Icon, to, aria }) => (
          <MagicBentoCard key={title} className="p-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <span
                  style={{ backgroundColor: iconBg, color: iconColor }}
                  className="chamfer-corner-sm grid h-8 w-8 shrink-0 place-items-center rounded-lg"
                >
                  <Icon className="h-[18px] w-[18px]" />
                </span>
                <span
                  className="font-mono text-[11px] font-semibold tracking-wide uppercase"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  {title}
                </span>
              </div>
              <Link
                to={to}
                aria-label={aria}
                className="grid h-7 w-7 place-items-center rounded-lg opacity-65 transition-opacity hover:opacity-100"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                <MoreVertIcon className="h-4 w-4" />
              </Link>
            </div>

            <div className="mt-3 font-mono text-[28px] font-black tracking-tight tabular-nums">
              <CountUp to={numValue} decimals={decimals} suffix={suffix} />
              {secondarySuffix && (
                <span className="text-lg font-semibold opacity-55">{secondarySuffix}</span>
              )}
            </div>

            <div className="mt-2.5 flex items-center justify-between gap-2 text-xs">
              <span
                className="truncate"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                {sub}
              </span>
              <span
                style={{ color: deltaTone }}
                className="inline-flex shrink-0 items-center gap-1 font-mono text-[11px] font-semibold"
              >
                <span>{delta}</span>
                <TrendingUpIcon className="h-3.5 w-3.5" />
              </span>
            </div>
          </MagicBentoCard>
        ))}
      </section>

      {/* Row 2: 8-Col Smooth Area Spline Chart + 4-Col Stacked Sparklines */}
      <section className="er-dash-stagger grid gap-4 lg:grid-cols-12">
        <MagicBentoCard className="p-5 lg:col-span-8">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold tracking-tight">
                {activeChartMode === 'live'
                  ? 'Live GPU Inference Latency Trace'
                  : 'Quantization & VRAM Scaling Profile'}
              </h2>
              <div
                className="mt-1.5 flex flex-wrap items-center gap-4 text-xs"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: 'var(--md-sys-color-primary)' }}
                  />
                  <span>{activeChartMode === 'live' ? 'Request Latency' : 'VRAM Footprint %'}</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-amber-400" />
                  <span>{activeChartMode === 'live' ? 'Rolling Mean' : 'Compression Factor'}</span>
                </span>
              </div>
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
                className="cursor-pointer rounded-lg px-2.5 py-1 font-medium transition-colors"
              >
                VRAM Scaling
              </button>
              <button
                type="button"
                disabled={!liveSplineConfig}
                title={
                  liveSplineConfig
                    ? 'View live measured request latencies'
                    : 'Run at least 2 probes or workflow requests first'
                }
                onClick={() => setChartMode('live')}
                style={
                  activeChartMode === 'live'
                    ? {
                        backgroundColor: 'var(--md-sys-color-secondary-container)',
                        color: 'var(--md-sys-color-on-secondary-container)',
                      }
                    : { color: 'var(--md-sys-color-on-surface-variant)' }
                }
                className="cursor-pointer rounded-lg px-2.5 py-1 font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-45"
              >
                Live Ops ({recentTasks.length})
              </button>
            </div>
          </div>

          {activeChartMode === 'live' && liveSplineConfig ? (
            <DualSplineAreaChart
              data={liveSplineConfig.points}
              primaryLabel="Request"
              secondaryLabel="Mean"
              yTicks={liveSplineConfig.yTicks}
              maxValue={liveSplineConfig.maxValue}
              defaultFocusIndex={liveSplineConfig.points.length - 1}
              ariaLabel="Live GPU request latency trace"
            />
          ) : (
            <DualSplineAreaChart
              data={PRECISION_SCALING_SERIES}
              primaryLabel="Memory"
              secondaryLabel="Packing"
              yTicks={['100%', '75%', '50%', '25%', '0%']}
              maxValue={100}
              defaultFocusIndex={1}
              ariaLabel="Quantization VRAM footprint and packing efficiency curve"
            />
          )}
        </MagicBentoCard>

        <div className="flex flex-col gap-4 lg:col-span-4">
          {/* Top-Right Sparkline Card: Live Route Latency & Interactive Quick Probe */}
          <MagicBentoCard className="flex flex-1 flex-col justify-between p-4">
            <div className="flex items-center justify-between gap-2">
              <span
                className="font-mono text-[11px] font-semibold uppercase"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Live Route Dispatch
              </span>
              <span
                className="chamfer-corner-sm inline-flex items-center gap-1 rounded-md px-2.5 py-0.5 font-mono text-[10px] font-semibold"
                style={{
                  backgroundColor: 'rgba(59, 130, 246, 0.16)',
                  color: '#60A5FA',
                }}
              >
                {lastProbe
                  ? lastProbe.cache_hit
                    ? 'CACHE HIT'
                    : 'GPU PASS'
                  : latestTask
                    ? latestTask.kind.toUpperCase()
                    : 'READY'}
              </span>
            </div>

            <div className="mt-2 grid grid-cols-12 items-end gap-2">
              <div className="col-span-6 min-w-0">
                <div className="font-mono text-2xl font-bold tracking-tight tabular-nums">
                  {lastProbe
                    ? formatMs(lastProbe.latency_ms)
                    : latestTask
                      ? formatMs(latestTask.latency_ms)
                      : `${activeDim}d`}
                </div>
                <div
                  className="mt-1 truncate text-[11px]"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  {lastProbe
                    ? `Route: ${lastProbe.route}`
                    : activeLoadedModel?.id ?? 'Tap a prompt below'}
                </div>
              </div>
              <div className="col-span-6">
                <CompactSparklineChart
                  values={latencySparkValues}
                  badgeText={
                    lastProbe
                      ? `${lastProbe.latency_ms.toFixed(2)} ms`
                      : health?.precision ?? quant
                  }
                  accentHex="#3B82F6"
                  ariaLabel="Route latency sparkline"
                  className="h-[60px]"
                />
              </div>
            </div>

            <div
              className="mt-3 flex flex-wrap items-center gap-1.5 border-t pt-2.5"
              style={{
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
              }}
            >
              <span
                className="font-mono text-[10px] uppercase"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Probe:
              </span>
              {QUICK_PROBES.map((item) => (
                <button
                  key={item.tag}
                  type="button"
                  disabled={!online || probeBusy}
                  onClick={() => runLiveProbe(item.prompt)}
                  style={{
                    backgroundColor: 'var(--md-sys-color-surface-container-high)',
                    color: 'var(--md-sys-color-on-surface)',
                  }}
                  className="cursor-pointer rounded-md px-2 py-0.5 font-mono text-[10px] transition-opacity hover:opacity-85 disabled:opacity-40"
                >
                  {item.tag}
                </button>
              ))}
            </div>
          </MagicBentoCard>

          {/* Bottom-Right Sparkline Card: Semantic Match Score & Checkpoint Status */}
          <MagicBentoCard className="flex flex-1 flex-col justify-between p-4">
            <div className="flex items-center justify-between gap-2">
              <span
                className="font-mono text-[11px] font-semibold uppercase"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                {lastProbe ? 'Semantic Cosine Score' : 'Checkpoints Ready'}
              </span>
              <span
                className="chamfer-corner-sm inline-flex items-center gap-1 rounded-md px-2.5 py-0.5 font-mono text-[10px] font-semibold"
                style={{
                  backgroundColor: 'rgba(139, 92, 246, 0.16)',
                  color: '#A78BFA',
                }}
              >
                {lastProbe ? (lastProbe.matched ? 'MATCHED' : 'NO MATCH') : `${quant.toUpperCase()} · ${activeDim}d`}
              </span>
            </div>

            <div className="mt-2 grid grid-cols-12 items-end gap-2">
              <div className="col-span-6 min-w-0">
                <div className="font-mono text-2xl font-bold tracking-tight tabular-nums">
                  {lastProbe
                    ? `${(lastProbe.score * 100).toFixed(1)}%`
                    : `${downloadedPresets}/${presets.length}`}
                </div>
                <div
                  className="mt-1 truncate text-[11px]"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  {lastProbe ? lastProbe.route : 'Hub presets on disk'}
                </div>
              </div>
              <div className="col-span-6">
                <CompactSparklineChart
                  values={scoreSparkValues}
                  badgeText={
                    lastProbe ? `${lastProbe.score.toFixed(3)} cos` : `${modelsOnDisk.length} local`
                  }
                  accentHex="#8B5CF6"
                  ariaLabel="Semantic similarity sparkline"
                />
              </div>
            </div>
          </MagicBentoCard>
        </div>
      </section>

      {/* Row 3: Full-Width Performance & Model Matrix Table (Reference Bottom Card) */}
      <section className="er-dash-stagger">
        <MagicBentoCard className="p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold tracking-tight">
                All Model &amp; Engine Performance
              </h2>
              <p
                className="text-xs"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Live VRAM weights, downloaded SafeTensors/GGUF checkpoints, and recent GPU operations.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div
                className="inline-flex items-center gap-1 rounded-xl border p-1 text-xs"
                style={{
                  backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                  borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
                }}
              >
                <button
                  type="button"
                  onClick={() => setTableMode('models')}
                  style={
                    tableMode === 'models'
                      ? {
                          backgroundColor: 'var(--md-sys-color-secondary-container)',
                          color: 'var(--md-sys-color-on-secondary-container)',
                        }
                      : { color: 'var(--md-sys-color-on-surface-variant)' }
                  }
                  className="cursor-pointer rounded-lg px-2.5 py-1 font-medium transition-colors"
                >
                  Checkpoints ({unifiedCatalogRows.length})
                </button>
                <button
                  type="button"
                  onClick={() => setTableMode('ops')}
                  style={
                    tableMode === 'ops'
                      ? {
                          backgroundColor: 'var(--md-sys-color-secondary-container)',
                          color: 'var(--md-sys-color-on-secondary-container)',
                        }
                      : { color: 'var(--md-sys-color-on-surface-variant)' }
                  }
                  className="cursor-pointer rounded-lg px-2.5 py-1 font-medium transition-colors"
                >
                  Recent Ops ({tasks.length})
                </button>
              </div>

              <Link
                to="/benchmarks"
                className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium hover:underline"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                <span>Benchmarks</span>
                <ArrowOutwardIcon className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>

          {tableMode === 'models' ? (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead>
                  <tr
                    className="border-b font-mono text-[11px] uppercase"
                    style={{
                      borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
                      color: 'var(--md-sys-color-on-surface-variant)',
                    }}
                  >
                    <th scope="col" className="py-2.5 pr-4 font-medium">
                      Model / Checkpoint
                    </th>
                    <th scope="col" className="px-4 py-2.5 font-medium">
                      State
                    </th>
                    <th scope="col" className="px-4 py-2.5 font-medium">
                      Precision / Type
                    </th>
                    <th scope="col" className="px-4 py-2.5 font-medium">
                      Adapter / Source
                    </th>
                    <th scope="col" className="py-2.5 pl-4 text-right font-medium">
                      Capacity / Action
                    </th>
                  </tr>
                </thead>
                <tbody
                  className="divide-y"
                  style={{
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)',
                  }}
                >
                  {unifiedCatalogRows.map((row) => (
                    <tr
                      key={row.id}
                      className="transition-colors hover:bg-white/[0.02]"
                    >
                      <td className="py-3 pr-4">
                        <div className="font-mono font-semibold">{row.id}</div>
                        <div
                          className="text-[11px]"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          {row.subtitle}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <Badge tone={row.stateTone}>{row.stateLabel}</Badge>
                      </td>
                      <td className="px-4 py-3 font-mono">{row.precisionFormat}</td>
                      <td
                        className="px-4 py-3 font-mono"
                        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                      >
                        {row.dimAdapter}
                      </td>
                      <td className="py-3 pl-4 text-right">
                        <Link
                          to={row.to}
                          className="inline-flex items-center gap-1.5 font-mono text-xs font-medium hover:underline"
                          style={{ color: 'var(--md-sys-color-primary)' }}
                        >
                          <span>{row.sizeLabel}</span>
                          <ArrowForwardIcon className="h-3.5 w-3.5" />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : tasks.length === 0 ? (
            <div
              className="flex flex-col items-center justify-center rounded-xl border border-dashed py-8 text-center text-xs"
              style={{
                borderColor: 'var(--md-sys-color-outline-variant)',
                color: 'var(--md-sys-color-on-surface-variant)',
              }}
            >
              <p>No live GPU requests captured in this session yet.</p>
              <Button
                variant="tonal"
                size="sm"
                className="mt-3"
                disabled={!online || probeBusy}
                onClick={() => runLiveProbe(QUICK_PROBES[0]!.prompt)}
              >
                Dispatch Sample Route
              </Button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead>
                  <tr
                    className="border-b font-mono text-[11px] uppercase"
                    style={{
                      borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
                      color: 'var(--md-sys-color-on-surface-variant)',
                    }}
                  >
                    <th scope="col" className="py-2.5 pr-4 font-medium">
                      Seq / Status
                    </th>
                    <th scope="col" className="px-4 py-2.5 font-medium">
                      Endpoint
                    </th>
                    <th scope="col" className="px-4 py-2.5 font-medium">
                      Model &amp; Precision
                    </th>
                    <th scope="col" className="px-4 py-2.5 font-medium">
                      Summary
                    </th>
                    <th scope="col" className="py-2.5 pl-4 text-right font-medium">
                      Latency
                    </th>
                  </tr>
                </thead>
                <tbody
                  className="divide-y"
                  style={{
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)',
                  }}
                >
                  {tasks.slice(0, 6).map((t) => (
                    <tr key={t.seq} className="transition-colors hover:bg-white/[0.02]">
                      <td className="py-3 pr-4">
                        <div className="flex items-center gap-2">
                          <span className="font-mono opacity-65">#{t.seq}</span>
                          <Badge tone={t.status >= 200 && t.status < 300 ? 'ok' : 'err'}>
                            {t.status}
                          </Badge>
                        </div>
                      </td>
                      <td className="px-4 py-3 font-mono font-semibold">{t.kind}</td>
                      <td className="px-4 py-3 font-mono">
                        {t.model} ({t.precision})
                      </td>
                      <td
                        className="max-w-xs truncate px-4 py-3"
                        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                      >
                        {t.summary}
                      </td>
                      <td className="py-3 pl-4 text-right font-mono font-semibold tabular-nums">
                        {formatMs(t.latency_ms)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </MagicBentoCard>
      </section>

      {/* 3D Tilted Portal Cards (Lando Split Track Grammar) */}
      <section className="er-dash-stagger grid gap-4 sm:grid-cols-3">
        {[
          {
            code: '01 // LAB',
            to: '/playground',
            lead: 'INFERENCE',
            tail: 'playground.',
            desc: 'Batch embeddings, ColBERT MaxSim rerank & streaming SSE chat.',
            Icon: PlaygroundIcon,
          },
          {
            code: '02 // ROUTING',
            to: '/router',
            lead: 'SEMANTIC',
            tail: 'router.',
            desc: 'Hot-reload intent policies and inspect HNSW top-k scores.',
            Icon: RouterIcon,
          },
          {
            code: '03 // TELEMETRY',
            to: '/benchmarks',
            lead: 'HARDWARE',
            tail: 'benchmarks.',
            desc: 'Measure GPU vs CPU vec/s and cosine parity across batch sizes.',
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
      </section>
    </div>
  );
}
