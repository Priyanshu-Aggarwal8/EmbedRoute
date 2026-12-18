import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { Link } from 'react-router';
import {
  createEmbeddings,
  fetchRoutesManifest,
  reloadRoutesManifest,
  rerankDocuments,
  routeQuery,
  streamChatCompletion,
} from '@/api/client';
import { RouteManifestSchema, type LoadedModel, type RouteDecision } from '@/api/schemas';
import { CountUp, DecryptedText, MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import {
  BoltIcon,
  CloseIcon,
  CopyIcon,
  DownloadIcon,
  LayersIcon,
  PlayIcon,
  RefreshIcon,
  SendIcon,
  TuneIcon,
} from '@/components/ui/Icons';
import {
  Badge,
  Button,
  M3CircularProgress,
  M3LinearProgress,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMs } from '@/lib/utils';

type StageState = 'idle' | 'active' | 'done' | 'cache' | 'error';
type InspectorTab = 'trace' | 'vector' | 'candidates' | 'json';

interface RoutePolicyRule {
  readonly route: string;
  readonly targetModelId: string;
  readonly systemDirective: string;
  readonly knowledgeDocs: readonly string[];
}

interface RerankRankedDoc {
  readonly index: number;
  readonly relevanceScore: number;
  readonly text: string;
}

interface PipelineTrace {
  readonly id: string;
  readonly prompt: string;
  readonly tokenCount: number;
  readonly embeddingModel: string;
  readonly embeddingDim: number;
  readonly embeddingVector: readonly number[];
  readonly embedLatencyMs: number;
  readonly decision: RouteDecision;
  readonly routeLatencyMs: number;
  readonly appliedPolicy: RoutePolicyRule;
  readonly dispatchedModel: LoadedModel | null;
  readonly rankedDocs: readonly RerankRankedDoc[];
  readonly rerankModel: string;
  readonly rerankLatencyMs: number;
  readonly outputMode: 'causal_chat' | 'grounded_retrieval' | 'no_generator';
  readonly outputText: string;
  readonly generateLatencyMs: number;
  readonly computeTotalMs: number;
}

const STORAGE_KEY = 'er-pipeline-policies-v1';

const SCENARIO_PRESETS: readonly { readonly tag: string; readonly prompt: string }[] = [
  { tag: 'GPU Shaders', prompt: 'How do I debug wgpu storage buffer alignment in WGSL?' },
  { tag: 'Billing', prompt: 'Cancel my subscription and download my latest invoice' },
  { tag: 'Auth & 2FA', prompt: 'Rotate expired API keys and enable two-factor authentication' },
  { tag: 'Open-Domain (Fallback)', prompt: 'Who is Alan Turing?' },
];

const DEFAULT_KNOWLEDGE_BY_ROUTE: Readonly<Record<string, { directive: string; docs: readonly string[] }>> = {
  gpu_compute: {
    directive: 'You are a GPU systems engineer specializing in WebGPU/WGSL shaders, Naga compilation, and memory alignment.',
    docs: [
      'WGSL storage buffers require 16-byte struct alignment for vec4/mat4 bindings across Vulkan, Metal, and DX12 backends.',
      'EmbedRoute compiles WGSL shaders with Naga to SPIR-V, MSL, and HLSL and verifies GPU outputs against CPU f32 references within 1e-4 tolerance.',
      'Use uniform or read-only storage buffers with tiled 16x16 shared workgroup memory to maximize matrix multiplication bandwidth.',
    ],
  },
  billing: {
    directive: 'You are a concise SaaS billing specialist handling subscriptions, invoices, refunds, and corporate card updates.',
    docs: [
      'Invoices and PDF payment receipts are downloadable directly from Organization Settings > Billing History.',
      'Cancelling a paid tier keeps workspace access active until the end of the current billing cycle; prorated refunds apply within 14 days.',
      'Corporate cards and billing contacts can be updated in Billing > Payment Methods without interrupting live API keys.',
    ],
  },
  auth_security: {
    directive: 'You are a security engineer advising on API bearer token rotation, OAuth2 scopes, and hardware 2FA enforcement.',
    docs: [
      'Rotate EmbedRoute bearer tokens via server configuration or secret manager and revoke compromised keys immediately.',
      'Enable TOTP or WebAuthn two-factor authentication in Security Policies before issuing production OAuth2 client secrets.',
      'Audit all authenticated /v1/* HTTP and gRPC requests via x-request-id headers and Prometheus /metrics telemetry.',
    ],
  },
  general: {
    directive: 'You are a concise assistant operating behind EmbedRoute semantic routing.',
    docs: [
      'EmbedRoute unifies hardware-agnostic wgpu embeddings, exact/semantic caching, reranking, and causal decoding inside one Rust binary.',
      'Queries below route cosine thresholds fall back to the general policy handler so downstream large models are only invoked when needed.',
      'Attach domain knowledge chunks per route or bind a causal chat model (SmolLM2 / Qwen2.5) for open-ended generative answers.',
    ],
  },
};

function buildDefaultPolicyRule(
  routeName: string,
  loadedModels: readonly LoadedModel[],
  fallbackModelId: string,
): RoutePolicyRule {
  const preset = DEFAULT_KNOWLEDGE_BY_ROUTE[routeName] ?? {
    directive: `You are the ${routeName} domain handler for EmbedRoute.`,
    docs: [
      `Primary operational runbook for route '${routeName}'.`,
      'Escalate ambiguous edge cases with matched cosine confidence and request ID.',
    ],
  };
  const chatModel = loadedModels.find((m) => m.supports_chat);
  const targetModelId =
    routeName === 'general' && chatModel
      ? chatModel.id
      : (chatModel?.id ?? loadedModels[0]?.id ?? fallbackModelId);
  return {
    route: routeName,
    targetModelId,
    systemDirective: preset.directive,
    knowledgeDocs: preset.docs,
  };
}

function l2Norm(vec: readonly number[]): number {
  let sum = 0;
  for (const v of vec) sum += v * v;
  return Math.sqrt(sum);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function VectorOscilloscope({
  vector,
  height = 44,
}: {
  readonly vector: readonly number[];
  readonly height?: number;
}) {
  const dims = vector.slice(0, 64);
  if (dims.length === 0) return null;
  const maxAbs = Math.max(0.05, ...dims.map((v) => Math.abs(v)));
  const mid = height / 2;
  const barW = 100 / dims.length;

  return (
    <svg
      viewBox={`0 0 100 ${height}`}
      preserveAspectRatio="none"
      className="w-full overflow-visible"
      style={{ height }}
      aria-label="Embedding vector dimension activation waveform"
    >
      <line
        x1="0"
        y1={mid}
        x2="100"
        y2={mid}
        stroke="var(--md-sys-color-outline-variant)"
        strokeOpacity="0.45"
        strokeWidth="0.25"
      />
      {dims.map((val, idx) => {
        const amp = Math.max(1.2, (Math.abs(val) / maxAbs) * (mid - 2));
        const y = val >= 0 ? mid - amp : mid;
        const x = idx * barW + barW * 0.22;
        return (
          <rect
            key={idx}
            x={x}
            y={y}
            width={Math.max(0.35, barW * 0.56)}
            height={amp}
            rx={0.18}
            fill={val >= 0 ? 'var(--md-sys-color-primary)' : 'var(--md-sys-color-tertiary)'}
            fillOpacity={val >= 0 ? 0.45 + 0.55 * (Math.abs(val) / maxAbs) : 0.3 + 0.35 * (Math.abs(val) / maxAbs)}
          >
            <title>{`dim[${idx}] = ${val.toFixed(6)}`}</title>
          </rect>
        );
      })}
    </svg>
  );
}

export function PipelinePage() {
  const {
    health,
    online,
    activeModel,
    loadedModels,
    presets,
    apiKey,
    refreshAll,
    triggerDownload,
    notify,
  } = useStudio();

  const [prompt, setPrompt] = useState('');
  const [animateSteps, setAnimateSteps] = useState(false);
  const [showInspector, setShowInspector] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('trace');
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<'policy' | 'manifest'>('policy');

  const [routeNames, setRouteNames] = useState<string[]>([
    'gpu_compute',
    'billing',
    'auth_security',
    'general',
  ]);
  const [routeThresholds, setRouteThresholds] = useState<Record<string, number>>({
    gpu_compute: 0.65,
    billing: 0.65,
    auth_security: 0.65,
  });
  const [manifestText, setManifestText] = useState('');
  const [manifestSaving, setManifestSaving] = useState(false);

  const [policies, setPolicies] = useState<Record<string, RoutePolicyRule>>(() => {
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved) return JSON.parse(saved) as Record<string, RoutePolicyRule>;
    } catch {
      // ignore storage errors
    }
    return {};
  });

  const [running, setRunning] = useState(false);
  const [activePromptText, setActivePromptText] = useState('');
  const [streamedOutput, setStreamedOutput] = useState('');
  const [stageStates, setStageStates] = useState<readonly StageState[]>([
    'idle',
    'idle',
    'idle',
    'idle',
    'idle',
  ]);
  const [stageTimings, setStageTimings] = useState<readonly (number | null)[]>([
    null,
    null,
    null,
    null,
    null,
  ]);

  const [traces, setTraces] = useState<readonly PipelineTrace[]>([]);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);

  const feedEndRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  const chatPreset = useMemo(
    () => presets.find((p) => p.id === 'smollm2') ?? presets.find((p) => p.kind === 'chat') ?? null,
    [presets],
  );

  const loadManifest = useCallback(async () => {
    try {
      const raw = await fetchRoutesManifest(apiKey || undefined);
      setManifestText(JSON.stringify(raw, null, 2));
      const parsed = RouteManifestSchema.safeParse(raw);
      if (!parsed.success) return;
      const names = parsed.data.routes.map((r) => r.name);
      const fb = parsed.data.fallback_route ?? 'general';
      if (!names.includes(fb)) names.push(fb);
      const thresholds: Record<string, number> = {};
      for (const r of parsed.data.routes) {
        thresholds[r.name] = r.threshold ?? 0.65;
      }
      setRouteNames(names);
      setRouteThresholds(thresholds);
    } catch {
      // retain default manifest state
    }
  }, [apiKey]);

  useEffect(() => {
    void loadManifest();
  }, [loadManifest]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDrawerOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [drawerOpen]);

  const effectivePolicies = useMemo(() => {
    const fallbackId = activeModel || loadedModels[0]?.id || health?.model || 'bge-small-en-v1.5';
    const next: Record<string, RoutePolicyRule> = {};
    for (const name of routeNames) {
      const existing = policies[name];
      const targetStillValid =
        existing && loadedModels.some((m) => m.id === existing.targetModelId);
      const base = buildDefaultPolicyRule(name, loadedModels, fallbackId);
      next[name] = existing
        ? {
            ...existing,
            targetModelId: targetStillValid ? existing.targetModelId : base.targetModelId,
          }
        : base;
    }
    return next;
  }, [routeNames, policies, loadedModels, activeModel, health?.model]);

  const updatePolicy = (routeName: string, patch: Partial<RoutePolicyRule>) => {
    const current = effectivePolicies[routeName];
    if (!current) return;
    const updated = { ...policies, [routeName]: { ...current, ...patch } };
    setPolicies(updated);
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    } catch {
      // ignore storage quota
    }
  };

  const resetPolicies = () => {
    setPolicies({});
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
    notify('info', 'Reset route-to-model policies to defaults');
  };

  const handleHotReloadManifest = async () => {
    setManifestSaving(true);
    try {
      const parsed = JSON.parse(manifestText);
      const res = await reloadRoutesManifest(parsed, apiKey || undefined);
      await loadManifest();
      await refreshAll();
      notify('ok', `Hot-reloaded ${res.utterances} utterances (gpu=${String(res.gpu_scorer)})`);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Invalid route manifest');
    } finally {
      setManifestSaving(false);
    }
  };

  const setStage = (idx: number, state: StageState, ms?: number | null) => {
    setStageStates((prev) => prev.map((s, i) => (i === idx ? state : s)));
    if (ms !== undefined) {
      setStageTimings((prev) => prev.map((t, i) => (i === idx ? ms : t)));
    }
  };

  const executePipeline = async (rawPrompt?: string, clearInput = false) => {
    const queryText = (rawPrompt ?? prompt).trim();
    if (!queryText || !online || running) return;
    if (clearInput) setPrompt('');

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    const traceDelay = animateSteps ? 180 : 0;

    setRunning(true);
    setActivePromptText(queryText);
    setStreamedOutput('');
    setSelectedTraceId(null);
    setStageStates(['active', 'idle', 'idle', 'idle', 'idle']);
    setStageTimings([null, null, null, null, null]);

    window.setTimeout(() => feedEndRef.current?.scrollIntoView({ behavior: 'smooth' }), 40);

    const embedModel = activeModel || loadedModels[0]?.id || health?.model || 'default';

    try {
      // Stage 1: Input Tokenization
      if (traceDelay) await sleep(traceDelay);
      setStage(0, 'done', 0.1);

      // Stage 2: GPU Embedding Generation (/v1/embeddings)
      setStage(1, 'active');
      const embRes = await createEmbeddings(
        { model: embedModel === 'default' ? undefined : embedModel, input: [queryText] },
        apiKey || undefined,
      );
      const firstVec = embRes.data.data[0]?.embedding;
      const vecArr = Array.isArray(firstVec) ? firstVec : [];
      const tokenCount = embRes.data.usage.total_tokens;
      setStage(1, 'done', embRes.latencyMs);
      if (traceDelay) await sleep(traceDelay);

      // Stage 3: Semantic Cache & Cosine Routing (/v1/route)
      setStage(2, 'active');
      const routeRes = await routeQuery(
        { input: queryText, top_k: Math.max(3, routeNames.length) },
        apiKey || undefined,
      );
      const decision = routeRes.data;
      setStage(2, decision.cache_hit ? 'cache' : 'done', decision.latency_ms);
      if (traceDelay) await sleep(traceDelay);

      // Stage 4: Route-to-Model Binding & Knowledge Reranking (/v1/rerank)
      setStage(3, 'active');
      const policy =
        effectivePolicies[decision.route] ??
        buildDefaultPolicyRule(decision.route, loadedModels, embedModel);
      const dispatchedModel =
        loadedModels.find((m) => m.id === policy.targetModelId) ?? loadedModels[0] ?? null;
      const candidateDocs = policy.knowledgeDocs.filter((d) => d.trim().length > 0);
      const rerankDocs = candidateDocs.length > 0 ? [...candidateDocs] : [queryText];

      const rerankModelArg =
        dispatchedModel && !dispatchedModel.supports_chat
          ? dispatchedModel.id
          : (embedModel === 'default' ? undefined : embedModel);

      const rerankRes = await rerankDocuments(
        {
          model: rerankModelArg,
          query: queryText,
          documents: rerankDocs,
          top_n: rerankDocs.length,
          return_documents: true,
          strategy: 'auto',
        },
        apiKey || undefined,
      );
      const rankedDocs: RerankRankedDoc[] = rerankRes.data.results.map((r) => ({
        index: r.index,
        relevanceScore: r.relevance_score,
        text: r.document?.text ?? rerankDocs[r.index] ?? '',
      }));
      setStage(3, 'done', rerankRes.latencyMs);
      if (traceDelay) await sleep(traceDelay);

      // Stage 5: Final Output Generation (Model-Agnostic Route Gate vs Causal LLM)
      setStage(4, 'active');
      const topDoc = rankedDocs[0];
      let outputText = '';
      let generateLatencyMs = 0;
      let outputMode: PipelineTrace['outputMode'] = 'no_generator';

      if (dispatchedModel?.supports_chat) {
        outputMode = 'causal_chat';
        const sysContent = decision.matched && topDoc
          ? `${policy.systemDirective}\n\nMatched Route: ${decision.route} (${(decision.score * 100).toFixed(1)}%).\nUse the retrieved context below when relevant:\n${rankedDocs
              .slice(0, 2)
              .map((d, i) => `[Context ${i + 1} (score=${d.relevanceScore.toFixed(3)})] ${d.text}`)
              .join('\n')}`
          : policy.systemDirective;
        const genRes = await streamChatCompletion(
          {
            model: dispatchedModel.id,
            messages: [
              { role: 'system', content: sysContent },
              { role: 'user', content: queryText },
            ],
            max_tokens: 180,
            temperature: 0.2,
            stream: true,
          },
          {
            apiKey: apiKey || undefined,
            signal: ctrl.signal,
            onToken: (delta) => {
              setStreamedOutput((prev) => prev + delta);
            },
          },
        );
        outputText = genRes.content;
        generateLatencyMs = genRes.latencyMs;
      } else if (decision.matched && topDoc) {
        const genT0 = performance.now();
        outputMode = 'grounded_retrieval';
        outputText = topDoc.text;
        setStreamedOutput(outputText);
        generateLatencyMs = performance.now() - genT0;
      } else {
        const genT0 = performance.now();
        outputMode = 'no_generator';
        const topScorePct = topDoc ? (topDoc.relevanceScore * 100).toFixed(1) : '0.0';
        outputText =
          `No semantic route matched (fell back to '${decision.route}' at ${(decision.score * 100).toFixed(1)}% cosine; top SOP rerank ${topScorePct}%). ` +
          `Active model '${dispatchedModel?.id ?? embedModel}' is an encoder-only model — load a causal model (SmolLM2 or Qwen2.5) to answer open-domain prompts.`;
        setStreamedOutput(outputText);
        generateLatencyMs = performance.now() - genT0;
      }

      setStage(4, 'done', generateLatencyMs);
      const computeTotalMs =
        embRes.latencyMs + decision.latency_ms + rerankRes.latencyMs + generateLatencyMs;

      const traceItem: PipelineTrace = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        prompt: queryText,
        tokenCount,
        embeddingModel: embRes.data.model,
        embeddingDim: vecArr.length,
        embeddingVector: vecArr,
        embedLatencyMs: embRes.latencyMs,
        decision,
        routeLatencyMs: decision.latency_ms,
        appliedPolicy: policy,
        dispatchedModel,
        rankedDocs,
        rerankModel: rerankRes.data.model,
        rerankLatencyMs: rerankRes.latencyMs,
        outputMode,
        outputText,
        generateLatencyMs,
        computeTotalMs,
      };

      setTraces((prev) => [...prev, traceItem]);
      setSelectedTraceId(traceItem.id);
      window.setTimeout(() => feedEndRef.current?.scrollIntoView({ behavior: 'smooth' }), 40);
      await refreshAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Pipeline execution failed';
      setStageStates((prev) => prev.map((s) => (s === 'active' ? 'error' : s)));
      notify('err', msg);
    } finally {
      setRunning(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void executePipeline(undefined, true);
  };

  const handleComposerKeyDown = (e: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      void executePipeline(undefined, true);
    }
  };

  const inspectedTrace = useMemo(() => {
    if (selectedTraceId) {
      return traces.find((t) => t.id === selectedTraceId) ?? traces[traces.length - 1] ?? null;
    }
    return traces[traces.length - 1] ?? null;
  }, [selectedTraceId, traces]);

  const buildTraceJson = (item: PipelineTrace) => ({
    input: item.prompt,
    tokens: item.tokenCount,
    embedding: {
      model: item.embeddingModel,
      dim: item.embeddingDim,
      l2_norm: Number(l2Norm(item.embeddingVector).toFixed(5)),
      head: item.embeddingVector.slice(0, 6).map((v) => Number(v.toFixed(5))),
    },
    routing: item.decision,
    dispatch: {
      route: item.appliedPolicy.route,
      selected_model: item.dispatchedModel?.id ?? item.embeddingModel,
      arch: item.dispatchedModel?.arch ?? health?.arch,
      precision: item.dispatchedModel?.precision ?? health?.precision,
      top_context_score: item.rankedDocs[0]?.relevanceScore ?? null,
      output_mode: item.outputMode,
    },
    latency_ms: {
      embed: Number(item.embedLatencyMs.toFixed(2)),
      route: Number(item.routeLatencyMs.toFixed(2)),
      rerank: Number(item.rerankLatencyMs.toFixed(2)),
      generate: Number(item.generateLatencyMs.toFixed(2)),
      compute_total: Number(item.computeTotalMs.toFixed(2)),
    },
  });

  const copyTraceJson = async (item: PipelineTrace) => {
    await navigator.clipboard.writeText(JSON.stringify(buildTraceJson(item), null, 2));
    notify('ok', 'Copied structured trace JSON');
  };

  const pipelineSteps = useMemo(() => {
    const t = running ? null : inspectedTrace;
    return [
      {
        idx: 0,
        tab: 'trace' as InspectorTab,
        label: '01 Input',
        meta: t ? `${t.tokenCount} tok` : running ? 'parsing' : 'ready',
      },
      {
        idx: 1,
        tab: 'vector' as InspectorTab,
        label: '02 Embed',
        meta: stageTimings[1] !== null ? formatMs(stageTimings[1]!) : t ? formatMs(t.embedLatencyMs) : 'ready',
      },
      {
        idx: 2,
        tab: 'trace' as InspectorTab,
        label: '03 Route',
        meta: t
          ? t.decision.cache_hit
            ? `${t.decision.route} · HIT`
            : `${t.decision.route}`
          : 'ready',
      },
      {
        idx: 3,
        tab: 'candidates' as InspectorTab,
        label: '04 Dispatch',
        meta: stageTimings[3] !== null ? formatMs(stageTimings[3]!) : t ? formatMs(t.rerankLatencyMs) : 'ready',
      },
      {
        idx: 4,
        tab: 'trace' as InspectorTab,
        label: '05 Output',
        meta: t ? formatMs(t.computeTotalMs) : 'ready',
      },
    ];
  }, [running, inspectedTrace, stageTimings]);

  const dividerColor = 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)';
  const subtleSurface = 'var(--md-sys-color-surface-container-lowest)';
  const waterfallTotal = inspectedTrace ? Math.max(0.01, inspectedTrace.computeTotalMs) : 1;

  return (
    <div className="flex flex-col gap-4 lg:h-[calc(100dvh-9.5rem)] lg:min-h-[560px]">
      {/* SYNCED STUDIO HEADER STRIP (LANDO x MANUS TYPOGRAPHY WITHOUT VERTICAL BLOAT) */}
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div
            className="inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold tracking-widest uppercase"
            style={{
              backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 80%, transparent)',
              borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
              color: 'var(--md-sys-color-primary)',
            }}
          >
            <DecryptedText text="// PIPELINE STUDIO" />
          </div>
          <h1 className="text-xl font-black tracking-tight uppercase sm:text-2xl">
            EXECUTION{' '}
            <span
              className="font-editorial-serif font-normal italic lowercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              workbench.
            </span>
          </h1>
          <Badge className="chamfer-corner-sm hidden sm:inline-flex">
            {activeModel || health?.model || 'bge-small-en-v1.5'} · {health?.precision ?? 'f16_packed'}
          </Badge>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            variant={animateSteps ? 'primary' : 'outlined'}
            onClick={() => setAnimateSteps((v) => !v)}
          >
            <span>{animateSteps ? 'Step Trace: On' : 'Step Trace: Instant'}</span>
          </Button>
          <Button
            size="sm"
            variant="tonal"
            onClick={() => {
              setDrawerTab('policy');
              setDrawerOpen(true);
            }}
          >
            <TuneIcon className="h-3.5 w-3.5" />
            <span>Policies &amp; Manifest</span>
          </Button>
          <Button
            size="sm"
            variant="outlined"
            onClick={() => setShowInspector((v) => !v)}
          >
            <span>{showInspector ? 'Hide Trace' : 'Show Trace'}</span>
          </Button>
          {traces.length > 0 && (
            <Button
              size="sm"
              variant="outlined"
              onClick={() => {
                setTraces([]);
                setSelectedTraceId(null);
                setStageStates(['idle', 'idle', 'idle', 'idle', 'idle']);
                setStageTimings([null, null, null, null, null]);
              }}
            >
              Clear
            </Button>
          )}
        </div>
      </header>

      {/* SYNCED SPLIT MAGIC-BENTO WORKBENCH */}
      <div className="grid min-h-0 flex-1 gap-4 lg:grid-cols-12">
        {/* LEFT PANE: CONVERSATIONAL INFERENCE STREAM */}
        <MagicBentoCard
          className={`flex min-h-[26rem] flex-col justify-between p-4 sm:p-5 lg:min-h-0 ${
            showInspector ? 'lg:col-span-7' : 'lg:col-span-12'
          }`}
        >
          <div className="min-h-0 flex-1 overflow-y-auto pr-2">
            {traces.length === 0 && !running ? (
              <div className="flex h-full flex-col items-center justify-center px-4 text-center">
                <div
                  className="chamfer-corner-sm mb-3 grid h-11 w-11 place-items-center rounded-2xl border"
                  style={{ borderColor: dividerColor, backgroundColor: subtleSurface }}
                >
                  <LayersIcon className="h-5 w-5" style={{ color: 'var(--md-sys-color-primary)' }} />
                </div>
                <h2 className="text-base font-black tracking-tight uppercase">
                  Unified{' '}
                  <span
                    className="font-editorial-serif font-normal italic lowercase"
                    style={{ color: 'var(--md-sys-color-primary)' }}
                  >
                    gateway.
                  </span>
                </h2>
                <p
                  className="mt-1.5 max-w-md text-xs leading-relaxed"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  Send any prompt to watch live GPU vectorization, semantic routing, knowledge
                  reranking, and downstream model generation.
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  {SCENARIO_PRESETS.map((sc) => (
                    <button
                      key={sc.tag}
                      type="button"
                      disabled={!online}
                      onClick={() => void executePipeline(sc.prompt, false)}
                      style={{
                        borderColor: dividerColor,
                        backgroundColor: subtleSurface,
                        color: 'var(--md-sys-color-on-surface)',
                      }}
                      className="m3-interactive chamfer-corner-sm cursor-pointer rounded-xl border px-3.5 py-1.5 font-mono text-[11px] font-semibold transition-colors hover:border-[var(--md-sys-color-primary)] disabled:opacity-45"
                    >
                      <md-ripple />
                      {sc.tag}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="mx-auto max-w-3xl space-y-6 pb-3">
                {traces.map((item) => {
                  const isSelected = inspectedTrace?.id === item.id;
                  return (
                    <article key={item.id} className="space-y-3">
                      {/* User Message */}
                      <div className="flex justify-end">
                        <div
                          style={{
                            backgroundColor:
                              'color-mix(in srgb, var(--md-sys-color-primary-container) 70%, var(--md-sys-color-surface-container-lowest))',
                            color: 'var(--md-sys-color-on-primary-container)',
                            borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 40%, transparent)',
                          }}
                          className="chamfer-corner-sm max-w-[84%] rounded-2xl border px-4 py-2.5 text-[13px] leading-relaxed"
                        >
                          {item.prompt}
                        </div>
                      </div>

                      {/* Assistant Output + Quiet Meta Line */}
                      <div className="space-y-2 pl-1">
                        <div
                          className="flex flex-wrap items-center gap-2 font-mono text-[11px]"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          <span
                            className="inline-flex items-center gap-1.5 font-semibold"
                            style={{
                              color: item.decision.cache_hit
                                ? 'var(--md-ext-success)'
                                : item.outputMode === 'no_generator'
                                  ? 'var(--md-ext-warn)'
                                  : 'var(--md-sys-color-primary)',
                            }}
                          >
                            <span
                              className="h-1.5 w-1.5 rounded-full"
                              style={{
                                backgroundColor: item.decision.cache_hit
                                  ? 'var(--md-ext-success)'
                                  : item.outputMode === 'no_generator'
                                    ? 'var(--md-ext-warn)'
                                    : 'var(--md-sys-color-primary)',
                              }}
                            />
                            {item.decision.route}
                          </span>
                          <span>·</span>
                          <span>
                            {item.decision.cache_hit
                              ? 'L1 cache hit'
                              : `${(item.decision.score * 100).toFixed(1)}% cosine`}
                          </span>
                          <span>·</span>
                          <span>{item.dispatchedModel?.id ?? item.embeddingModel}</span>
                          <span>·</span>
                          <span className="tabular-nums">{formatMs(item.computeTotalMs)}</span>
                        </div>

                        {item.outputMode === 'no_generator' ? (
                          <div
                            style={{
                              backgroundColor: 'color-mix(in srgb, var(--md-ext-warn-container) 35%, var(--md-sys-color-surface-container-lowest))',
                              borderColor: 'color-mix(in srgb, var(--md-ext-warn) 45%, transparent)',
                            }}
                            className="space-y-2.5 rounded-2xl border p-3.5 text-xs leading-relaxed"
                          >
                            <div className="font-mono text-[10px] font-bold uppercase" style={{ color: 'var(--md-ext-warn)' }}>
                              Encoder-Only Mode · Unmatched Query
                            </div>
                            <p style={{ color: 'var(--md-sys-color-on-surface)' }}>{item.outputText}</p>
                            <div className="flex flex-wrap items-center gap-2 pt-0.5">
                              {chatPreset && !chatPreset.downloaded && (
                                <Button
                                  size="sm"
                                  variant="tonal"
                                  onClick={() => void triggerDownload(chatPreset.id)}
                                >
                                  <DownloadIcon className="h-3.5 w-3.5" />
                                  <span>Download SmolLM2 Chat ({chatPreset.approx_mb} MB)</span>
                                </Button>
                              )}
                              <Link
                                to={chatPreset?.downloaded ? '/models' : '/hub'}
                                className="font-mono text-[11px] font-semibold underline"
                                style={{ color: 'var(--md-sys-color-primary)' }}
                              >
                                {chatPreset?.downloaded ? 'Load SmolLM2 in Models →' : 'Open Model Hub →'}
                              </Link>
                            </div>
                          </div>
                        ) : (
                          <div className="whitespace-pre-wrap text-[14px] leading-relaxed">
                            {item.outputText}
                          </div>
                        )}

                        {/* Quiet Turn Actions */}
                        <div
                          className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pt-0.5 font-mono text-[11px]"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedTraceId(item.id);
                              setShowInspector(true);
                            }}
                            className="cursor-pointer transition-colors hover:text-[var(--md-sys-color-primary)]"
                            style={isSelected && showInspector ? { color: 'var(--md-sys-color-primary)' } : undefined}
                          >
                            {isSelected && showInspector ? '● Viewing trace' : 'Inspect trace'}
                          </button>
                          <button
                            type="button"
                            disabled={running}
                            onClick={() => void executePipeline(item.prompt, false)}
                            className="inline-flex cursor-pointer items-center gap-1 transition-colors hover:text-[var(--md-ext-success)] disabled:opacity-45"
                          >
                            <RefreshIcon className="h-3 w-3" />
                            <span>Replay cache</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => void copyTraceJson(item)}
                            className="inline-flex cursor-pointer items-center gap-1 transition-colors hover:text-[var(--md-sys-color-on-surface)]"
                          >
                            <CopyIcon className="h-3 w-3" />
                            <span>JSON</span>
                          </button>
                        </div>
                      </div>
                    </article>
                  );
                })}

                {running && (
                  <div className="space-y-3">
                    <div className="flex justify-end">
                      <div
                        style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                        className="chamfer-corner-sm max-w-[84%] rounded-2xl border px-4 py-2.5 text-[13px]"
                      >
                        {activePromptText}
                      </div>
                    </div>
                    <div
                      className="flex items-center gap-2 pl-1 text-xs"
                      style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                    >
                      <M3CircularProgress />
                      <span className="whitespace-pre-wrap">
                        {streamedOutput || 'Vectorizing, routing & dispatching...'}
                      </span>
                    </div>
                  </div>
                )}
                <div ref={feedEndRef} />
              </div>
            )}
          </div>

          {/* Sticky Composer */}
          <div className="mx-auto w-full max-w-3xl shrink-0 pt-3">
            {traces.length > 0 && (
              <div className="mb-2 flex flex-wrap gap-1.5">
                {SCENARIO_PRESETS.map((sc) => (
                  <button
                    key={sc.tag}
                    type="button"
                    disabled={running || !online}
                    onClick={() => void executePipeline(sc.prompt, false)}
                    style={{
                      borderColor: dividerColor,
                      backgroundColor: subtleSurface,
                      color: 'var(--md-sys-color-on-surface-variant)',
                    }}
                    className="m3-interactive cursor-pointer rounded-full border px-2.5 py-0.5 font-mono text-[10px] transition-colors hover:border-[var(--md-sys-color-primary)] hover:text-[var(--md-sys-color-on-surface)] disabled:opacity-45"
                  >
                    <md-ripple />
                    {sc.tag}
                  </button>
                ))}
              </div>
            )}

            <form
              onSubmit={handleSubmit}
              style={{
                backgroundColor: subtleSurface,
                borderColor: dividerColor,
              }}
              className="chamfer-corner-sm flex items-end gap-2 rounded-2xl border p-2 focus-within:border-[var(--md-sys-color-primary)]"
            >
              <label htmlFor="pipeline-prompt-input" className="visually-hidden">
                Prompt input
              </label>
              <textarea
                id="pipeline-prompt-input"
                rows={1}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={handleComposerKeyDown}
                placeholder="Ask anything or test a semantic route... (Enter to send)"
                className="max-h-32 flex-1 resize-none bg-transparent px-2.5 py-1.5 font-mono text-xs outline-hidden"
              />
              <Magnet strength={0.14}>
                <Button
                  type="submit"
                  size="sm"
                  variant="primary"
                  disabled={running || !online || !prompt.trim()}
                >
                  {running ? <M3CircularProgress /> : <SendIcon className="h-3.5 w-3.5" />}
                  <span>Send</span>
                </Button>
              </Magnet>
            </form>
          </div>
        </MagicBentoCard>

        {/* RIGHT PANE: SYNCED X-RAY TRACE INSPECTOR */}
        {showInspector && (
          <MagicBentoCard className="flex min-h-[24rem] flex-col p-4 sm:p-5 lg:col-span-5 lg:min-h-0">
            {/* Compact 5-Step Inline Breadcrumb Rail */}
            <div
              className="grid shrink-0 grid-cols-2 gap-1.5 border-b pb-3 sm:grid-cols-3 xl:grid-cols-5"
              style={{ borderColor: dividerColor }}
            >
              {pipelineSteps.map((step, i) => {
                const st = running
                  ? (stageStates[i] ?? 'idle')
                  : inspectedTrace
                    ? i === 2 && inspectedTrace.decision.cache_hit
                      ? 'cache'
                      : 'done'
                    : (stageStates[i] ?? 'idle');
                const isActive = st === 'active';
                const isDone = st === 'done' || st === 'cache';
                return (
                  <button
                    key={step.label}
                    type="button"
                    onClick={() => setInspectorTab(step.tab)}
                    style={{
                      backgroundColor: isActive ? subtleSurface : 'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 65%, transparent)',
                      borderColor: isActive ? 'var(--md-sys-color-primary)' : dividerColor,
                    }}
                    className="chamfer-corner-sm cursor-pointer rounded-xl border px-2 py-1.5 text-left transition-colors hover:border-[var(--md-sys-color-primary)]"
                  >
                    <div className="flex items-center justify-between gap-1 font-mono text-[9.5px]">
                      <span
                        className="truncate font-semibold"
                        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                      >
                        {step.label}
                      </span>
                      <span
                        className="h-1.5 w-1.5 shrink-0 rounded-full"
                        style={{
                          backgroundColor:
                            st === 'cache'
                              ? 'var(--md-ext-success)'
                              : isActive || isDone
                                ? 'var(--md-sys-color-primary)'
                                : 'var(--md-sys-color-outline-variant)',
                        }}
                      />
                    </div>
                    <div
                      className="mt-0.5 truncate font-mono text-[10.5px] font-bold tabular-nums"
                      style={{
                        color: st === 'cache' ? 'var(--md-ext-success)' : 'var(--md-sys-color-on-surface)',
                      }}
                    >
                      {step.meta}
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Clean Underline Inspector Tabs */}
            <div
              className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b pt-2.5"
              style={{ borderColor: dividerColor }}
            >
              <div className="flex flex-wrap gap-x-4 gap-y-1">
                {(
                  [
                    ['trace', 'Trace'],
                    ['vector', 'Vector'],
                    ['candidates', 'Dispatch'],
                    ['json', 'JSON'],
                  ] as const
                ).map(([key, label]) => {
                  const active = inspectorTab === key;
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setInspectorTab(key)}
                      style={{
                        borderColor: active ? 'var(--md-sys-color-primary)' : 'transparent',
                        color: active ? 'var(--md-sys-color-on-surface)' : 'var(--md-sys-color-on-surface-variant)',
                      }}
                      className="cursor-pointer border-b-2 pb-2 font-mono text-[11px] font-semibold uppercase transition-colors"
                    >
                      {label}
                    </button>
                  );
                })}
              </div>

              {inspectedTrace && (
                <button
                  type="button"
                  onClick={() => void copyTraceJson(inspectedTrace)}
                  className="mb-2 inline-flex cursor-pointer items-center gap-1 font-mono text-[11px] opacity-75 hover:opacity-100"
                >
                  <CopyIcon className="h-3 w-3" />
                  <span>Copy</span>
                </button>
              )}
            </div>

            {/* Inspector Body */}
            <div className="min-h-0 flex-1 overflow-y-auto pt-4 pr-1">
              {!inspectedTrace ? (
                <div
                  className="flex h-full flex-col items-center justify-center text-center text-xs"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  <BoltIcon className="mb-2 h-5 w-5 opacity-60" style={{ color: 'var(--md-sys-color-primary)' }} />
                  <span className="font-mono text-[11px]">Run any prompt to inspect telemetry trace.</span>
                </div>
              ) : inspectorTab === 'trace' ? (
                <div className="space-y-4">
                  {/* Top-Left Anchor: Studio Chamfered Hero Metrics */}
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div
                      style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                      className="chamfer-corner-sm rounded-2xl border p-3.5"
                    >
                      <div
                        className="font-mono text-[10px] font-bold uppercase"
                        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                      >
                        Pipeline Compute
                      </div>
                      <div
                        className="mt-1 font-mono text-2xl font-black tracking-tight tabular-nums"
                        style={{ color: 'var(--md-sys-color-primary)' }}
                      >
                        <CountUp to={inspectedTrace.computeTotalMs} decimals={1} suffix=" ms" />
                      </div>
                      <div className="mt-2 flex h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                        {[
                          { label: 'Embed', ms: inspectedTrace.embedLatencyMs, op: 1 },
                          { label: 'Route', ms: inspectedTrace.routeLatencyMs, op: 0.7 },
                          { label: 'Rerank', ms: inspectedTrace.rerankLatencyMs, op: 0.45 },
                          { label: 'Output', ms: inspectedTrace.generateLatencyMs, op: 0.25 },
                        ].map((seg) => (
                          <div
                            key={seg.label}
                            title={`${seg.label}: ${formatMs(seg.ms)}`}
                            style={{
                              width: `${Math.max(4, (seg.ms / waterfallTotal) * 100)}%`,
                              backgroundColor: 'var(--md-sys-color-primary)',
                              opacity: seg.op,
                            }}
                          />
                        ))}
                      </div>
                    </div>

                    <div
                      style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                      className="chamfer-corner-sm rounded-2xl border p-3.5"
                    >
                      <div className="flex items-center justify-between">
                        <span
                          className="font-mono text-[10px] font-bold uppercase"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          Selected Route
                        </span>
                        <Badge
                          tone={
                            inspectedTrace.decision.cache_hit
                              ? 'ok'
                              : inspectedTrace.decision.matched
                                ? 'info'
                                : 'warn'
                          }
                          className="px-1.5 py-0 text-[9px]"
                        >
                          {inspectedTrace.decision.cache_hit
                            ? 'L1 HIT'
                            : inspectedTrace.decision.matched
                              ? 'MATCH'
                              : 'FALLBACK'}
                        </Badge>
                      </div>
                      <div className="mt-1 truncate font-mono text-xl font-black uppercase">
                        {inspectedTrace.decision.route}
                      </div>
                      <div
                        className="mt-1 font-mono text-[11px] tabular-nums"
                        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                      >
                        cos {(inspectedTrace.decision.score * 100).toFixed(1)}% · {formatMs(inspectedTrace.routeLatencyMs)}
                      </div>
                    </div>
                  </div>

                  {/* Route Decision Comparison */}
                  <div className="space-y-2 border-t pt-3.5" style={{ borderColor: dividerColor }}>
                    <div className="flex items-center justify-between font-mono text-[11px]">
                      <span className="font-bold uppercase">Route Candidates</span>
                      <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                        score / threshold
                      </span>
                    </div>
                    <div className="space-y-2">
                      {inspectedTrace.decision.top_k.map((cand) => {
                        const th = routeThresholds[cand.route] ?? 0.65;
                        const winner = cand.route === inspectedTrace.decision.route;
                        return (
                          <div key={cand.route} className="space-y-1">
                            <div className="flex items-center justify-between font-mono text-[11px]">
                              <span className={winner ? 'font-bold' : 'opacity-70'}>
                                {cand.route}
                              </span>
                              <span className="tabular-nums opacity-90">
                                {cand.score.toFixed(4)}{' '}
                                <span className="opacity-55">/ {th.toFixed(2)}</span>
                              </span>
                            </div>
                            <M3LinearProgress value={Math.max(0, Math.min(1, cand.score))} />
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Embedding Waveform Summary */}
                  <div className="space-y-2 border-t pt-3.5" style={{ borderColor: dividerColor }}>
                    <div className="flex items-center justify-between font-mono text-[11px]">
                      <span className="font-bold uppercase">
                        Tensor ({inspectedTrace.embeddingDim}d)
                      </span>
                      <span
                        className="tabular-nums"
                        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                      >
                        L2 {l2Norm(inspectedTrace.embeddingVector).toFixed(4)} · {formatMs(inspectedTrace.embedLatencyMs)}
                      </span>
                    </div>
                    <VectorOscilloscope vector={inspectedTrace.embeddingVector} height={42} />
                  </div>

                  {/* Downstream Model Dispatch */}
                  <div className="space-y-2 border-t pt-3.5" style={{ borderColor: dividerColor }}>
                    <div className="flex items-center justify-between font-mono text-[11px]">
                      <span className="font-bold uppercase">Dispatched Model</span>
                      <Badge className="chamfer-corner-sm">
                        {inspectedTrace.dispatchedModel?.id ?? inspectedTrace.rerankModel}
                      </Badge>
                    </div>
                    {inspectedTrace.rankedDocs[0] && (
                      <div
                        style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                        className="rounded-xl border p-3 text-xs leading-relaxed"
                      >
                        <div
                          className="mb-1 flex items-center justify-between font-mono text-[10px]"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          <span>TOP SOP CANDIDATE</span>
                          <span
                            style={{
                              color: inspectedTrace.decision.matched
                                ? 'var(--md-ext-success)'
                                : 'var(--md-ext-warn)',
                            }}
                          >
                            {inspectedTrace.decision.matched ? 'ROUTE MATCHED' : 'UNMATCHED'} · score {inspectedTrace.rankedDocs[0].relevanceScore.toFixed(4)}
                          </span>
                        </div>
                        <p className="line-clamp-3 opacity-90">{inspectedTrace.rankedDocs[0].text}</p>
                      </div>
                    )}
                  </div>
                </div>
              ) : inspectorTab === 'vector' ? (
                <div className="space-y-4">
                  <div className="flex items-center justify-between font-mono text-xs">
                    <span className="font-semibold">Normalized Activations (0..63)</span>
                    <Badge>{inspectedTrace.embeddingDim}d float32</Badge>
                  </div>
                  <div
                    style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                    className="rounded-2xl border p-3"
                  >
                    <VectorOscilloscope vector={inspectedTrace.embeddingVector} height={96} />
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] sm:grid-cols-3 md:grid-cols-4">
                    {inspectedTrace.embeddingVector.slice(0, 24).map((val, i) => (
                      <div
                        key={i}
                        style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                        className="rounded-lg border px-2 py-1 tabular-nums"
                      >
                        <span className="opacity-50">{i}: </span>
                        {val.toFixed(4)}
                      </div>
                    ))}
                  </div>
                </div>
              ) : inspectorTab === 'candidates' ? (
                <div className="space-y-4">
                  <div
                    style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                    className="space-y-1.5 rounded-2xl border p-3 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                      <span>Policy: route == "{inspectedTrace.appliedPolicy.route}"</span>
                      <Badge>
                        {inspectedTrace.dispatchedModel?.id ?? inspectedTrace.rerankModel}
                      </Badge>
                    </div>
                    <p className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                      {inspectedTrace.appliedPolicy.systemDirective}
                    </p>
                  </div>

                  <div className="space-y-2">
                    {inspectedTrace.rankedDocs.map((doc, rank) => (
                      <div
                        key={doc.index}
                        style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                        className="rounded-xl border p-3 text-xs"
                      >
                        <div
                          className="mb-1 flex items-center justify-between font-mono text-[10px]"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          <span>#{rank + 1} · DOC {doc.index + 1}</span>
                          <span className="font-semibold">score {doc.relevanceScore.toFixed(4)}</span>
                        </div>
                        <p className="leading-relaxed">{doc.text}</p>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <pre
                  style={{ backgroundColor: subtleSurface, borderColor: dividerColor }}
                  className="overflow-x-auto rounded-2xl border p-3.5 font-mono text-[11px] leading-relaxed"
                >
                  {JSON.stringify(buildTraceJson(inspectedTrace), null, 2)}
                </pre>
              )}
            </div>

            <div
              className="flex shrink-0 items-center justify-between border-t pt-2.5 font-mono text-[10px]"
              style={{ borderColor: dividerColor, color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              <span>{health?.adapter ?? 'Detecting adapter...'}</span>
              <span>{loadedModels.length} resident models</span>
            </div>
          </MagicBentoCard>
        )}
      </div>

      {/* POLICIES & ROUTE MANIFEST SLIDE-OVER DRAWER */}
      {drawerOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs"
          onClick={() => setDrawerOpen(false)}
        >
          <div
            style={{
              backgroundColor: 'var(--md-sys-color-surface)',
              borderColor: 'var(--md-sys-color-outline-variant)',
            }}
            className="flex h-full w-full max-w-2xl flex-col border-l p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-2 border-b pb-3" style={{ borderColor: dividerColor }}>
              <div>
                <h2 className="text-base font-bold uppercase">Policies &amp; Route Manifest</h2>
                <p className="text-xs" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                  Bind semantic routes to loaded models and hot-reload live route definitions.
                </p>
              </div>
              <button
                type="button"
                aria-label="Close drawer"
                onClick={() => setDrawerOpen(false)}
                className="cursor-pointer rounded-full p-1.5 hover:opacity-80"
              >
                <CloseIcon className="h-5 w-5" />
              </button>
            </div>

            <div className="my-3 flex gap-2">
              <Button
                size="sm"
                variant={drawerTab === 'policy' ? 'primary' : 'tonal'}
                onClick={() => setDrawerTab('policy')}
              >
                Route &rarr; Model Policy
              </Button>
              <Button
                size="sm"
                variant={drawerTab === 'manifest' ? 'primary' : 'tonal'}
                onClick={() => setDrawerTab('manifest')}
              >
                Manifest Hot-Reload
              </Button>
            </div>

            <div className="flex-1 space-y-3 overflow-y-auto pr-1">
              {drawerTab === 'policy' ? (
                <>
                  <div className="flex justify-end">
                    <Button size="sm" variant="outlined" onClick={resetPolicies}>
                      Reset Defaults
                    </Button>
                  </div>
                  {routeNames.map((rName) => {
                    const rule = effectivePolicies[rName];
                    if (!rule) return null;
                    return (
                      <div
                        key={rName}
                        style={{
                          backgroundColor: subtleSurface,
                          borderColor: dividerColor,
                        }}
                        className="space-y-2.5 rounded-2xl border p-4 text-xs"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                          <span className="font-bold uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                            route == "{rName}"
                          </span>
                          <Badge>
                            {routeThresholds[rName] !== undefined
                              ? `th >= ${routeThresholds[rName]!.toFixed(2)}`
                              : 'fallback'}
                          </Badge>
                        </div>
                        <div>
                          <label htmlFor={`drawer-model-${rName}`} className="mb-1 block text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                            Target Downstream Model
                          </label>
                          <select
                            id={`drawer-model-${rName}`}
                            value={rule.targetModelId}
                            onChange={(e) => updatePolicy(rName, { targetModelId: e.target.value })}
                            className="m3-input px-2.5 py-1.5 font-mono text-xs"
                          >
                            {loadedModels.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.id} ({m.arch} · {m.precision}{m.supports_chat ? ' · chat' : ''})
                              </option>
                            ))}
                          </select>
                        </div>
                        <div>
                          <label htmlFor={`drawer-dir-${rName}`} className="mb-1 block text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                            System Directive
                          </label>
                          <input
                            id={`drawer-dir-${rName}`}
                            value={rule.systemDirective}
                            onChange={(e) => updatePolicy(rName, { systemDirective: e.target.value })}
                            className="m3-input px-2.5 py-1.5 text-xs"
                          />
                        </div>
                        <div>
                          <label htmlFor={`drawer-docs-${rName}`} className="mb-1 block text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                            Knowledge Docs for Rerank (1 per line)
                          </label>
                          <textarea
                            id={`drawer-docs-${rName}`}
                            rows={2}
                            value={rule.knowledgeDocs.join('\n')}
                            onChange={(e) => updatePolicy(rName, { knowledgeDocs: e.target.value.split('\n') })}
                            className="m3-input p-2 font-mono text-[11px]"
                          />
                        </div>
                      </div>
                    );
                  })}
                </>
              ) : (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-xs" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                      Edit JSON manifest and hot-reload `/v1/routes/reload` with zero downtime.
                    </p>
                    <Button size="sm" variant="primary" disabled={manifestSaving} onClick={() => void handleHotReloadManifest()}>
                      {manifestSaving ? <M3CircularProgress /> : <PlayIcon className="h-3.5 w-3.5" />}
                      <span>Hot-Reload Routes</span>
                    </Button>
                  </div>
                  <textarea
                    rows={18}
                    value={manifestText}
                    onChange={(e) => setManifestText(e.target.value)}
                    className="m3-input w-full p-3 font-mono text-xs"
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
