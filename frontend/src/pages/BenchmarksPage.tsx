import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  fetchGpuStatus,
  runBenchmarkMatrix,
  runRetrievalBenchmark,
} from '@/api/client';
import type {
  BenchmarkReport,
  GpuStatusResponse,
  PrecisionChoice,
  RetrievalBenchmarkReport,
  RetrievalRerankStrategy,
} from '@/api/schemas';
import {
  GroupedBarChart,
  HorizontalSpeedupChart,
  MemoryBreakdownBars,
  WeightFootprintBars,
  type GroupedBarSeries,
  type MemoryBreakdownItem,
} from '@/components/benchmarks/BenchmarkCharts';
import {
  TaskManagerGpuMonitor,
  type GpuMonitorSample,
} from '@/components/benchmarks/TaskManagerGpuMonitor';
import { CountUp, MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import {
  BenchmarksIcon,
  BoltIcon,
  CopyIcon,
  DownloadIcon,
  PlayIcon,
} from '@/components/ui/Icons';
import {
  Badge,
  Button,
  M3CircularProgress,
  M3FilterChip,
  M3LinearProgress,
  M3Switch,
  PageHeader,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import {
  BENCHMARK_META,
  HEAD_TO_HEAD_T4,
  HEAD_TO_HEAD_T4_META,
  PRECISION_ORDER,
  SCIFACT_500X50_PARITY,
  VERIFIED_DEVICES,
  WEIGHT_FOOTPRINT_POINTS,
  type BackendKey,
  type VerifiedDeviceId,
} from '@/data/verifiedBenchmarks';

type PrimaryView = 'compute' | 'retrieval';
type ExplorerTab = 'throughput' | 'kernels' | 'tables';
type BackendFilter = 'both' | BackendKey;

const RUNNER_PRECISIONS: readonly PrecisionChoice[] = ['f32', 'f16', 'f16_hw', 'i8', 'i4', 'q4_k'];
const RERANK_OPTIONS: readonly { value: RetrievalRerankStrategy; label: string }[] = [
  { value: 'none', label: 'None' },
  { value: 'cross_encoder', label: 'Cross-Encoder' },
  { value: 'maxsim', label: 'ColBERT MaxSim' },
];
const SERIES_COLORS = [
  'var(--er-series-1)',
  'var(--er-series-2)',
  'var(--er-series-3)',
  'var(--er-series-4)',
  'var(--er-series-5)',
  'var(--er-series-6)',
] as const;
const MAX_SAMPLES = 60;

function normalizePrecisionKey(raw: string): string {
  if (raw === 'f16') return 'f16_packed';
  if (raw === 'i8') return 'i8_packed';
  if (raw === 'i4') return 'i4_packed';
  return raw;
}

function bytesToMb(bytes: number | null | undefined): number | null {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return null;
  return bytes / (1024 * 1024);
}

function formatBytesCompact(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return 'n/a';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

function formatSignedDelta(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(3)}`;
}

function deltaTone(value: number): 'ok' | 'err' | 'neutral' {
  if (value > 1e-6) return 'ok';
  if (value < -1e-6) return 'err';
  return 'neutral';
}

function rerankLabel(strategy: RetrievalRerankStrategy | undefined): string {
  if (strategy === 'cross_encoder') return 'Cross-Encoder';
  if (strategy === 'maxsim' || strategy === 'max_sim') return 'ColBERT MaxSim';
  return 'None';
}

function timeStampLabel(ms: number): string {
  const d = new Date(ms);
  return `${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`;
}

export function BenchmarksPage() {
  const {
    modelsOnDisk,
    selectedModelPath,
    setSelectedModelPath,
    maxSeqLen,
    apiKey,
    online,
    refreshAll,
    notify,
  } = useStudio();

  // Live runner state
  const [primaryView, setPrimaryView] = useState<PrimaryView>('compute');
  const [adapterSelector, setAdapterSelector] = useState<string>('');
  const [precisions, setPrecisions] = useState<PrecisionChoice[]>(['f32', 'f16', 'f16_hw', 'i8', 'i4', 'q4_k']);
  const [batchesInput, setBatchesInput] = useState('1, 8, 32');
  const [iters, setIters] = useState(5);
  const [includeCpu, setIncludeCpu] = useState(true);
  const [rerankStrategy, setRerankStrategy] = useState<RetrievalRerankStrategy>('none');
  const [rerankTopK, setRerankTopK] = useState(20);
  const [runningMatrix, setRunningMatrix] = useState(false);
  const [runningRetrieval, setRunningRetrieval] = useState(false);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [retrievalReport, setRetrievalReport] = useState<RetrievalBenchmarkReport | null>(null);

  // Live Task Manager GPU telemetry state
  const [gpuStatus, setGpuStatus] = useState<GpuStatusResponse | null>(null);
  const [monitorLive, setMonitorLive] = useState(true);
  const [samples, setSamples] = useState<readonly GpuMonitorSample[]>([]);
  const mountedRef = useRef(true);

  // Verified comparison filters
  const [activeTab, setActiveTab] = useState<ExplorerTab>('throughput');
  const [batchSize, setBatchSize] = useState<1 | 8 | 32>(32);
  const [backendFilter, setBackendFilter] = useState<BackendFilter>('both');
  const [selectedDevices, setSelectedDevices] = useState<readonly VerifiedDeviceId[]>([
    'rtx4050',
    'intel_igpu',
    'mx450',
  ]);
  const [hideCpuLatency, setHideCpuLatency] = useState(true);
  const [kernelDevice, setKernelDevice] = useState<VerifiedDeviceId>('rtx4050');
  const [tableDevice, setTableDevice] = useState<VerifiedDeviceId>('rtx4050');
  const [tableBackend, setTableBackend] = useState<BackendKey>('vulkan');

  const selectedCheckpoint = modelsOnDisk.find((m) => m.model_path === selectedModelPath);
  const isVision = selectedCheckpoint?.kind === 'vision';
  const busy = runningMatrix || runningRetrieval;

  const pollGpuStatus = useCallback(async () => {
    try {
      const st = await fetchGpuStatus(apiKey || undefined);
      if (!mountedRef.current) return;
      setGpuStatus(st);
      const nv = st.nvidia?.gpus[0] ?? null;
      const sample: GpuMonitorSample = {
        label: timeStampLabel(st.timestamp_ms),
        gpuUtilPct: nv?.utilization_gpu_pct ?? null,
        memUtilPct: nv?.utilization_mem_pct ?? null,
        gpuMemUsedMb: nv?.memory_used_mb ?? null,
        gpuMemTotalMb: nv?.memory_total_mb ?? null,
        selfGpuMemMb: st.nvidia?.self_memory_mb ?? null,
        processRssMb: bytesToMb(st.process_rss_bytes),
        weightMb: bytesToMb(st.total_weight_bytes) ?? 0,
        tempC: nv?.temperature_c ?? null,
        powerW: nv?.power_draw_w ?? null,
        powerLimitW: nv?.power_limit_w ?? null,
      };
      setSamples((prev) => [...prev.slice(-(MAX_SAMPLES - 1)), sample]);
    } catch {
      // ignore transient offline polling
    }
  }, [apiKey]);

  useEffect(() => {
    mountedRef.current = true;
    void pollGpuStatus();
    return () => {
      mountedRef.current = false;
    };
  }, [pollGpuStatus]);

  useEffect(() => {
    if (!monitorLive && !busy) return;
    const intervalMs = busy ? 750 : 1500;
    const id = window.setInterval(() => {
      void pollGpuStatus();
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [monitorLive, busy, pollGpuStatus]);

  const togglePrecision = (p: PrecisionChoice) => {
    setPrecisions((prev) =>
      prev.includes(p) ? (prev.length > 1 ? prev.filter((x) => x !== p) : prev) : [...prev, p],
    );
  };

  const toggleDevice = (id: VerifiedDeviceId) => {
    setSelectedDevices((prev) =>
      prev.includes(id) ? (prev.length > 1 ? prev.filter((x) => x !== id) : prev) : [...prev, id],
    );
  };

  const parseBatchSizes = (): number[] =>
    isVision
      ? [1]
      : batchesInput
          .split(',')
          .map((s) => Number.parseInt(s.trim(), 10))
          .filter((n) => Number.isFinite(n) && n > 0 && n <= 128);

  const handleRunMatrix = async () => {
    if (!selectedModelPath.trim()) {
      notify('err', 'Select a local checkpoint first.');
      return;
    }
    const batch_sizes = parseBatchSizes();
    if (batch_sizes.length === 0) {
      notify('err', 'Enter at least one valid batch size (1-128).');
      return;
    }
    setRunningMatrix(true);
    try {
      const res = await runBenchmarkMatrix(
        {
          model_path: selectedModelPath.trim(),
          precisions,
          batch_sizes,
          iters: isVision ? Math.min(iters, 3) : iters,
          max_seq_len: maxSeqLen,
          include_cpu: includeCpu,
          adapter: adapterSelector || undefined,
        },
        apiKey || undefined,
      );
      setReport(res.data);
      const firstBs = res.data.rows[0]?.batch_size;
      if (firstBs === 1 || firstBs === 8 || firstBs === 32) {
        setBatchSize(res.data.rows.some((r) => r.batch_size === batchSize) ? batchSize : firstBs);
      }
      await Promise.all([refreshAll(), pollGpuStatus()]);
      notify('ok', `Completed ${res.data.rows.length} rows on ${res.data.adapter}`);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Benchmark failed');
    } finally {
      setRunningMatrix(false);
    }
  };

  const handleRunRetrieval = async () => {
    if (!selectedModelPath.trim()) {
      notify('err', 'Select a local checkpoint first.');
      return;
    }
    if (isVision) {
      notify('err', 'Retrieval benchmark requires a text embedding checkpoint.');
      return;
    }
    setRunningRetrieval(true);
    const effectiveTopK = Math.max(1, Math.min(1000, Math.round(rerankTopK) || 20));
    try {
      const res = await runRetrievalBenchmark(
        {
          model_path: selectedModelPath.trim(),
          precisions,
          iters: Math.min(iters, 10),
          max_seq_len: maxSeqLen,
          include_cpu: includeCpu,
          adapter: adapterSelector || undefined,
          rerank: rerankStrategy,
          rerank_top_k: rerankStrategy === 'none' ? undefined : effectiveTopK,
        },
        apiKey || undefined,
      );
      setRetrievalReport(res.data);
      await Promise.all([refreshAll(), pollGpuStatus()]);
      notify('ok', `Completed retrieval benchmark (${res.data.rows.length} rows)`);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Retrieval benchmark failed');
    } finally {
      setRunningRetrieval(false);
    }
  };

  const copyText = async (text: string, label: string) => {
    await navigator.clipboard.writeText(text);
    notify('ok', `Copied ${label}`);
  };

  const downloadJson = (data: unknown, filename: string) => {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const maxVecPerSec = report ? Math.max(...report.rows.map((r) => r.vec_per_sec), 1) : 1;
  const bestSpeedup = report
    ? Math.max(...report.rows.map((r) => r.speedup_vs_cpu ?? 0), 0)
    : 0;
  const bestCosine = report
    ? Math.max(...report.rows.map((r) => r.cosine_similarity ?? 0), 0)
    : 0;

  const throughputSeries = useMemo<GroupedBarSeries[]>(() => {
    const out: GroupedBarSeries[] = [];
    const backends: readonly BackendKey[] =
      backendFilter === 'both' ? ['vulkan', 'dx12'] : [backendFilter];

    for (const dev of VERIFIED_DEVICES) {
      if (!selectedDevices.includes(dev.id)) continue;
      for (const bk of backends) {
        const rows = dev.matrix[bk];
        if (!rows) continue;
        const forBatch = rows.filter((r) => r.batchSize === batchSize);
        if (forBatch.length === 0) continue;
        const color =
          dev.id === 'rtx4050'
            ? bk === 'vulkan'
              ? 'var(--er-series-1)'
              : 'var(--er-series-2)'
            : dev.id === 'intel_igpu'
              ? bk === 'vulkan'
                ? 'var(--er-series-3)'
                : 'var(--er-series-4)'
              : 'var(--er-series-5)';
        out.push({
          key: `${dev.id}-${bk}`,
          label: `${dev.shortName} ${bk === 'vulkan' ? 'VK' : 'DX12'}`,
          color,
          values: PRECISION_ORDER.map((prec) => {
            const match = forBatch.find((r) => r.precision === prec);
            return match ? match.vecPerSec : null;
          }),
          formatValue: (v) => `${v.toFixed(1)} vec/s`,
        });
      }
    }

    if (report) {
      const userRows = report.rows.filter((r) => r.batch_size === batchSize);
      if (userRows.length > 0) {
        out.push({
          key: 'user-live',
          label: 'Your Live Run',
          color: 'var(--er-series-6)',
          values: PRECISION_ORDER.map((prec) => {
            const match = userRows.find((r) => normalizePrecisionKey(r.precision) === prec);
            return match ? match.vec_per_sec : null;
          }),
          formatValue: (v) => `${v.toFixed(1)} vec/s`,
        });
      }
    }
    return out;
  }, [backendFilter, selectedDevices, batchSize, report]);

  const latencyCategories = useMemo(
    () => (hideCpuLatency ? PRECISION_ORDER.filter((p) => p !== 'cpu_f32') : PRECISION_ORDER),
    [hideCpuLatency],
  );

  const latencySeries = useMemo<GroupedBarSeries[]>(() => {
    const out: GroupedBarSeries[] = [];
    const backends: readonly BackendKey[] =
      backendFilter === 'both' ? ['vulkan', 'dx12'] : [backendFilter];

    for (const dev of VERIFIED_DEVICES) {
      if (!selectedDevices.includes(dev.id)) continue;
      for (const bk of backends) {
        const rows = dev.matrix[bk];
        if (!rows) continue;
        const forBatch = rows.filter((r) => r.batchSize === batchSize);
        if (forBatch.length === 0) continue;
        const color =
          dev.id === 'rtx4050'
            ? bk === 'vulkan'
              ? 'var(--er-series-1)'
              : 'var(--er-series-2)'
            : dev.id === 'intel_igpu'
              ? bk === 'vulkan'
                ? 'var(--er-series-3)'
                : 'var(--er-series-4)'
              : 'var(--er-series-5)';
        out.push({
          key: `${dev.id}-${bk}-lat`,
          label: `${dev.shortName} ${bk === 'vulkan' ? 'VK' : 'DX12'}`,
          color,
          values: latencyCategories.map((prec) => {
            const match = forBatch.find((r) => r.precision === prec);
            return match ? match.p50Ms : null;
          }),
          formatValue: (v) => `${v.toFixed(2)} ms`,
        });
      }
    }

    if (report) {
      const userRows = report.rows.filter((r) => r.batch_size === batchSize);
      if (userRows.length > 0) {
        out.push({
          key: 'user-live-lat',
          label: 'Your Live Run',
          color: 'var(--er-series-6)',
          values: latencyCategories.map((prec) => {
            const match = userRows.find((r) => normalizePrecisionKey(r.precision) === prec);
            return match ? match.p50_ms : null;
          }),
          formatValue: (v) => `${v.toFixed(2)} ms`,
        });
      }
    }
    return out;
  }, [backendFilter, selectedDevices, batchSize, latencyCategories, report]);

  const peakSpeedupItems = useMemo(() => {
    const items: Array<{ id: string; label: string; value: number; detail: string; color?: string }> = [];
    for (const dev of VERIFIED_DEVICES) {
      for (const bk of dev.supportsBackends) {
        if (backendFilter !== 'both' && bk !== backendFilter) continue;
        const rows = dev.matrix[bk]?.filter((r) => r.batchSize === batchSize && r.precision !== 'cpu_f32');
        if (!rows || rows.length === 0) continue;
        const best = rows.reduce((a, b) => (b.speedupVsCpu > a.speedupVsCpu ? b : a));
        items.push({
          id: `${dev.id}-${bk}`,
          label: `${dev.shortName} (${bk.toUpperCase()} · ${best.precision})`,
          value: best.speedupVsCpu,
          detail: `${best.vecPerSec.toFixed(1)} vec/s · ${best.p50Ms.toFixed(2)} ms`,
          color:
            dev.id === 'rtx4050'
              ? 'var(--md-sys-color-primary)'
              : dev.id === 'intel_igpu'
                ? 'var(--md-ext-success)'
                : 'var(--md-ext-warn)',
        });
      }
    }
    if (report) {
      const gpuRows = report.rows.filter(
        (r) => r.batch_size === batchSize && r.precision !== 'cpu_f32' && (r.speedup_vs_cpu ?? 0) > 0,
      );
      if (gpuRows.length > 0) {
        const best = gpuRows.reduce((a, b) =>
          (b.speedup_vs_cpu ?? 0) > (a.speedup_vs_cpu ?? 0) ? b : a,
        );
        items.push({
          id: 'user-peak',
          label: `Your Run (${best.precision})`,
          value: best.speedup_vs_cpu ?? 1,
          detail: `${best.vec_per_sec.toFixed(1)} vec/s · ${best.p50_ms.toFixed(2)} ms`,
          color: 'var(--md-sys-color-tertiary)',
        });
      }
    }
    return items.sort((a, b) => b.value - a.value);
  }, [backendFilter, batchSize, report]);

  const retrievalQualitySeries = useMemo<GroupedBarSeries[]>(() => {
    const rtx = VERIFIED_DEVICES.find((d) => d.id === 'rtx4050')!.retrieval.filter(
      (r) => r.backend === 'gpu' && r.precision === 'i8_packed',
    );
    return (['dense', 'ivf(c=4,p=2)', 'hybrid(a=0.35)'] as const).map((mode, idx) => {
      const row = rtx.find((r) => r.mode === mode);
      return {
        key: mode,
        label: mode,
        color:
          idx === 0
            ? 'var(--md-sys-color-primary)'
            : idx === 1
              ? 'var(--md-ext-warn)'
              : 'var(--md-ext-success)',
        values: row ? [row.recall1, row.recall5, row.recall10, row.ndcg10, row.mrr] : [],
        formatValue: (v) => v.toFixed(3),
      };
    });
  }, []);

  const retrievalQpsSeries = useMemo<GroupedBarSeries[]>(() => {
    const out: GroupedBarSeries[] = [];
    for (const devId of ['rtx4050', 'intel_igpu'] as const) {
      const dev = VERIFIED_DEVICES.find((d) => d.id === devId)!;
      out.push({
        key: `${devId}-qps`,
        label: `${dev.shortName} (dense)`,
        color: devId === 'rtx4050' ? 'var(--md-sys-color-primary)' : 'var(--md-ext-success)',
        values: PRECISION_ORDER.map((prec) => {
          const match = dev.retrieval.find((r) => r.precision === prec && r.mode === 'dense');
          return match ? match.qps : null;
        }),
        formatValue: (v) => `${v.toFixed(1)} q/s`,
      });
    }
    if (retrievalReport) {
      out.push({
        key: 'user-qps',
        label: 'Your Live Run (dense)',
        color: 'var(--md-sys-color-tertiary)',
        values: PRECISION_ORDER.map((prec) => {
          const match = retrievalReport.rows.find(
            (r) => normalizePrecisionKey(r.precision) === prec && r.mode === 'dense',
          );
          return match ? match.queries_per_sec : null;
        }),
        formatValue: (v) => `${v.toFixed(1)} q/s`,
      });
    }
    return out;
  }, [retrievalReport]);

  const liveRetrievalQualitySeries = useMemo<GroupedBarSeries[]>(() => {
    if (!retrievalReport) return [];
    return retrievalReport.rows.map((r, idx) => ({
      key: `${idx}-${r.backend}-${r.precision}-${r.mode}`,
      label: `${r.precision} · ${r.mode}${r.rerank && r.rerank !== 'none' ? ` + ${rerankLabel(r.rerank)}` : ''}`,
      color: SERIES_COLORS[idx % SERIES_COLORS.length]!,
      values: [r.recall_at_1, r.recall_at_5, r.recall_at_10, r.ndcg_at_10, r.mrr],
      formatValue: (v) => v.toFixed(3),
    }));
  }, [retrievalReport]);

  const liveRetrievalMemoryItems = useMemo<MemoryBreakdownItem[]>(() => {
    if (!retrievalReport) return [];
    return retrievalReport.rows.map((r, idx) => ({
      id: `${idx}-${r.backend}-${r.precision}-${r.mode}`,
      label: `${r.precision} (${r.backend})`,
      subtitle: r.mode,
      segments: [
        { key: 'weights', label: 'weight_bytes', bytes: r.weight_bytes, color: 'var(--er-series-1)' },
        { key: 'index', label: 'index_bytes', bytes: r.index_bytes, color: 'var(--er-series-3)' },
        { key: 'scratch', label: 'scratch_bytes', bytes: r.scratch_bytes, color: 'var(--er-series-5)' },
        { key: 'kv', label: 'kv_cache_bytes', bytes: r.kv_cache_bytes, color: 'var(--er-series-6)' },
      ],
      peakEstimateBytes: r.peak_vram_estimate_bytes,
      processRssBytes: r.process_rss_bytes,
    }));
  }, [retrievalReport]);

  const retrievalSummary = useMemo(() => {
    if (!retrievalReport || retrievalReport.rows.length === 0) return null;
    const bestMrr = Math.max(...retrievalReport.rows.map((r) => r.mrr));
    const bestNdcg10 = Math.max(...retrievalReport.rows.map((r) => r.ndcg_at_10));
    const bestQps = Math.max(...retrievalReport.rows.map((r) => r.queries_per_sec));
    const peakEstimates = retrievalReport.rows
      .map((r) => r.peak_vram_estimate_bytes)
      .filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));
    const peakVramBytes = peakEstimates.length > 0 ? Math.max(...peakEstimates) : null;
    const stageDeltas = retrievalReport.rows
      .flatMap((r) => (r.stages ?? []).slice(1))
      .map((s) => s.delta_vs_first_stage.mrr);
    const bestMrrDelta = stageDeltas.length > 0 ? Math.max(...stageDeltas) : null;
    return { bestMrr, bestNdcg10, bestQps, peakVramBytes, bestMrrDelta };
  }, [retrievalReport]);

  const activeKernelDevice =
    VERIFIED_DEVICES.find((d) => d.id === kernelDevice) ?? VERIFIED_DEVICES[0]!;
  const activeTableDevice =
    VERIFIED_DEVICES.find((d) => d.id === tableDevice) ?? VERIFIED_DEVICES[0]!;
  const effectiveTableBackend: BackendKey = activeTableDevice.supportsBackends.includes(tableBackend)
    ? tableBackend
    : activeTableDevice.supportsBackends[0]!;

  const primaryNv = gpuStatus?.nvidia?.gpus[0] ?? null;
  const latestSample = samples[samples.length - 1] ?? null;

  return (
    <div className="min-w-0 space-y-6">
      <PageHeader
        eyebrow="Performance & Telemetry Lab"
        title="Hardware Benchmarks"
        description={`Unified benchmark suite & live GPU monitor — measure p50/p95 latency, throughput (vec/s), retrieval quality, and live VRAM/power telemetry alongside verified baselines (${BENCHMARK_META.model} · main @ ${BENCHMARK_META.commit}).`}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="info">main @ {BENCHMARK_META.commit}</Badge>
            <Badge tone={online ? 'ok' : 'err'}>{online ? 'SERVER READY' : 'OFFLINE'}</Badge>
          </div>
        }
      />

      {/* TOP-LEVEL VIEW TOGGLE */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          role="tablist"
          aria-label="Benchmark view"
          className="inline-flex rounded-xl border p-0.5 font-mono text-xs"
          style={{
            borderColor: 'var(--md-sys-color-outline-variant)',
            backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
          }}
        >
          {(
            [
              { id: 'compute', label: 'Compute Matrix' },
              { id: 'retrieval', label: 'Retrieval Quality' },
            ] as const
          ).map((view) => (
            <button
              key={view.id}
              type="button"
              role="tab"
              aria-selected={primaryView === view.id}
              onClick={() => setPrimaryView(view.id)}
              className="cursor-pointer rounded-lg px-3.5 py-1.5 font-bold transition-colors"
              style={
                primaryView === view.id
                  ? {
                      backgroundColor: 'var(--md-sys-color-primary-container)',
                      color: 'var(--md-sys-color-on-primary-container)',
                    }
                  : { color: 'var(--md-sys-color-on-surface-variant)' }
              }
            >
              {view.label}
            </button>
          ))}
        </div>

        <span className="font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
          {primaryView === 'compute'
            ? 'Throughput, latency & kernel baselines'
            : 'Recall@K, NDCG@10, MRR, rerank deltas & buffer memory'}
        </span>
      </div>

      {/* TOP SUMMARY STRIP (COMPUTE MATRIX) */}
      {primaryView === 'compute' && (
      <MagicBentoCard className="min-w-0 space-y-3 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
              HEAD-TO-HEAD // {HEAD_TO_HEAD_T4_META.gpu} ({HEAD_TO_HEAD_T4_META.commit})
            </div>
            <h3 className="text-base font-black tracking-tight uppercase">
              EmbedRoute (Vulkan, Zero CUDA) vs. vLLM &amp; Infinity
            </h3>
          </div>
          <Badge tone="ok">+39.2% vs vLLM · 2.60x vs Infinity</Badge>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b opacity-70" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                <th className="py-2 pr-4">Backend</th>
                <th className="py-2 pr-4">Runtime / Precision</th>
                <th className="py-2 pr-4 text-right">Cold (s)</th>
                <th className="py-2 pr-4 text-right">req/s</th>
                <th className="py-2 pr-4 text-right">vec/s</th>
                <th className="py-2 pr-4 text-right">p50 (ms)</th>
                <th className="py-2 text-right">p99 (ms)</th>
              </tr>
            </thead>
            <tbody>
              {HEAD_TO_HEAD_T4.map((row) => (
                <tr
                  key={row.id}
                  className="border-b"
                  style={{
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)',
                    backgroundColor: row.id === 'er-f16_hw'
                      ? 'color-mix(in srgb, var(--md-sys-color-primary-container) 35%, transparent)'
                      : undefined,
                  }}
                >
                  <td className="py-2 pr-4 font-bold">{row.backend}</td>
                  <td className="py-2 pr-4 opacity-85">{row.runtime}</td>
                  <td className="py-2 pr-4 text-right tabular-nums">
                    {row.coldStartS.toFixed(2)}
                    {row.coldStartNote ? <span className="block text-[10px] opacity-65">{row.coldStartNote}</span> : null}
                  </td>
                  <td className="py-2 pr-4 text-right tabular-nums">{row.reqPerSec.toFixed(1)}</td>
                  <td className="py-2 pr-4 text-right font-bold tabular-nums">{row.vecPerSec.toFixed(1)}</td>
                  <td className="py-2 pr-4 text-right tabular-nums">{row.p50Ms.toFixed(2)}</td>
                  <td className="py-2 text-right tabular-nums">{row.p99Ms.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="font-mono text-[10.5px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
          Workload: {HEAD_TO_HEAD_T4_META.workload} · Driver {HEAD_TO_HEAD_T4_META.driver}. TEI pending Docker GPU host.
        </p>
      </MagicBentoCard>
      )}

      {primaryView === 'compute' && (
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>RTX 4050 Laptop (DX12)</span>
            <Badge tone="ok">162.66x</Badge>
          </div>
          <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
            <CountUp to={2066.3} decimals={1} suffix=" vec/s" />
          </div>
          <div className="mt-0.5 font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            batch=32 f16_packed · 15.98 ms p50
          </div>
        </MagicBentoCard>

        <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>Intel(R) Graphics (DX12)</span>
            <Badge tone="info">7.71x</Badge>
          </div>
          <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
            <CountUp to={170.8} decimals={1} suffix=" vec/s" />
          </div>
          <div className="mt-0.5 font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            batch=32 f16_packed · 187.43 ms p50
          </div>
        </MagicBentoCard>

        <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>GeForce MX450 (Vulkan)</span>
            <Badge tone="warn">22.50x</Badge>
          </div>
          <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-ext-warn)' }}>
            <CountUp to={390.5} decimals={1} suffix=" vec/s" />
          </div>
          <div className="mt-0.5 font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            batch=32 f16_hw · 81.86 ms p50
          </div>
        </MagicBentoCard>

        <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>Live Memory</span>
            <Badge tone={primaryNv ? 'ok' : 'neutral'}>
              {gpuStatus?.telemetry_source ?? 'connecting'}
            </Badge>
          </div>
          <div className="mt-1 font-mono text-2xl font-black tabular-nums">
            {primaryNv?.memory_used_mb !== null && primaryNv?.memory_used_mb !== undefined ? (
              <span>
                {primaryNv.memory_used_mb.toFixed(0)}
                <span className="ml-1 text-xs font-semibold opacity-70">
                  / {primaryNv.memory_total_mb?.toFixed(0) ?? '?'} MiB
                </span>
              </span>
            ) : latestSample?.processRssMb !== null && latestSample?.processRssMb !== undefined ? (
              <span>
                {latestSample.processRssMb.toFixed(0)}
                <span className="ml-1 text-xs font-semibold opacity-70">MB RSS</span>
              </span>
            ) : (
              <span className="text-lg opacity-70">-</span>
            )}
          </div>
          <div className="mt-0.5 truncate font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            {gpuStatus ? `${gpuStatus.active_adapter} · PID ${gpuStatus.pid}` : 'Awaiting /v1/studio/gpu-status'}
          </div>
        </MagicBentoCard>
      </section>
      )}

      {/* LIVE BENCHMARK RUNNER */}
      <MagicBentoCard className="min-w-0 space-y-4 p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {primaryView === 'compute' ? (
              <BoltIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
            ) : (
              <BenchmarksIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
            )}
            <h2 className="text-sm font-black tracking-tight uppercase">
              {primaryView === 'compute'
                ? 'Run Live GPU Benchmark'
                : 'Run Live Retrieval Quality Benchmark'}
            </h2>
          </div>
          <span className="font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            Watch live telemetry ramp up below while benchmarks execute (0.75s sampling)
          </span>
        </div>

        <div
          className={
            primaryView === 'compute'
              ? 'grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1.15fr)_minmax(0,0.85fr)_6.5rem_auto]'
              : 'grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1.15fr)_minmax(0,0.9fr)_6rem_6rem_auto]'
          }
        >
          <div className="min-w-0">
            <label htmlFor="bench-adapter-select" className="mb-1.5 block text-xs font-medium" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Target GPU Adapter
            </label>
            <select
              id="bench-adapter-select"
              value={adapterSelector}
              onChange={(e) => setAdapterSelector(e.target.value)}
              className="m3-input px-3 py-2 font-mono text-xs"
            >
              <option value="">
                Auto (server default{gpuStatus ? `: ${gpuStatus.active_adapter}` : ''})
              </option>
              {(gpuStatus?.adapters ?? []).map((ad) => (
                <option key={`${ad.index}-${ad.backend}`} value={ad.selector}>
                  [{ad.index}] {ad.name} · {ad.backend} ({ad.device_type}
                  {ad.supports_shader_f16 ? ' · F16' : ''})
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0">
            <label htmlFor="bench-model-select" className="mb-1.5 block text-xs font-medium" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Target Checkpoint
            </label>
            <select
              id="bench-model-select"
              value={selectedModelPath}
              onChange={(e) => setSelectedModelPath(e.target.value)}
              className="m3-input px-3 py-2 font-mono text-xs"
            >
              {modelsOnDisk.length === 0 ? (
                <option value="">No local checkpoints discovered</option>
              ) : (
                modelsOnDisk.map((m) => (
                  <option key={m.model_path} value={m.model_path}>
                    {m.name} [{m.kind} · {m.arch}] ({m.size_mb.toFixed(1)} MB)
                  </option>
                ))
              )}
            </select>
          </div>

          {primaryView === 'compute' ? (
            <div className="min-w-0">
              <label htmlFor="bench-batches-input" className="mb-1.5 block text-xs font-medium" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                {isVision ? 'Batch Size (ViT)' : 'Batch Sizes'}
              </label>
              <input
                id="bench-batches-input"
                value={isVision ? '1' : batchesInput}
                disabled={isVision}
                onChange={(e) => setBatchesInput(e.target.value)}
                className="m3-input px-3 py-2 font-mono text-xs disabled:opacity-60"
              />
            </div>
          ) : (
            <>
              <div className="min-w-0">
                <label htmlFor="bench-rerank-select" className="mb-1.5 block text-xs font-medium" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                  Rerank Strategy
                </label>
                <select
                  id="bench-rerank-select"
                  value={rerankStrategy}
                  onChange={(e) => setRerankStrategy(e.target.value as RetrievalRerankStrategy)}
                  className="m3-input px-3 py-2 font-mono text-xs"
                >
                  {RERANK_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="min-w-0">
                <label htmlFor="bench-rerank-topk-input" className="mb-1.5 block text-xs font-medium" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                  Rerank top_k
                </label>
                <input
                  id="bench-rerank-topk-input"
                  type="number"
                  min={1}
                  max={1000}
                  value={rerankTopK}
                  disabled={rerankStrategy === 'none'}
                  onChange={(e) => setRerankTopK(Number(e.target.value) || 20)}
                  className="m3-input px-3 py-2 font-mono text-xs tabular-nums disabled:opacity-60"
                />
              </div>
            </>
          )}

          <div className="min-w-0">
            <label htmlFor="bench-iters-input" className="mb-1.5 block text-xs font-medium" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Iterations
            </label>
            <input
              id="bench-iters-input"
              type="number"
              min={1}
              max={primaryView === 'retrieval' ? 10 : 50}
              value={iters}
              onChange={(e) => setIters(Number(e.target.value) || 5)}
              className="m3-input px-3 py-2 font-mono text-xs tabular-nums"
            />
          </div>

          <div className="flex flex-wrap items-end gap-2">
            {primaryView === 'compute' ? (
              <Magnet strength={0.14}>
                <Button
                  variant="primary"
                  onClick={() => void handleRunMatrix()}
                  disabled={busy || !online}
                  title={
                    !online
                      ? 'Server offline — waiting to reconnect'
                      : busy
                        ? 'A benchmark run is already in progress'
                        : undefined
                  }
                >
                  {runningMatrix ? <M3CircularProgress /> : <PlayIcon className="h-4 w-4" />}
                  <span>{runningMatrix ? 'Running...' : 'Run Matrix'}</span>
                </Button>
              </Magnet>
            ) : (
              <Magnet strength={0.14}>
                <Button
                  variant="primary"
                  onClick={() => void handleRunRetrieval()}
                  disabled={busy || !online || isVision}
                  title={
                    !online
                      ? 'Server offline — waiting to reconnect'
                      : isVision
                        ? 'Retrieval benchmarks require a text embedding checkpoint'
                        : busy
                          ? 'A benchmark run is already in progress'
                          : undefined
                  }
                >
                  {runningRetrieval ? <M3CircularProgress /> : <BenchmarksIcon className="h-4 w-4" />}
                  <span>{runningRetrieval ? 'Measuring...' : 'Run Retrieval'}</span>
                </Button>
              </Magnet>
            )}
            {(!online || (primaryView === 'retrieval' && isVision)) && (
              <span
                className="font-mono text-[10.5px]"
                style={{ color: 'var(--md-sys-color-error)' }}
              >
                {!online
                  ? 'Offline — reconnecting…'
                  : 'Select a text checkpoint for retrieval'}
              </span>
            )}
          </div>
        </div>

        <div
          className="flex flex-wrap items-center justify-between gap-3 border-t pt-3"
          style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Precisions:
            </span>
            {RUNNER_PRECISIONS.map((p) => (
              <M3FilterChip
                key={p}
                label={p}
                selected={precisions.includes(p)}
                onClick={() => togglePrecision(p)}
              />
            ))}
          </div>

          <M3Switch
            checked={includeCpu}
            onChange={setIncludeCpu}
            label="Include CPU Golden Reference"
          />
        </div>
      </MagicBentoCard>

      {/* WINDOWS TASK MANAGER-STYLE LIVE GPU TELEMETRY */}
      <TaskManagerGpuMonitor
        gpuStatus={gpuStatus}
        samples={samples}
        busy={busy}
        monitorLive={monitorLive}
        onToggleMonitor={setMonitorLive}
        onSampleNow={() => void pollGpuStatus()}
      />

      {/* LATEST LIVE RUN RESULTS */}
      {primaryView === 'compute' && report && (
        <section className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Your Peak Throughput
              </div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                <CountUp to={maxVecPerSec} decimals={1} suffix=" vec/s" />
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Your Best Speedup vs CPU
              </div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
                {bestSpeedup > 0 ? <CountUp to={bestSpeedup} decimals={2} suffix="x" /> : '-'}
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Your Peak Cosine Parity
              </div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums">
                {bestCosine > 0 ? bestCosine.toFixed(5) : '-'}
              </div>
            </MagicBentoCard>
          </div>

          <MagicBentoCard className="min-w-0 space-y-4 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <BenchmarksIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
                <Badge tone="tertiary">
                  Your Live Run · {report.adapter} · {report.model} ({report.dim}d)
                </Badge>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button size="sm" variant="tonal" onClick={() => void copyText(report.markdown, 'Markdown table')}>
                  <CopyIcon className="h-3.5 w-3.5" />
                  Copy Markdown
                </Button>
                <Button size="sm" variant="outlined" onClick={() => downloadJson(report, 'embedroute-benchmark.json')}>
                  <DownloadIcon className="h-3.5 w-3.5" />
                  Export JSON
                </Button>
              </div>
            </div>

            <div
              className="overflow-x-auto rounded-xl border"
              style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
              tabIndex={0}
            >
              <table className="w-full border-collapse text-left font-mono text-xs">
                <caption className="visually-hidden">Hardware benchmark throughput and latency</caption>
                <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                  <tr>
                    <th scope="col" className="px-3 py-2.5">Precision</th>
                    <th scope="col" className="px-3 py-2.5">Batch</th>
                    <th scope="col" className="px-3 py-2.5">p50</th>
                    <th scope="col" className="px-3 py-2.5">p95</th>
                    <th scope="col" className="px-3 py-2.5">Throughput (vec/s)</th>
                    <th scope="col" className="px-3 py-2.5">vs CPU</th>
                    <th scope="col" className="px-3 py-2.5">Cosine</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                  {report.rows.map((r, idx) => (
                    <tr key={idx}>
                      <td className="px-3 py-2 font-semibold">{r.precision}</td>
                      <td className="px-3 py-2 tabular-nums">{r.batch_size}</td>
                      <td className="px-3 py-2 tabular-nums">{r.p50_ms.toFixed(2)} ms</td>
                      <td className="px-3 py-2 tabular-nums">{r.p95_ms.toFixed(2)} ms</td>
                      <td className="px-3 py-2">
                        <div className="flex items-center gap-2.5">
                          <span className="w-16 tabular-nums">{r.vec_per_sec.toFixed(1)}</span>
                          <div className="w-28">
                            <M3LinearProgress value={r.vec_per_sec / maxVecPerSec} />
                          </div>
                        </div>
                      </td>
                      <td className="px-3 py-2 tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
                        {r.speedup_vs_cpu ? `${r.speedup_vs_cpu.toFixed(2)}x` : '-'}
                      </td>
                      <td className="px-3 py-2 tabular-nums">
                        {r.cosine_similarity ? r.cosine_similarity.toFixed(5) : '-'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </MagicBentoCard>
        </section>
      )}

      {/* VERIFIED BENCHMARK COMPARISON EXPLORER */}
      {primaryView === 'compute' && (
      <section className="space-y-4">
        <MagicBentoCard className="p-4 sm:p-5">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Verified benchmark explorer tabs">
              {(
                [
                  { id: 'throughput', label: 'Throughput & Latency' },
                  { id: 'kernels', label: 'Kernel Microbenches' },
                  { id: 'tables', label: 'Verified Tables' },
                ] as const
              ).map((tab) => (
                <Button
                  key={tab.id}
                  size="sm"
                  role="tab"
                  aria-selected={activeTab === tab.id}
                  variant={activeTab === tab.id ? 'primary' : 'tonal'}
                  onClick={() => setActiveTab(tab.id)}
                >
                  {tab.label}
                </Button>
              ))}
            </div>

            {activeTab === 'throughput' && (
              <div className="flex flex-wrap items-center gap-2">
                <div className="inline-flex rounded-xl border p-0.5 font-mono text-[10.5px]" style={{ borderColor: 'var(--md-sys-color-outline-variant)', backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}>
                  {([1, 8, 32] as const).map((bs) => (
                    <button
                      key={bs}
                      type="button"
                      onClick={() => setBatchSize(bs)}
                      className="cursor-pointer rounded-lg px-2.5 py-1 font-bold"
                      style={
                        batchSize === bs
                          ? { backgroundColor: 'var(--md-sys-color-primary-container)', color: 'var(--md-sys-color-on-primary-container)' }
                          : { color: 'var(--md-sys-color-on-surface-variant)' }
                      }
                    >
                      B{bs}
                    </button>
                  ))}
                </div>

                <div className="inline-flex rounded-xl border p-0.5 font-mono text-[10.5px]" style={{ borderColor: 'var(--md-sys-color-outline-variant)', backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}>
                  {(['both', 'vulkan', 'dx12'] as const).map((bk) => (
                    <button
                      key={bk}
                      type="button"
                      onClick={() => setBackendFilter(bk)}
                      className="cursor-pointer rounded-lg px-2.5 py-1 font-bold uppercase"
                      style={
                        backendFilter === bk
                          ? { backgroundColor: 'var(--md-sys-color-secondary-container)', color: 'var(--md-sys-color-on-secondary-container)' }
                          : { color: 'var(--md-sys-color-on-surface-variant)' }
                      }
                    >
                      {bk}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {activeTab === 'throughput' && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t pt-3" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)' }}>
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 font-mono text-[10.5px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                  Hardware:
                </span>
                {VERIFIED_DEVICES.map((d) => (
                  <M3FilterChip
                    key={d.id}
                    label={d.shortName}
                    selected={selectedDevices.includes(d.id)}
                    onClick={() => toggleDevice(d.id)}
                  />
                ))}
              </div>
              <M3Switch checked={hideCpuLatency} onChange={setHideCpuLatency} label="GPU-only latency scale" />
            </div>
          )}
        </MagicBentoCard>

        {activeTab === 'throughput' && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              <MagicBentoCard className="min-w-0 space-y-3 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                      THROUGHPUT // BATCH = {batchSize}
                    </div>
                    <h3 className="text-base font-black tracking-tight uppercase">
                      Vectors per Second (vec/s)
                    </h3>
                  </div>
                  <Badge>Higher is better</Badge>
                </div>
                <GroupedBarChart
                  categories={PRECISION_ORDER}
                  series={throughputSeries}
                  unit=" vec/s"
                  ariaLabel={`Throughput comparison at batch size ${batchSize}`}
                />
              </MagicBentoCard>

              <MagicBentoCard className="min-w-0 space-y-3 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                      MEDIAN LATENCY // BATCH = {batchSize}
                    </div>
                    <h3 className="text-base font-black tracking-tight uppercase">
                      p50 Latency (ms)
                    </h3>
                  </div>
                  <Badge tone="ok">Lower is better</Badge>
                </div>
                <GroupedBarChart
                  categories={latencyCategories}
                  series={latencySeries}
                  unit=" ms"
                  ariaLabel={`p50 latency comparison at batch size ${batchSize}`}
                />
              </MagicBentoCard>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <MagicBentoCard className="min-w-0 space-y-3 p-5 lg:col-span-7">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-black tracking-tight uppercase">
                    Peak Speedup vs CPU (Batch = {batchSize})
                  </h3>
                  <Badge tone="ok">Relative to cpu_f32</Badge>
                </div>
                <HorizontalSpeedupChart items={peakSpeedupItems} />
              </MagicBentoCard>

              <MagicBentoCard className="min-w-0 space-y-3 p-5 lg:col-span-5">
                <h3 className="text-sm font-black tracking-tight uppercase">Hardware Insights</h3>
                <div className="space-y-2.5 text-xs">
                  {VERIFIED_DEVICES.filter((d) => selectedDevices.includes(d.id)).map((dev) => (
                    <div
                      key={dev.id}
                      className="rounded-xl border p-3"
                      style={{
                        backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
                      }}
                    >
                      <div className="mb-1 flex flex-wrap items-center justify-between gap-1 font-mono text-[11px] font-bold">
                        <span style={{ color: dev.colorVar }}>{dev.shortName}</span>
                        <span className="opacity-70">{dev.vramLabel}</span>
                      </div>
                      <p className="leading-relaxed" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                        {dev.takeaways[0]}
                      </p>
                    </div>
                  ))}
                </div>
              </MagicBentoCard>
            </div>
          </div>
        )}

        {activeTab === 'kernels' && (
          <div className="space-y-4">
            <MagicBentoCard className="min-w-0 space-y-4 p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                    CRITERION KERNELS // VULKAN
                  </div>
                  <h3 className="text-base font-black tracking-tight uppercase">
                    {activeKernelDevice.fullName}
                  </h3>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {VERIFIED_DEVICES.map((d) => (
                    <M3FilterChip
                      key={d.id}
                      label={d.shortName}
                      selected={kernelDevice === d.id}
                      onClick={() => setKernelDevice(d.id)}
                    />
                  ))}
                </div>
              </div>

              <HorizontalSpeedupChart
                items={activeKernelDevice.kernels
                  .filter((k) => k.speedup !== null && k.gpu !== null)
                  .map((k) => ({
                    id: k.id,
                    label: k.label,
                    value: k.speedup!,
                    detail: `${k.cpu !== null ? `${k.cpu} -> ` : ''}${k.gpu} ${k.unit}`,
                  }))}
              />
            </MagicBentoCard>

            <MagicBentoCard className="min-w-0 space-y-3 p-5">
              <h3 className="text-sm font-black tracking-tight uppercase">
                Kernel Latency Breakdown ({activeKernelDevice.shortName})
              </h3>
              <div className="overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                <table className="w-full border-collapse text-left font-mono text-xs">
                  <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                    <tr>
                      <th className="px-3 py-2.5">Workload</th>
                      <th className="px-3 py-2.5 text-right">CPU Golden</th>
                      <th className="px-3 py-2.5 text-right">wgpu GPU</th>
                      <th className="px-3 py-2.5 text-right">Speedup</th>
                      <th className="px-3 py-2.5">Note</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                    {activeKernelDevice.kernels.map((k) => (
                      <tr key={k.id}>
                        <td className="px-3 py-2 font-semibold">{k.label}</td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {k.cpu !== null ? `${k.cpu.toFixed(2)} ${k.unit}` : 'n/a'}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {k.gpu !== null ? `${k.gpu.toFixed(2)} ${k.unit}` : 'n/a'}
                        </td>
                        <td
                          className="px-3 py-2 text-right font-bold tabular-nums"
                          style={{
                            color:
                              k.speedup === null
                                ? 'var(--md-sys-color-on-surface-variant)'
                                : k.speedup < 1
                                  ? 'var(--md-sys-color-error)'
                                  : 'var(--md-ext-success)',
                          }}
                        >
                          {k.speedup !== null ? `${k.speedup.toFixed(2)}x` : 'n/a'}
                        </td>
                        <td className="px-3 py-2 opacity-75">{k.note ?? '-'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </MagicBentoCard>
          </div>
        )}

        {activeTab === 'tables' && (
          <MagicBentoCard className="min-w-0 space-y-4 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {VERIFIED_DEVICES.map((d) => (
                  <M3FilterChip
                    key={d.id}
                    label={d.shortName}
                    selected={tableDevice === d.id}
                    onClick={() => setTableDevice(d.id)}
                  />
                ))}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {activeTableDevice.supportsBackends.map((bk) => (
                  <Button
                    key={bk}
                    size="sm"
                    variant={effectiveTableBackend === bk ? 'primary' : 'outlined'}
                    onClick={() => setTableBackend(bk)}
                  >
                    {bk.toUpperCase()}
                  </Button>
                ))}
              </div>
            </div>

            <div className="rounded-xl border p-3 font-mono text-[11px]" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)', backgroundColor: 'var(--md-sys-color-surface-container-lowest)', color: 'var(--md-sys-color-on-surface-variant)' }}>
              {activeTableDevice.fullName} · {activeTableDevice.driver} · {activeTableDevice.f16SupportNote}
            </div>

            <div className="overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
              <table className="w-full border-collapse text-left font-mono text-xs">
                <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                  <tr>
                    <th className="px-3 py-2.5">Precision</th>
                    <th className="px-3 py-2.5 text-right">Batch</th>
                    <th className="px-3 py-2.5 text-right">p50 (ms)</th>
                    <th className="px-3 py-2.5 text-right">p95 (ms)</th>
                    <th className="px-3 py-2.5 text-right">Throughput</th>
                    <th className="px-3 py-2.5 text-right">vs CPU</th>
                    <th className="px-3 py-2.5 text-right">Cosine</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                  {(activeTableDevice.matrix[effectiveTableBackend] ?? []).map((r, idx) => (
                    <tr key={`${r.precision}-${r.batchSize}-${idx}`}>
                      <td className="px-3 py-2 font-semibold">
                        {r.precision}
                        {r.note && <span className="ml-1.5 text-[10px] opacity-65">({r.note})</span>}
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.batchSize}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.p50Ms.toFixed(2)}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.p95Ms.toFixed(2)}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.vecPerSec.toFixed(1)} vec/s</td>
                      <td className="px-3 py-2 text-right font-bold tabular-nums" style={{ color: r.speedupVsCpu > 1 ? 'var(--md-ext-success)' : undefined }}>
                        {r.speedupVsCpu.toFixed(2)}x
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.cosine.toFixed(5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {activeTableDevice.warmedSingle.length > 0 && (
              <div className="space-y-2 pt-2">
                <h4 className="font-mono text-xs font-bold uppercase">
                  Single-Request Parity, Routing &amp; Warmed Latency
                </h4>
                <div className="overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                  <table className="w-full border-collapse text-left font-mono text-xs">
                    <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                      <tr>
                        <th className="px-3 py-2">Precision</th>
                        <th className="px-3 py-2 text-right">Verify Cos</th>
                        <th className="px-3 py-2 text-right">Max Diff</th>
                        <th className="px-3 py-2">Route Accuracy</th>
                        <th className="px-3 py-2 text-right">Warmed p50</th>
                        <th className="px-3 py-2 text-right">Single vec/s</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                      {activeTableDevice.warmedSingle.map((w) => (
                        <tr key={w.precision}>
                          <td className="px-3 py-2 font-semibold">{w.precision}</td>
                          <td className="px-3 py-2 text-right tabular-nums">{w.verifyCosine.toFixed(5)}</td>
                          <td className="px-3 py-2 text-right tabular-nums">{w.maxAbsDiff}</td>
                          <td className="px-3 py-2">{w.routeAccuracy ?? '—'}</td>
                          <td className="px-3 py-2 text-right tabular-nums">
                            {w.warmedP50Ms !== undefined ? `${w.warmedP50Ms.toFixed(2)} ms` : '—'}
                          </td>
                          <td className="px-3 py-2 text-right tabular-nums">
                            {w.vecPerSec !== undefined ? `${w.vecPerSec.toFixed(1)}` : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </MagicBentoCard>
        )}
      </section>
      )}

      {/* RETRIEVAL QUALITY VIEW */}
      {primaryView === 'retrieval' && (
        <section className="space-y-4">
          {retrievalReport && retrievalSummary && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
                  <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Peak Live MRR
                  </div>
                  <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                    {retrievalSummary.bestMrr.toFixed(3)}
                  </div>
                </MagicBentoCard>
                <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
                  <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Peak Live NDCG@10
                  </div>
                  <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
                    {retrievalSummary.bestNdcg10.toFixed(3)}
                  </div>
                </MagicBentoCard>
                <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
                  <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Peak Throughput
                  </div>
                  <div className="mt-1 font-mono text-2xl font-black tabular-nums">
                    {retrievalSummary.bestQps.toFixed(1)} q/s
                  </div>
                </MagicBentoCard>
                <MagicBentoCard className="chamfer-corner-sm min-w-0 p-4">
                  <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    {retrievalSummary.bestMrrDelta !== null ? 'Best Stage Delta' : 'Peak VRAM Est.'}
                  </div>
                  <div className="mt-1 font-mono text-2xl font-black tabular-nums">
                    {retrievalSummary.bestMrrDelta !== null
                      ? `${formatSignedDelta(retrievalSummary.bestMrrDelta)} MRR`
                      : formatBytesCompact(retrievalSummary.peakVramBytes)}
                  </div>
                </MagicBentoCard>
              </div>

              <MagicBentoCard className="min-w-0 space-y-4 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <BenchmarksIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
                    <Badge tone="tertiary">
                      Live Retrieval · {retrievalReport.adapter} · {retrievalReport.model} ({retrievalReport.dim}d)
                    </Badge>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Button
                      size="sm"
                      variant="tonal"
                      onClick={() => void copyText(retrievalReport.markdown, 'Retrieval Markdown')}
                    >
                      <CopyIcon className="h-3.5 w-3.5" />
                      Copy Markdown
                    </Button>
                    <Button
                      size="sm"
                      variant="outlined"
                      onClick={() => downloadJson(retrievalReport, 'embedroute-retrieval-benchmark.json')}
                    >
                      <DownloadIcon className="h-3.5 w-3.5" />
                      Export JSON
                    </Button>
                  </div>
                </div>

                <div
                  className="overflow-x-auto rounded-xl border"
                  style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
                  tabIndex={0}
                >
                  <table className="w-full border-collapse text-left font-mono text-xs">
                    <caption className="visually-hidden">Live retrieval quality, stage deltas, latency, throughput, and memory breakdown</caption>
                    <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                      <tr>
                        <th scope="col" className="px-3 py-2.5">Precision</th>
                        <th scope="col" className="px-3 py-2.5">Mode / Rerank</th>
                        <th scope="col" className="px-3 py-2.5 text-right">R@1</th>
                        <th scope="col" className="px-3 py-2.5 text-right">R@5</th>
                        <th scope="col" className="px-3 py-2.5 text-right">R@10</th>
                        <th scope="col" className="px-3 py-2.5 text-right">NDCG@10</th>
                        <th scope="col" className="px-3 py-2.5 text-right">MRR</th>
                        <th scope="col" className="px-3 py-2.5">Stage Deltas</th>
                        <th scope="col" className="px-3 py-2.5 text-right">p50 / p95</th>
                        <th scope="col" className="px-3 py-2.5 text-right">q/s</th>
                        <th scope="col" className="px-3 py-2.5 text-right">weight_bytes</th>
                        <th scope="col" className="px-3 py-2.5 text-right">index_bytes</th>
                        <th scope="col" className="px-3 py-2.5 text-right">scratch_bytes</th>
                        <th scope="col" className="px-3 py-2.5 text-right">kv_cache_bytes</th>
                        <th scope="col" className="px-3 py-2.5 text-right">process_rss_bytes</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                      {retrievalReport.rows.map((r, idx) => {
                        const rerankStages = (r.stages ?? []).slice(1);
                        return (
                          <tr key={`${idx}-${r.backend}-${r.precision}-${r.mode}`}>
                            <td className="px-3 py-2">
                              <div className="font-semibold">{r.precision}</div>
                              <div className="text-[10px] opacity-70">{r.backend}</div>
                            </td>
                            <td className="px-3 py-2">
                              <div>{r.mode}</div>
                              {r.rerank && r.rerank !== 'none' && (
                                <div className="mt-0.5 flex flex-wrap items-center gap-1">
                                  <Badge tone="info">
                                    {rerankLabel(r.rerank)}
                                    {r.rerank_top_k ? ` @${r.rerank_top_k}` : ''}
                                  </Badge>
                                </div>
                              )}
                            </td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.recall_at_1.toFixed(3)}</td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.recall_at_5.toFixed(3)}</td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.recall_at_10.toFixed(3)}</td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.ndcg_at_10.toFixed(3)}</td>
                            <td className="px-3 py-2 text-right font-semibold tabular-nums">{r.mrr.toFixed(3)}</td>
                            <td className="px-3 py-2">
                              {rerankStages.length > 0 ? (
                                <div className="flex flex-col gap-1">
                                  {rerankStages.map((st) => (
                                    <div key={st.stage} className="flex flex-wrap items-center gap-1">
                                      <Badge tone={deltaTone(st.delta_vs_first_stage.mrr)}>
                                        {formatSignedDelta(st.delta_vs_first_stage.mrr)} MRR
                                      </Badge>
                                      <Badge tone={deltaTone(st.delta_vs_first_stage.ndcg_at_10)}>
                                        {formatSignedDelta(st.delta_vs_first_stage.ndcg_at_10)} NDCG
                                      </Badge>
                                      <span
                                        className="text-[10px] opacity-70"
                                        title={`${st.stage}: p50 ${st.p50_ms.toFixed(2)} ms · p95 ${st.p95_ms.toFixed(2)} ms`}
                                      >
                                        {st.p50_ms.toFixed(2)} ms
                                      </span>
                                    </div>
                                  ))}
                                </div>
                              ) : (
                                <Badge tone="neutral">stage1</Badge>
                              )}
                            </td>
                            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                              {r.p50_ms.toFixed(2)} / {r.p95_ms.toFixed(2)} ms
                            </td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.queries_per_sec.toFixed(1)}</td>
                            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                              {formatBytesCompact(r.weight_bytes)}
                            </td>
                            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                              {formatBytesCompact(r.index_bytes)}
                            </td>
                            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                              {formatBytesCompact(r.scratch_bytes)}
                            </td>
                            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                              {formatBytesCompact(r.kv_cache_bytes)}
                            </td>
                            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                              {formatBytesCompact(r.process_rss_bytes)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </MagicBentoCard>

              <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                <MagicBentoCard className="min-w-0 space-y-3 p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                        LIVE QUALITY // {retrievalReport.model}
                      </div>
                      <h3 className="text-base font-black tracking-tight uppercase">
                        Recall@K, NDCG@10 &amp; MRR
                      </h3>
                    </div>
                    <Badge tone="ok">Higher is better</Badge>
                  </div>
                  <GroupedBarChart
                    categories={['Recall@1', 'Recall@5', 'Recall@10', 'NDCG@10', 'MRR']}
                    series={liveRetrievalQualitySeries}
                    ariaLabel="Live retrieval quality metrics across precisions and modes"
                    valueFormatter={(v) => v.toFixed(3)}
                    maxValue={1}
                  />
                </MagicBentoCard>

                <MagicBentoCard className="min-w-0 space-y-4 p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                        LIVE MEMORY BREAKDOWN
                      </div>
                      <h3 className="text-base font-black tracking-tight uppercase">
                        Weights, Index, Scratch &amp; KV Cache
                      </h3>
                    </div>
                    <Badge>Bytes by Buffer</Badge>
                  </div>
                  <MemoryBreakdownBars items={liveRetrievalMemoryItems} />
                </MagicBentoCard>
              </div>
            </div>
          )}

          {/* VERIFIED RETRIEVAL & FOOTPRINT BASELINES */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <MagicBentoCard className="min-w-0 space-y-4 p-5">
              <div>
                <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                  VRAM FOOTPRINT // bge-small-en-v1.5
                </div>
                <h3 className="text-base font-black tracking-tight uppercase">
                  GPU Weight Compression
                </h3>
              </div>
              <WeightFootprintBars items={WEIGHT_FOOTPRINT_POINTS} />
              <p className="font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                i8_packed cuts resident weight buffers from 126.46 MB to 65.71 MB while keeping cosine similarity at 0.99985 and 100% route accuracy.
              </p>
            </MagicBentoCard>

            <MagicBentoCard className="min-w-0 space-y-3 p-5">
              <div>
                <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                  QUALITY METRICS // i8_packed (16 docs, 8 queries)
                </div>
                <h3 className="text-base font-black tracking-tight uppercase">
                  Dense vs IVF vs Hybrid Retrieval
                </h3>
              </div>
              <GroupedBarChart
                categories={['Recall@1', 'Recall@5', 'Recall@10', 'NDCG@10', 'MRR']}
                series={retrievalQualitySeries}
                ariaLabel="Retrieval quality metrics comparing dense, IVF, and hybrid modes"
                valueFormatter={(v) => v.toFixed(3)}
                maxValue={1}
              />
            </MagicBentoCard>
          </div>

          <MagicBentoCard className="min-w-0 space-y-3 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-mono text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
                  BEIR SCIFACT 500x50 // NVIDIA MX450 (DX12)
                </div>
                <h3 className="text-base font-black tracking-tight uppercase">
                  Quantization Retrieval Parity
                </h3>
              </div>
              <Badge tone="ok">f16 exact parity · i4 2.27x smaller</Badge>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs">
                <thead>
                  <tr className="border-b opacity-70" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                    <th className="py-2 pr-4">Precision</th>
                    <th className="py-2 pr-4 text-right">Weights (MB)</th>
                    <th className="py-2 pr-4 text-right">Dense R@10</th>
                    <th className="py-2 pr-4 text-right">Dense NDCG@10</th>
                    <th className="py-2 pr-4 text-right">Hybrid R@10</th>
                    <th className="py-2 text-right">Hybrid NDCG@10</th>
                  </tr>
                </thead>
                <tbody>
                  {SCIFACT_500X50_PARITY.map((row) => (
                    <tr
                      key={row.precision}
                      className="border-b"
                      style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}
                    >
                      <td className="py-2 pr-4 font-bold">{row.precision}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{row.weightsMb.toFixed(2)}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{row.denseR10.toFixed(3)}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{row.denseNdcg10.toFixed(3)}</td>
                      <td className="py-2 pr-4 text-right tabular-nums">{row.hybridR10.toFixed(3)}</td>
                      <td className="py-2 text-right tabular-nums">{row.hybridNdcg10.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </MagicBentoCard>

          <MagicBentoCard className="min-w-0 space-y-3 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-black tracking-tight uppercase">
                Dense Retrieval Throughput (q/s)
              </h3>
              <Badge tone="ok">RTX 4050 vs Intel iGPU{retrievalReport ? ' + Live Run' : ''}</Badge>
            </div>
            <GroupedBarChart
              categories={PRECISION_ORDER}
              series={retrievalQpsSeries}
              unit=" q/s"
              ariaLabel="Retrieval queries per second across hardware and precisions"
            />
          </MagicBentoCard>
        </section>
      )}
    </div>
  );
}
