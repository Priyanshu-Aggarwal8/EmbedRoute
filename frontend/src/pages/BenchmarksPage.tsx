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
import type {
  GroupedBarSeries,
  MemoryBreakdownItem,
} from '@/components/benchmarks/BenchmarkCharts';
import { BenchmarkOverviewTab } from '@/components/benchmarks/BenchmarkOverviewTab';
import {
  BenchmarkRunnerTab,
  type RunnerMode,
} from '@/components/benchmarks/BenchmarkRunnerTab';
import {
  HardwareExplorerTab,
  type BackendFilter,
  type ExplorerSubTab,
} from '@/components/benchmarks/HardwareExplorerTab';
import {
  TaskManagerGpuMonitor,
  type GpuMonitorSample,
} from '@/components/benchmarks/TaskManagerGpuMonitor';
import { Badge, PageHeader } from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import {
  BENCHMARK_META,
  PRECISION_ORDER,
  VERIFIED_DEVICES,
  type BackendKey,
  type VerifiedDeviceId,
} from '@/data/verifiedBenchmarks';

type PageTab = 'overview' | 'run' | 'explorer' | 'gpu';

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

  const [pageTab, setPageTab] = useState<PageTab>('overview');
  const [runnerMode, setRunnerMode] = useState<RunnerMode>('compute');
  const [adapterSelector, setAdapterSelector] = useState('');
  const [precisions, setPrecisions] = useState<PrecisionChoice[]>([
    'f32',
    'f16',
    'f16_hw',
    'i8',
    'i4',
    'q4_k',
  ]);
  const [batchesInput, setBatchesInput] = useState('1, 8, 32');
  const [iters, setIters] = useState(5);
  const [includeCpu, setIncludeCpu] = useState(true);
  const [rerankStrategy, setRerankStrategy] = useState<RetrievalRerankStrategy>('none');
  const [rerankTopK, setRerankTopK] = useState(20);
  const [runningMatrix, setRunningMatrix] = useState(false);
  const [runningRetrieval, setRunningRetrieval] = useState(false);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [retrievalReport, setRetrievalReport] = useState<RetrievalBenchmarkReport | null>(null);

  const [gpuStatus, setGpuStatus] = useState<GpuStatusResponse | null>(null);
  const [samples, setSamples] = useState<GpuMonitorSample[]>([]);
  const [monitorLive, setMonitorLive] = useState(true);
  const mountedRef = useRef(true);

  const [explorerSubTab, setExplorerSubTab] = useState<ExplorerSubTab>('throughput');
  const [batchSize, setBatchSize] = useState<1 | 8 | 32>(32);
  const [backendFilter, setBackendFilter] = useState<BackendFilter>('both');
  const [selectedDevices, setSelectedDevices] = useState<VerifiedDeviceId[]>([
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
      // ignore transient polling failures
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
    if (pageTab !== 'gpu' && !busy) return;
    const intervalMs = busy ? 750 : 1500;
    const id = window.setInterval(() => {
      void pollGpuStatus();
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [monitorLive, busy, pageTab, pollGpuStatus]);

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

  const throughputSeries = useMemo<GroupedBarSeries[]>(() => {
    const out: GroupedBarSeries[] = [];
    const backends: readonly BackendKey[] =
      backendFilter === 'both' ? ['vulkan', 'dx12'] : [backendFilter];
    for (const dev of VERIFIED_DEVICES) {
      if (!selectedDevices.includes(dev.id)) continue;
      for (const bk of backends) {
        const rows = dev.matrix[bk]?.filter((r) => r.batchSize === batchSize);
        if (!rows || rows.length === 0) continue;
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
          values: PRECISION_ORDER.map((prec) => rows.find((r) => r.precision === prec)?.vecPerSec ?? null),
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
          values: PRECISION_ORDER.map(
            (prec) => userRows.find((r) => normalizePrecisionKey(r.precision) === prec)?.vec_per_sec ?? null,
          ),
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
        const rows = dev.matrix[bk]?.filter((r) => r.batchSize === batchSize);
        if (!rows || rows.length === 0) continue;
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
          values: latencyCategories.map((prec) => rows.find((r) => r.precision === prec)?.p50Ms ?? null),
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
          values: latencyCategories.map(
            (prec) => userRows.find((r) => normalizePrecisionKey(r.precision) === prec)?.p50_ms ?? null,
          ),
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
    return items.sort((a, b) => b.value - a.value);
  }, [backendFilter, batchSize]);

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

  return (
    <div className="min-w-0 space-y-6">
      <PageHeader
        eyebrow="Performance & Telemetry Lab"
        title="Hardware Benchmarks"
        description={`Verified head-to-head results, interactive compute/retrieval runner, and live GPU telemetry (${BENCHMARK_META.release}).`}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="info">{BENCHMARK_META.model}</Badge>
            <Badge tone={online ? 'ok' : 'err'}>{online ? 'SERVER READY' : 'OFFLINE'}</Badge>
          </div>
        }
      />

      {/* Single clean 4-tab navigation bar */}
      <div
        role="tablist"
        aria-label="Benchmarks sections"
        className="inline-flex flex-wrap gap-1 rounded-2xl border p-1 font-mono text-xs"
        style={{
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 60%, transparent)',
          backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
        }}
      >
        {(
          [
            { id: 'overview', label: 'Overview' },
            { id: 'run', label: busy ? 'Run Live •' : 'Run Live' },
            { id: 'explorer', label: 'Hardware Explorer' },
            { id: 'gpu', label: 'Live GPU' },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={pageTab === tab.id}
            onClick={() => setPageTab(tab.id)}
            className="cursor-pointer rounded-xl px-4 py-2 font-bold transition-colors"
            style={
              pageTab === tab.id
                ? {
                    backgroundColor: 'var(--md-sys-color-primary-container)',
                    color: 'var(--md-sys-color-on-primary-container)',
                  }
                : { color: 'var(--md-sys-color-on-surface-variant)' }
            }
          >
            {tab.label}
          </button>
        ))}
      </div>

      {pageTab === 'overview' && (
        <BenchmarkOverviewTab
          onJumpToRunner={() => setPageTab('run')}
          onJumpToExplorer={() => setPageTab('explorer')}
        />
      )}

      {pageTab === 'run' && (
        <BenchmarkRunnerTab
          mode={runnerMode}
          setMode={setRunnerMode}
          online={online}
          busy={busy}
          runningMatrix={runningMatrix}
          runningRetrieval={runningRetrieval}
          isVision={isVision}
          modelsOnDisk={modelsOnDisk}
          selectedModelPath={selectedModelPath}
          setSelectedModelPath={setSelectedModelPath}
          gpuStatus={gpuStatus}
          adapterSelector={adapterSelector}
          setAdapterSelector={setAdapterSelector}
          precisions={precisions}
          togglePrecision={togglePrecision}
          batchesInput={batchesInput}
          setBatchesInput={setBatchesInput}
          iters={iters}
          setIters={setIters}
          includeCpu={includeCpu}
          setIncludeCpu={setIncludeCpu}
          rerankStrategy={rerankStrategy}
          setRerankStrategy={setRerankStrategy}
          rerankTopK={rerankTopK}
          setRerankTopK={setRerankTopK}
          onRunMatrix={() => void handleRunMatrix()}
          onRunRetrieval={() => void handleRunRetrieval()}
          onCopy={(text, label) => void copyText(text, label)}
          onDownloadJson={downloadJson}
          onOpenGpuMonitor={() => setPageTab('gpu')}
          report={report}
          retrievalReport={retrievalReport}
          retrievalSummary={retrievalSummary}
          liveRetrievalQualitySeries={liveRetrievalQualitySeries}
          liveRetrievalMemoryItems={liveRetrievalMemoryItems}
        />
      )}

      {pageTab === 'explorer' && (
        <HardwareExplorerTab
          subTab={explorerSubTab}
          setSubTab={setExplorerSubTab}
          batchSize={batchSize}
          setBatchSize={setBatchSize}
          backendFilter={backendFilter}
          setBackendFilter={setBackendFilter}
          selectedDevices={selectedDevices}
          toggleDevice={toggleDevice}
          hideCpuLatency={hideCpuLatency}
          setHideCpuLatency={setHideCpuLatency}
          kernelDevice={kernelDevice}
          setKernelDevice={setKernelDevice}
          tableDevice={tableDevice}
          setTableDevice={setTableDevice}
          tableBackend={tableBackend}
          setTableBackend={setTableBackend}
          throughputSeries={throughputSeries}
          latencyCategories={latencyCategories}
          latencySeries={latencySeries}
          peakSpeedupItems={peakSpeedupItems}
        />
      )}

      {pageTab === 'gpu' && (
        <TaskManagerGpuMonitor
          gpuStatus={gpuStatus}
          samples={samples}
          busy={busy}
          monitorLive={monitorLive}
          onToggleMonitor={setMonitorLive}
          onSampleNow={() => void pollGpuStatus()}
        />
      )}
    </div>
  );
}
