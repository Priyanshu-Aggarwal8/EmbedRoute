import {
  GroupedBarChart,
  MemoryBreakdownBars,
  type GroupedBarSeries,
  type MemoryBreakdownItem,
} from '@/components/benchmarks/BenchmarkCharts';
import { CountUp, MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import {
  ActivityIcon,
  BenchmarksIcon,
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
} from '@/components/ui/Primitives';
import type {
  BenchmarkReport,
  DiscoveredModel,
  GpuStatusResponse,
  PrecisionChoice,
  RetrievalBenchmarkReport,
  RetrievalRerankStrategy,
} from '@/api/schemas';

export type RunnerMode = 'compute' | 'retrieval';

const RUNNER_PRECISIONS: readonly PrecisionChoice[] = ['f32', 'f16', 'f16_hw', 'i8', 'i4', 'q4_k'];
const RERANK_OPTIONS: readonly { value: RetrievalRerankStrategy; label: string }[] = [
  { value: 'none', label: 'None' },
  { value: 'maxsim', label: 'ColBERT MaxSim' },
  { value: 'cross_encoder', label: 'Cross-Encoder (requires rerank head)' },
];

function formatBytesCompact(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return 'n/a';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

function formatSignedDelta(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(3)}`;
}

function rerankLabel(strategy: RetrievalRerankStrategy | undefined): string {
  if (strategy === 'cross_encoder') return 'Cross-Encoder';
  if (strategy === 'maxsim' || strategy === 'max_sim') return 'ColBERT MaxSim';
  return 'None';
}

export function BenchmarkRunnerTab({
  mode,
  setMode,
  online,
  busy,
  runningMatrix,
  runningRetrieval,
  isVision,
  modelsOnDisk,
  selectedModelPath,
  setSelectedModelPath,
  gpuStatus,
  adapterSelector,
  setAdapterSelector,
  precisions,
  togglePrecision,
  batchesInput,
  setBatchesInput,
  iters,
  setIters,
  includeCpu,
  setIncludeCpu,
  rerankStrategy,
  setRerankStrategy,
  rerankTopK,
  setRerankTopK,
  onRunMatrix,
  onRunRetrieval,
  onCopy,
  onDownloadJson,
  onOpenGpuMonitor,
  report,
  retrievalReport,
  retrievalSummary,
  liveRetrievalQualitySeries,
  liveRetrievalMemoryItems,
}: {
  readonly mode: RunnerMode;
  readonly setMode: (m: RunnerMode) => void;
  readonly online: boolean;
  readonly busy: boolean;
  readonly runningMatrix: boolean;
  readonly runningRetrieval: boolean;
  readonly isVision: boolean;
  readonly modelsOnDisk: readonly DiscoveredModel[];
  readonly selectedModelPath: string;
  readonly setSelectedModelPath: (v: string) => void;
  readonly gpuStatus: GpuStatusResponse | null;
  readonly adapterSelector: string;
  readonly setAdapterSelector: (v: string) => void;
  readonly precisions: readonly PrecisionChoice[];
  readonly togglePrecision: (p: PrecisionChoice) => void;
  readonly batchesInput: string;
  readonly setBatchesInput: (v: string) => void;
  readonly iters: number;
  readonly setIters: (v: number) => void;
  readonly includeCpu: boolean;
  readonly setIncludeCpu: (v: boolean) => void;
  readonly rerankStrategy: RetrievalRerankStrategy;
  readonly setRerankStrategy: (v: RetrievalRerankStrategy) => void;
  readonly rerankTopK: number;
  readonly setRerankTopK: (v: number) => void;
  readonly onRunMatrix: () => void;
  readonly onRunRetrieval: () => void;
  readonly onCopy: (text: string, label: string) => void;
  readonly onDownloadJson: (data: unknown, filename: string) => void;
  readonly onOpenGpuMonitor: () => void;
  readonly report: BenchmarkReport | null;
  readonly retrievalReport: RetrievalBenchmarkReport | null;
  readonly retrievalSummary: {
    bestMrr: number;
    bestNdcg10: number;
    bestQps: number;
    peakVramBytes: number | null;
    bestMrrDelta: number | null;
  } | null;
  readonly liveRetrievalQualitySeries: readonly GroupedBarSeries[];
  readonly liveRetrievalMemoryItems: readonly MemoryBreakdownItem[];
}) {
  const primaryNv = gpuStatus?.nvidia?.gpus[0] ?? null;
  const maxVecPerSec = report ? Math.max(...report.rows.map((r) => r.vec_per_sec), 1) : 1;
  const bestSpeedup = report ? Math.max(...report.rows.map((r) => r.speedup_vs_cpu ?? 0), 0) : 0;
  const bestCosine = report ? Math.max(...report.rows.map((r) => r.cosine_similarity ?? 0), 0) : 0;

  return (
    <div className="space-y-6">
      <MagicBentoCard className="min-w-0 space-y-5 p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div
            role="tablist"
            aria-label="Benchmark runner mode"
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
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                role="tab"
                aria-selected={mode === opt.id}
                onClick={() => setMode(opt.id)}
                className="cursor-pointer rounded-lg px-4 py-1.5 font-bold transition-colors"
                style={
                  mode === opt.id
                    ? {
                        backgroundColor: 'var(--md-sys-color-primary-container)',
                        color: 'var(--md-sys-color-on-primary-container)',
                      }
                    : { color: 'var(--md-sys-color-on-surface-variant)' }
                }
              >
                {opt.label}
              </button>
            ))}
          </div>

          <Button size="sm" variant="text" onClick={onOpenGpuMonitor}>
            <ActivityIcon className="h-4 w-4" />
            <span>Open Live GPU Monitor</span>
          </Button>
        </div>

        {/* Spacious Row 1: Adapter + Checkpoint */}
        <div className="grid grid-cols-1 gap-4 pt-1 md:grid-cols-2">
          <div className="min-w-0">
            <label
              htmlFor="bench-adapter-select"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Target GPU Adapter
            </label>
            <select
              id="bench-adapter-select"
              value={adapterSelector}
              onChange={(e) => setAdapterSelector(e.target.value)}
              className="m3-input w-full px-3 py-2.5 font-mono text-xs"
            >
              <option value="">
                Auto ({gpuStatus?.active_adapter ?? 'server default'})
              </option>
              {(gpuStatus?.adapters ?? []).map((a) => (
                <option key={`${a.index}-${a.selector}`} value={a.selector}>
                  [{a.index}] {a.name} ({a.backend})
                  {a.supports_shader_f16 ? ' · f16' : ''}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0">
            <label
              htmlFor="bench-model-select"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Target Checkpoint
            </label>
            <select
              id="bench-model-select"
              value={selectedModelPath}
              onChange={(e) => setSelectedModelPath(e.target.value)}
              className="m3-input w-full px-3 py-2.5 font-mono text-xs"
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
        </div>

        {/* Spacious Row 2: Mode-specific options + Action */}
        <div className="grid grid-cols-1 items-end gap-4 md:grid-cols-12">
          {mode === 'compute' ? (
            <div className="md:col-span-6">
              <label
                htmlFor="bench-batches-input"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Batch Sizes
              </label>
              <input
                id="bench-batches-input"
                value={isVision ? '1' : batchesInput}
                disabled={isVision}
                onChange={(e) => setBatchesInput(e.target.value)}
                className="m3-input w-full px-3 py-2.5 font-mono text-xs disabled:opacity-60"
              />
            </div>
          ) : (
            <>
              <div className="md:col-span-4">
                <label
                  htmlFor="bench-rerank-select"
                  className="mb-1.5 block text-xs font-medium"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  Rerank Strategy
                </label>
                <select
                  id="bench-rerank-select"
                  value={rerankStrategy}
                  onChange={(e) => setRerankStrategy(e.target.value as RetrievalRerankStrategy)}
                  className="m3-input w-full px-3 py-2.5 font-mono text-xs"
                >
                  {RERANK_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="md:col-span-2">
                <label
                  htmlFor="bench-rerank-topk-input"
                  className="mb-1.5 block text-xs font-medium"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  Top K
                </label>
                <input
                  id="bench-rerank-topk-input"
                  type="number"
                  min={1}
                  max={1000}
                  value={rerankTopK}
                  disabled={rerankStrategy === 'none'}
                  onChange={(e) => setRerankTopK(Number(e.target.value) || 20)}
                  className="m3-input w-full px-3 py-2.5 font-mono text-xs tabular-nums disabled:opacity-60"
                />
              </div>
            </>
          )}

          <div className="md:col-span-2">
            <label
              htmlFor="bench-iters-input"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Iterations
            </label>
            <input
              id="bench-iters-input"
              type="number"
              min={1}
              max={mode === 'retrieval' ? 10 : 50}
              value={iters}
              onChange={(e) => setIters(Number(e.target.value) || 5)}
              className="m3-input w-full px-3 py-2.5 font-mono text-xs tabular-nums"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3 md:col-span-4 md:justify-end">
            {mode === 'compute' ? (
              <Magnet strength={0.14}>
                <Button
                  variant="primary"
                  onClick={onRunMatrix}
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
                  onClick={onRunRetrieval}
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
          </div>
        </div>

        {/* Footer row: Precisions + CPU toggle + disabled hint */}
        <div
          className="flex flex-wrap items-center justify-between gap-3 border-t pt-4"
          style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)' }}
        >
          <div className="flex flex-wrap items-center gap-1.5">
            <span
              className="mr-1 font-mono text-[10.5px] uppercase"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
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
          <M3Switch checked={includeCpu} onChange={setIncludeCpu} label="Include CPU reference" />
        </div>

        {(!online || (mode === 'retrieval' && isVision)) && (
          <p className="font-mono text-xs" style={{ color: 'var(--md-sys-color-error)' }}>
            {!online
              ? 'Server is offline — reconnecting automatically…'
              : 'Retrieval benchmarks require a text embedding checkpoint (selected model is vision).'}
          </p>
        )}

        {busy && (
          <div
            className="flex flex-wrap items-center justify-between gap-2 rounded-xl border px-4 py-2.5 font-mono text-xs"
            style={{
              backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
              borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 45%, transparent)',
            }}
          >
            <span className="flex items-center gap-2">
              <M3CircularProgress />
              <span>
                Running {runningMatrix ? 'compute matrix' : 'retrieval benchmark'} on{' '}
                {gpuStatus?.active_adapter ?? 'GPU'}
                {primaryNv?.utilization_gpu_pct !== null &&
                primaryNv?.utilization_gpu_pct !== undefined
                  ? ` · ${primaryNv.utilization_gpu_pct.toFixed(0)}% util`
                  : ''}
              </span>
            </span>
            <Button size="sm" variant="text" onClick={onOpenGpuMonitor}>
              Watch GPU →
            </Button>
          </div>
        )}
      </MagicBentoCard>

      {/* Compute Matrix Results */}
      {mode === 'compute' && report && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <MagicBentoCard className="p-4">
              <div className="font-mono text-[10px] uppercase opacity-70">Peak Throughput</div>
              <div
                className="mt-1 font-mono text-2xl font-black tabular-nums"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                <CountUp to={maxVecPerSec} decimals={1} suffix=" vec/s" />
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="p-4">
              <div className="font-mono text-[10px] uppercase opacity-70">Best Speedup vs CPU</div>
              <div
                className="mt-1 font-mono text-2xl font-black tabular-nums"
                style={{ color: 'var(--md-ext-success)' }}
              >
                {bestSpeedup > 0 ? <CountUp to={bestSpeedup} decimals={2} suffix="x" /> : '—'}
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="p-4">
              <div className="font-mono text-[10px] uppercase opacity-70">Peak Cosine Parity</div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums">
                {bestCosine > 0 ? bestCosine.toFixed(5) : '—'}
              </div>
            </MagicBentoCard>
          </div>

          <MagicBentoCard className="min-w-0 space-y-4 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Badge tone="tertiary">
                {report.adapter} · {report.model} ({report.dim}d)
              </Badge>
              <div className="flex gap-2">
                <Button size="sm" variant="tonal" onClick={() => onCopy(report.markdown, 'Markdown table')}>
                  <CopyIcon className="h-3.5 w-3.5" />
                  Copy Markdown
                </Button>
                <Button size="sm" variant="outlined" onClick={() => onDownloadJson(report, 'embedroute-benchmark.json')}>
                  <DownloadIcon className="h-3.5 w-3.5" />
                  Export JSON
                </Button>
              </div>
            </div>
            <div className="overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
              <table className="w-full border-collapse text-left font-mono text-xs">
                <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                  <tr>
                    <th className="px-3.5 py-2.5">Precision</th>
                    <th className="px-3.5 py-2.5 text-right">Batch</th>
                    <th className="px-3.5 py-2.5 text-right">p50</th>
                    <th className="px-3.5 py-2.5 text-right">p95</th>
                    <th className="px-3.5 py-2.5">Throughput</th>
                    <th className="px-3.5 py-2.5 text-right">vs CPU</th>
                    <th className="px-3.5 py-2.5 text-right">Cosine</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}>
                  {report.rows.map((r, idx) => (
                    <tr key={idx}>
                      <td className="px-3.5 py-2.5 font-semibold">{r.precision}</td>
                      <td className="px-3.5 py-2.5 text-right tabular-nums">{r.batch_size}</td>
                      <td className="px-3.5 py-2.5 text-right tabular-nums">{r.p50_ms.toFixed(2)} ms</td>
                      <td className="px-3.5 py-2.5 text-right tabular-nums">{r.p95_ms.toFixed(2)} ms</td>
                      <td className="px-3.5 py-2.5">
                        <div className="flex items-center gap-2.5">
                          <span className="w-16 tabular-nums">{r.vec_per_sec.toFixed(1)}</span>
                          <div className="w-28">
                            <M3LinearProgress value={r.vec_per_sec / maxVecPerSec} />
                          </div>
                        </div>
                      </td>
                      <td className="px-3.5 py-2.5 text-right tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
                        {r.speedup_vs_cpu ? `${r.speedup_vs_cpu.toFixed(2)}x` : '—'}
                      </td>
                      <td className="px-3.5 py-2.5 text-right tabular-nums">
                        {r.cosine_similarity ? r.cosine_similarity.toFixed(5) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </MagicBentoCard>
        </div>
      )}

      {/* Retrieval Results */}
      {mode === 'retrieval' && retrievalReport && retrievalSummary && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MagicBentoCard className="p-4">
              <div className="font-mono text-[10px] uppercase opacity-70">Peak MRR</div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                {retrievalSummary.bestMrr.toFixed(3)}
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="p-4">
              <div className="font-mono text-[10px] uppercase opacity-70">Peak NDCG@10</div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
                {retrievalSummary.bestNdcg10.toFixed(3)}
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="p-4">
              <div className="font-mono text-[10px] uppercase opacity-70">Peak Throughput</div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums">
                {retrievalSummary.bestQps.toFixed(1)} q/s
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="p-4">
              <div className="font-mono text-[10px] uppercase opacity-70">
                {retrievalSummary.bestMrrDelta !== null ? 'Best Rerank Delta' : 'Peak VRAM Est.'}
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
              <Badge tone="tertiary">
                {retrievalReport.adapter} · {retrievalReport.model} ({retrievalReport.dim}d)
              </Badge>
              <div className="flex gap-2">
                <Button size="sm" variant="tonal" onClick={() => onCopy(retrievalReport.markdown, 'Retrieval Markdown')}>
                  <CopyIcon className="h-3.5 w-3.5" />
                  Copy Markdown
                </Button>
                <Button size="sm" variant="outlined" onClick={() => onDownloadJson(retrievalReport, 'embedroute-retrieval-benchmark.json')}>
                  <DownloadIcon className="h-3.5 w-3.5" />
                  Export JSON
                </Button>
              </div>
            </div>
            <div className="overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
              <table className="w-full border-collapse text-left font-mono text-xs">
                <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                  <tr>
                    <th className="px-3 py-2.5">Precision</th>
                    <th className="px-3 py-2.5">Mode</th>
                    <th className="px-3 py-2.5 text-right">R@1</th>
                    <th className="px-3 py-2.5 text-right">R@10</th>
                    <th className="px-3 py-2.5 text-right">NDCG@10</th>
                    <th className="px-3 py-2.5 text-right">MRR</th>
                    <th className="px-3 py-2.5 text-right">p50</th>
                    <th className="px-3 py-2.5 text-right">q/s</th>
                    <th className="px-3 py-2.5 text-right">Weights</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}>
                  {retrievalReport.rows.map((r, idx) => (
                    <tr key={`${idx}-${r.backend}-${r.precision}-${r.mode}`}>
                      <td className="px-3 py-2 font-semibold">
                        {r.precision}
                        <span className="ml-1.5 text-[10px] opacity-60">{r.backend}</span>
                      </td>
                      <td className="px-3 py-2">
                        {r.mode}
                        {r.rerank && r.rerank !== 'none' && (
                          <Badge tone="info" className="ml-1.5">
                            {rerankLabel(r.rerank)}
                          </Badge>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.recall_at_1.toFixed(3)}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.recall_at_10.toFixed(3)}</td>
                      <td className="px-3 py-2 text-right font-bold tabular-nums">{r.ndcg_at_10.toFixed(3)}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.mrr.toFixed(3)}</td>
                      <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                        {r.p50_ms.toFixed(2)} ms
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{r.queries_per_sec.toFixed(1)}</td>
                      <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">
                        {formatBytesCompact(r.weight_bytes)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </MagicBentoCard>

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <MagicBentoCard className="min-w-0 space-y-3 p-5">
              <h3 className="text-sm font-black tracking-tight uppercase">
                Recall@K, NDCG@10 &amp; MRR
              </h3>
              <GroupedBarChart
                categories={['Recall@1', 'Recall@5', 'Recall@10', 'NDCG@10', 'MRR']}
                series={liveRetrievalQualitySeries}
                ariaLabel="Live retrieval quality metrics"
                valueFormatter={(v) => v.toFixed(3)}
                maxValue={1}
              />
            </MagicBentoCard>
            <MagicBentoCard className="min-w-0 space-y-3 p-5">
              <h3 className="text-sm font-black tracking-tight uppercase">Buffer Memory Breakdown</h3>
              <MemoryBreakdownBars items={liveRetrievalMemoryItems} />
            </MagicBentoCard>
          </div>
        </div>
      )}
    </div>
  );
}
