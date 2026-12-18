import { useState } from 'react';
import { CountUp, MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import { BenchmarksIcon, CopyIcon, PlayIcon } from '@/components/ui/Icons';
import { runBenchmarkMatrix } from '@/api/client';
import type { BenchmarkReport, PrecisionChoice } from '@/api/schemas';
import { EmptyState } from '@/components/ui/EmptyState';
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

const ALL_PRECISIONS: readonly PrecisionChoice[] = ['f32', 'f16', 'i8', 'i4'];

export function BenchmarksPage() {
  const { modelsOnDisk, selectedModelPath, setSelectedModelPath, maxSeqLen, apiKey, refreshAll, notify } =
    useStudio();

  const [precisions, setPrecisions] = useState<PrecisionChoice[]>(['f32', 'f16', 'i8', 'i4']);
  const [batchesInput, setBatchesInput] = useState('1, 8');
  const [iters, setIters] = useState(5);
  const [includeCpu, setIncludeCpu] = useState(true);
  const [running, setRunning] = useState(false);
  const [report, setReport] = useState<BenchmarkReport | null>(null);

  const selectedCheckpoint = modelsOnDisk.find((m) => m.model_path === selectedModelPath);
  const isVision = selectedCheckpoint?.kind === 'vision';

  const togglePrecision = (p: PrecisionChoice) => {
    setPrecisions((prev) =>
      prev.includes(p) ? (prev.length > 1 ? prev.filter((x) => x !== p) : prev) : [...prev, p],
    );
  };

  const handleRun = async () => {
    if (!selectedModelPath.trim()) {
      notify('err', 'Select a local checkpoint first.');
      return;
    }
    const batch_sizes = isVision
      ? [1]
      : batchesInput
          .split(',')
          .map((s) => Number.parseInt(s.trim(), 10))
          .filter((n) => Number.isFinite(n) && n > 0);
    if (batch_sizes.length === 0) {
      notify('err', 'Enter at least one positive batch size.');
      return;
    }

    setRunning(true);
    try {
      const res = await runBenchmarkMatrix(
        {
          model_path: selectedModelPath.trim(),
          precisions,
          batch_sizes,
          iters: isVision ? Math.min(iters, 3) : iters,
          max_seq_len: maxSeqLen,
          include_cpu: includeCpu,
        },
        apiKey || undefined,
      );
      setReport(res.data);
      await refreshAll();
      notify('ok', `Completed ${res.data.rows.length} benchmark configurations`);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Benchmark failed');
    } finally {
      setRunning(false);
    }
  };

  const copyMarkdown = async () => {
    if (!report) return;
    await navigator.clipboard.writeText(report.markdown);
    notify('ok', 'Copied Markdown table to clipboard');
  };

  const maxVecPerSec = report ? Math.max(...report.rows.map((r) => r.vec_per_sec), 1) : 1;
  const bestSpeedup = report
    ? Math.max(...report.rows.map((r) => r.speedup_vs_cpu ?? 0), 0)
    : 0;
  const bestCosine = report
    ? Math.max(...report.rows.map((r) => r.cosine_similarity ?? 0), 0)
    : 0;

  return (
    <div>
      <PageHeader
        eyebrow="Performance Lab"
        title="Hardware Benchmarks"
        description="Measure p50/p95 latency, throughput (vec/s), and CPU speedup across weight precisions and batch sizes."
      />

      <MagicBentoCard className="mb-6 space-y-4 p-5">
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-[1.3fr_1fr_7rem_auto]">
          <div>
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
              className="m3-input px-3 py-2 font-mono text-xs"
            >
              {modelsOnDisk.map((m) => (
                <option key={m.model_path} value={m.model_path}>
                  {m.name} [{m.kind} · {m.arch}] ({m.size_mb.toFixed(1)} MB)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="bench-batches-input"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              {isVision ? 'Batch Size (single-image ViT)' : 'Batch Sizes (comma-separated)'}
            </label>
            <input
              id="bench-batches-input"
              value={isVision ? '1' : batchesInput}
              disabled={isVision}
              onChange={(e) => setBatchesInput(e.target.value)}
              className="m3-input px-3 py-2 font-mono text-xs disabled:opacity-60"
            />
          </div>

          <div>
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
              max={50}
              value={iters}
              onChange={(e) => setIters(Number(e.target.value) || 5)}
              className="m3-input px-3 py-2 font-mono text-xs"
            />
          </div>

          <div className="flex items-end">
            <Magnet strength={0.14}>
              <Button variant="primary" onClick={handleRun} disabled={running}>
                {running ? <M3CircularProgress /> : <PlayIcon className="h-4 w-4" />}
                <span>{running ? 'Running Matrix...' : 'Run Benchmark'}</span>
              </Button>
            </Magnet>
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
            {ALL_PRECISIONS.map((p) => (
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

      {!report ? (
        <EmptyState
          icon={BenchmarksIcon}
          title="No Benchmark Suite Executed Yet"
          description="Choose precision targets and batch sizes above, then run the hardware matrix to compare GPU throughput against CPU golden reference."
          action={
            <Magnet strength={0.14}>
              <Button variant="primary" onClick={handleRun} disabled={running}>
                <PlayIcon className="h-4 w-4" />
                <span>Run Hardware Matrix</span>
              </Button>
            </Magnet>
          }
        />
      ) : (
        <div className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-3">
            <MagicBentoCard className="chamfer-corner-sm p-4">
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Peak Throughput
              </div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                <CountUp to={maxVecPerSec} decimals={1} suffix=" vec/s" />
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="chamfer-corner-sm p-4">
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Best Speedup vs CPU
              </div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
                {bestSpeedup > 0 ? <CountUp to={bestSpeedup} decimals={2} suffix="x" /> : '-'}
              </div>
            </MagicBentoCard>
            <MagicBentoCard className="chamfer-corner-sm p-4">
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Peak Cosine Parity
              </div>
              <div className="mt-1 font-mono text-2xl font-black tabular-nums">
                {bestCosine > 0 ? bestCosine.toFixed(5) : '-'}
              </div>
            </MagicBentoCard>
          </div>

          <MagicBentoCard className="space-y-4 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <BenchmarksIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
                <Badge tone="ok">
                  {report.adapter} · {report.model} ({report.dim}d)
                </Badge>
              </div>
              <Button size="sm" variant="tonal" onClick={() => void copyMarkdown()}>
                <CopyIcon className="h-3.5 w-3.5" />
                Copy Markdown
              </Button>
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
        </div>
      )}
    </div>
  );
}
