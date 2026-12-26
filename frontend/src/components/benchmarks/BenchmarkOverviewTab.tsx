import { WeightFootprintBars } from '@/components/benchmarks/BenchmarkCharts';
import { CountUp, MagicBentoCard } from '@/components/motion/ReactBits';
import { ArrowForwardIcon, PlayIcon } from '@/components/ui/Icons';
import { Badge, Button } from '@/components/ui/Primitives';
import {
  FULL_BEIR_PARITY,
  HEAD_TO_HEAD_T4,
  HEAD_TO_HEAD_T4_BGE_BASE,
  HEAD_TO_HEAD_T4_META,
  WEIGHT_FOOTPRINT_POINTS,
} from '@/data/verifiedBenchmarks';

export function BenchmarkOverviewTab({
  onJumpToRunner,
  onJumpToExplorer,
}: {
  readonly onJumpToRunner: () => void;
  readonly onJumpToExplorer: () => void;
}) {
  const maxT4Vec = Math.max(...HEAD_TO_HEAD_T4.map((r) => r.vecPerSec), 1);

  return (
    <div className="space-y-6">
      {/* 4 Crisp KPI Highlights */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MagicBentoCard className="min-w-0 p-5">
          <div
            className="flex items-center justify-between gap-2 font-mono text-[10px] font-semibold tracking-wider uppercase"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            <span className="whitespace-nowrap">T4 · Vulkan</span>
            <Badge tone="ok">+39% vs vLLM</Badge>
          </div>
          <div
            className="mt-2 font-mono text-2xl font-black tabular-nums"
            style={{ color: 'var(--md-sys-color-primary)' }}
          >
            <CountUp to={1199.2} decimals={1} suffix=" vec/s" />
          </div>
          <p
            className="mt-1 font-mono text-[11px] whitespace-nowrap"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            f16_hw · 1.05s cold · 46.7 ms
          </p>
        </MagicBentoCard>

        <MagicBentoCard className="min-w-0 p-5">
          <div
            className="flex items-center justify-between gap-2 font-mono text-[10px] font-semibold tracking-wider uppercase"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            <span>RTX 4050 (DX12)</span>
            <Badge tone="info">162.7x CPU</Badge>
          </div>
          <div className="mt-2 font-mono text-2xl font-black tabular-nums">
            <CountUp to={2066.3} decimals={1} suffix=" vec/s" />
          </div>
          <p
            className="mt-1 font-mono text-[11px] whitespace-nowrap"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            batch=32 · f16 · 15.98 ms
          </p>
        </MagicBentoCard>

        <MagicBentoCard className="min-w-0 p-5">
          <div
            className="flex items-center justify-between gap-2 font-mono text-[10px] font-semibold tracking-wider uppercase"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            <span>Intel iGPU (DX12)</span>
            <Badge tone="ok">7.7x CPU</Badge>
          </div>
          <div
            className="mt-2 font-mono text-2xl font-black tabular-nums"
            style={{ color: 'var(--md-ext-success)' }}
          >
            <CountUp to={170.8} decimals={1} suffix=" vec/s" />
          </div>
          <p
            className="mt-1 font-mono text-[11px] whitespace-nowrap"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            batch=32 · f16 · shared RAM
          </p>
        </MagicBentoCard>

        <MagicBentoCard className="min-w-0 p-5">
          <div
            className="flex items-center justify-between gap-2 font-mono text-[10px] font-semibold tracking-wider uppercase"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            <span>Full SciFact</span>
            <Badge tone="neutral">2.27x pack</Badge>
          </div>
          <div className="mt-2 font-mono text-2xl font-black tabular-nums">0.735</div>
          <p
            className="mt-1 font-mono text-[11px]"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            i4_packed NDCG@10 vs 0.843 f32
          </p>
        </MagicBentoCard>
      </section>

      {/* Primary Feature: Tesla T4 Head-to-Head */}
      <MagicBentoCard className="min-w-0 space-y-5 p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div
              className="font-mono text-[10px] font-bold tracking-widest uppercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              HEAD-TO-HEAD // {HEAD_TO_HEAD_T4_META.gpu} ({HEAD_TO_HEAD_T4_META.commit})
            </div>
            <h2 className="mt-0.5 text-lg font-black tracking-tight">
              EmbedRoute (Vulkan, Zero CUDA) vs. vLLM &amp; Infinity
            </h2>
            <p
              className="mt-1 font-mono text-[11px]"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              {HEAD_TO_HEAD_T4_META.workload} · Driver {HEAD_TO_HEAD_T4_META.driver}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" variant="primary" onClick={onJumpToRunner}>
              <PlayIcon className="h-3.5 w-3.5" />
              Run Live
            </Button>
            <Button size="sm" variant="outlined" onClick={onJumpToExplorer}>
              <span>All Baselines</span>
              <ArrowForwardIcon className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>

        {/* Visual Comparison Row: Throughput & Cold Start */}
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <div className="space-y-2.5">
            <div
              className="font-mono text-[10px] font-bold tracking-wider uppercase"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Throughput (vec/s · higher is better)
            </div>
            <div className="space-y-2.5">
              {[HEAD_TO_HEAD_T4[0]!, HEAD_TO_HEAD_T4[1]!, HEAD_TO_HEAD_T4[4]!, HEAD_TO_HEAD_T4[5]!].map(
                (row) => {
                  const pct = Math.max(4, (row.vecPerSec / maxT4Vec) * 100);
                  return (
                    <div key={row.id} className="space-y-1">
                      <div className="flex items-center justify-between font-mono text-xs">
                        <span className="font-semibold">
                          {row.backend}
                          <span className="ml-1.5 text-[10px] font-normal opacity-65">
                            {row.id === 'er-f16_hw'
                              ? 'f16_hw'
                              : row.id === 'er-i8'
                                ? 'i8'
                                : row.id === 'vllm'
                                  ? 'CUDA fp16'
                                  : 'CUDA'}
                          </span>
                        </span>
                        <span className="font-bold tabular-nums">{row.vecPerSec.toFixed(1)} vec/s</span>
                      </div>
                      <div
                        className="h-2.5 w-full overflow-hidden rounded-full"
                        style={{ backgroundColor: 'var(--md-sys-color-surface-container-highest)' }}
                      >
                        <div
                          className="h-full rounded-full transition-all duration-300"
                          style={{
                            width: `${pct}%`,
                            backgroundColor: row.isEmbedRoute
                              ? row.id === 'er-f16_hw'
                                ? 'var(--md-sys-color-primary)'
                                : 'var(--md-ext-success)'
                              : 'var(--md-sys-color-outline)',
                          }}
                        />
                      </div>
                    </div>
                  );
                },
              )}
            </div>
          </div>

          <div className="space-y-2.5">
            <div
              className="font-mono text-[10px] font-bold tracking-wider uppercase"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Cold Start Time (seconds · lower is better)
            </div>
            <div className="space-y-2.5">
              {[
                { id: 'cs-er', label: 'EmbedRoute (f16_hw)', secs: 1.05, note: '85× faster vs vLLM', color: 'var(--md-sys-color-primary)' },
                { id: 'cs-inf-c', label: 'Infinity (cached)', secs: 15.22, note: '14.5× slower', color: 'var(--md-sys-color-outline)' },
                { id: 'cs-inf-u', label: 'Infinity (uncached)', secs: 34.05, note: '32× slower', color: 'var(--md-sys-color-outline)' },
                { id: 'cs-vllm', label: 'vLLM (CUDA fp16)', secs: 89.62, note: '85× slower', color: 'var(--md-ext-warn)' },
              ].map((item) => {
                const pct = Math.max(2, (item.secs / 89.62) * 100);
                return (
                  <div key={item.id} className="space-y-1">
                    <div className="flex items-center justify-between font-mono text-xs">
                      <span className="font-semibold">
                        {item.label}
                        <span className="ml-1.5 text-[10px] font-normal opacity-65">{item.note}</span>
                      </span>
                      <span className="font-bold tabular-nums">{item.secs.toFixed(2)}s</span>
                    </div>
                    <div
                      className="h-2.5 w-full overflow-hidden rounded-full"
                      style={{ backgroundColor: 'var(--md-sys-color-surface-container-highest)' }}
                    >
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${pct}%`, backgroundColor: item.color }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Full-Width Unclipped Table */}
        <div
          className="overflow-x-auto rounded-2xl border"
          style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)' }}
        >
          <table className="w-full border-collapse text-left font-mono text-xs">
            <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
              <tr>
                <th className="px-4 py-3 whitespace-nowrap">Backend</th>
                <th className="px-4 py-3 whitespace-nowrap">Precision / Stack</th>
                <th className="px-4 py-3 text-right whitespace-nowrap">Cold (s)</th>
                <th className="px-4 py-3 text-right whitespace-nowrap">req/s</th>
                <th className="px-4 py-3 text-right whitespace-nowrap">vec/s</th>
                <th className="px-4 py-3 text-right whitespace-nowrap">p50 (ms)</th>
                <th className="px-4 py-3 text-right whitespace-nowrap">p99 (ms)</th>
              </tr>
            </thead>
            <tbody
              className="divide-y"
              style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}
            >
              {HEAD_TO_HEAD_T4.map((row) => (
                <tr
                  key={row.id}
                  style={{
                    backgroundColor:
                      row.id === 'er-f16_hw'
                        ? 'color-mix(in srgb, var(--md-sys-color-primary-container) 28%, transparent)'
                        : undefined,
                  }}
                >
                  <td className="px-4 py-2.5 font-bold whitespace-nowrap">{row.backend}</td>
                  <td className="px-4 py-2.5 whitespace-nowrap opacity-85">{row.runtime}</td>
                  <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                    {row.coldStartS.toFixed(2)}
                    {row.coldStartNote ? ` (${row.coldStartNote})` : ''}
                  </td>
                  <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                    {row.reqPerSec.toFixed(1)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-bold whitespace-nowrap tabular-nums">
                    {row.vecPerSec.toFixed(1)}
                  </td>
                  <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                    {row.p50Ms.toFixed(2)}
                  </td>
                  <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                    {row.p99Ms.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </MagicBentoCard>

      {/* Bottom Balanced 2-Col Strip */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <MagicBentoCard className="min-w-0 space-y-4 p-6">
          <div>
            <div
              className="font-mono text-[10px] font-bold tracking-widest uppercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              VRAM FOOTPRINT // bge-small-en-v1.5
            </div>
            <h3 className="mt-0.5 text-base font-black tracking-tight">
              GPU Weight Compression
            </h3>
          </div>
          <WeightFootprintBars items={WEIGHT_FOOTPRINT_POINTS} />
        </MagicBentoCard>

        <MagicBentoCard className="min-w-0 space-y-4 p-6">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <div
                className="font-mono text-[10px] font-bold tracking-widest uppercase"
                style={{ color: 'var(--md-sys-color-primary)' }}
              >
                FULL BEIR // MX450 VULKAN (SHARED MATRIX)
              </div>
              <h3 className="mt-0.5 text-base font-black tracking-tight">
                SciFact (5,183×300) &amp; NFCorpus (3,633×323)
              </h3>
            </div>
            <Badge tone="ok">5 precisions</Badge>
          </div>
          <div
            className="overflow-x-auto rounded-2xl border"
            style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)' }}
          >
            <table className="w-full border-collapse text-left font-mono text-xs">
              <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                <tr>
                  <th className="px-3.5 py-2.5 whitespace-nowrap">Corpus</th>
                  <th className="px-3.5 py-2.5 whitespace-nowrap">Precision</th>
                  <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Weights</th>
                  <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Dense NDCG</th>
                  <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Hybrid NDCG</th>
                  <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Dense q/s</th>
                </tr>
              </thead>
              <tbody
                className="divide-y"
                style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}
              >
                {FULL_BEIR_PARITY.map((row) => (
                  <tr key={`${row.dataset}-${row.precision}`}>
                    <td className="px-3.5 py-2.5 whitespace-nowrap">{row.dataset}</td>
                    <td className="px-3.5 py-2.5 font-bold whitespace-nowrap">{row.precision}</td>
                    <td className="px-3.5 py-2.5 text-right tabular-nums whitespace-nowrap">
                      {row.weightsMb.toFixed(1)} MB
                    </td>
                    <td className="px-3.5 py-2.5 text-right tabular-nums">{row.denseNdcg10.toFixed(3)}</td>
                    <td className="px-3.5 py-2.5 text-right font-bold tabular-nums">
                      {row.hybridNdcg10.toFixed(3)}
                    </td>
                    <td className="px-3.5 py-2.5 text-right tabular-nums">{row.denseQps.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p
            className="font-mono text-[11px]"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            i4_packed (55.6 MB, 2.27× smaller) reaches 0.735 hybrid NDCG@10 on full SciFact and 0.358 on NFCorpus.
          </p>
        </MagicBentoCard>
      </div>

      {/* Larger Model (768d, seq=512) Honest T4 Sweep */}
      <MagicBentoCard className="min-w-0 space-y-4 p-6">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <div
              className="font-mono text-[10px] font-bold tracking-widest uppercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              TESLA T4 · bge-base-en-v1.5 (768d, seq=512)
            </div>
            <h3 className="mt-0.5 text-base font-black tracking-tight">
              Short vs. Long-Sequence Head-to-Head
            </h3>
          </div>
          <Badge tone="info">120/120 OK</Badge>
        </div>
        <div
          className="overflow-x-auto rounded-2xl border"
          style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)' }}
        >
          <table className="w-full border-collapse text-left font-mono text-xs">
            <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
              <tr>
                <th className="px-4 py-2.5 whitespace-nowrap">Backend</th>
                <th className="px-4 py-2.5 text-right whitespace-nowrap">Cold (s)</th>
                <th className="px-4 py-2.5 text-right whitespace-nowrap">Short vec/s</th>
                <th className="px-4 py-2.5 text-right whitespace-nowrap">Short p50</th>
                <th className="px-4 py-2.5 text-right whitespace-nowrap">Long vec/s</th>
                <th className="px-4 py-2.5 text-right whitespace-nowrap">Long p50</th>
              </tr>
            </thead>
            <tbody
              className="divide-y"
              style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}
            >
              {HEAD_TO_HEAD_T4_BGE_BASE.map((row) => (
                <tr
                  key={row.id}
                  style={{
                    backgroundColor:
                      row.id === 'bb-er-f16_hw'
                        ? 'color-mix(in srgb, var(--md-sys-color-primary-container) 24%, transparent)'
                        : undefined,
                  }}
                >
                  <td className="px-4 py-2.5 font-bold whitespace-nowrap">{row.backend}</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{row.coldS.toFixed(2)}</td>
                  <td className="px-4 py-2.5 text-right font-bold tabular-nums">{row.shortVecPerSec.toFixed(1)}</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{row.shortP50Ms.toFixed(1)} ms</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{row.longVecPerSec.toFixed(1)}</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{row.longP50Ms.toFixed(0)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p
          className="font-mono text-[11px]"
          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
        >
          EmbedRoute edges out Infinity on short 768d prompts (433.2 vs 419.8 vec/s, 10.8× faster cold start). On ~256–320 tok long sequences, CUDA cuBLAS/FlashAttention leads until WGSL adds cooperative-matrix Tensor Core MMA.
        </p>
      </MagicBentoCard>
    </div>
  );
}
