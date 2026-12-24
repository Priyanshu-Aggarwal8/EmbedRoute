import {
  GroupedBarChart,
  HorizontalSpeedupChart,
  type GroupedBarSeries,
} from '@/components/benchmarks/BenchmarkCharts';
import { MagicBentoCard } from '@/components/motion/ReactBits';
import { Badge, Button, M3FilterChip, M3Switch } from '@/components/ui/Primitives';
import {
  PRECISION_ORDER,
  VERIFIED_DEVICES,
  type BackendKey,
  type VerifiedDeviceId,
} from '@/data/verifiedBenchmarks';

export type ExplorerSubTab = 'throughput' | 'kernels' | 'tables';
export type BackendFilter = 'both' | BackendKey;

export function HardwareExplorerTab({
  subTab,
  setSubTab,
  batchSize,
  setBatchSize,
  backendFilter,
  setBackendFilter,
  selectedDevices,
  toggleDevice,
  hideCpuLatency,
  setHideCpuLatency,
  kernelDevice,
  setKernelDevice,
  tableDevice,
  setTableDevice,
  tableBackend,
  setTableBackend,
  throughputSeries,
  latencyCategories,
  latencySeries,
  peakSpeedupItems,
}: {
  readonly subTab: ExplorerSubTab;
  readonly setSubTab: (v: ExplorerSubTab) => void;
  readonly batchSize: 1 | 8 | 32;
  readonly setBatchSize: (v: 1 | 8 | 32) => void;
  readonly backendFilter: BackendFilter;
  readonly setBackendFilter: (v: BackendFilter) => void;
  readonly selectedDevices: readonly VerifiedDeviceId[];
  readonly toggleDevice: (id: VerifiedDeviceId) => void;
  readonly hideCpuLatency: boolean;
  readonly setHideCpuLatency: (v: boolean) => void;
  readonly kernelDevice: VerifiedDeviceId;
  readonly setKernelDevice: (v: VerifiedDeviceId) => void;
  readonly tableDevice: VerifiedDeviceId;
  readonly setTableDevice: (v: VerifiedDeviceId) => void;
  readonly tableBackend: BackendKey;
  readonly setTableBackend: (v: BackendKey) => void;
  readonly throughputSeries: readonly GroupedBarSeries[];
  readonly latencyCategories: readonly string[];
  readonly latencySeries: readonly GroupedBarSeries[];
  readonly peakSpeedupItems: readonly {
    id: string;
    label: string;
    value: number;
    detail: string;
    color?: string;
  }[];
}) {
  const activeKernelDevice =
    VERIFIED_DEVICES.find((d) => d.id === kernelDevice) ?? VERIFIED_DEVICES[0]!;
  const activeTableDevice =
    VERIFIED_DEVICES.find((d) => d.id === tableDevice) ?? VERIFIED_DEVICES[0]!;
  const effectiveTableBackend: BackendKey = activeTableDevice.supportsBackends.includes(tableBackend)
    ? tableBackend
    : activeTableDevice.supportsBackends[0]!;

  return (
    <div className="space-y-6">
      <MagicBentoCard className="space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Explorer views">
            {(
              [
                { id: 'throughput', label: 'Throughput & Latency' },
                { id: 'kernels', label: 'Kernel Microbenches' },
                { id: 'tables', label: 'Raw Tables' },
              ] as const
            ).map((tab) => (
              <Button
                key={tab.id}
                size="sm"
                role="tab"
                aria-selected={subTab === tab.id}
                variant={subTab === tab.id ? 'primary' : 'tonal'}
                onClick={() => setSubTab(tab.id)}
              >
                {tab.label}
              </Button>
            ))}
          </div>

          {subTab === 'throughput' && (
            <div className="flex flex-wrap items-center gap-2">
              <div
                className="inline-flex rounded-xl border p-0.5 font-mono text-[10.5px]"
                style={{
                  borderColor: 'var(--md-sys-color-outline-variant)',
                  backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                }}
              >
                {([1, 8, 32] as const).map((bs) => (
                  <button
                    key={bs}
                    type="button"
                    onClick={() => setBatchSize(bs)}
                    className="cursor-pointer rounded-lg px-2.5 py-1 font-bold"
                    style={
                      batchSize === bs
                        ? {
                            backgroundColor: 'var(--md-sys-color-primary-container)',
                            color: 'var(--md-sys-color-on-primary-container)',
                          }
                        : { color: 'var(--md-sys-color-on-surface-variant)' }
                    }
                  >
                    B{bs}
                  </button>
                ))}
              </div>
              <div
                className="inline-flex rounded-xl border p-0.5 font-mono text-[10.5px]"
                style={{
                  borderColor: 'var(--md-sys-color-outline-variant)',
                  backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                }}
              >
                {(['both', 'vulkan', 'dx12'] as const).map((bk) => (
                  <button
                    key={bk}
                    type="button"
                    onClick={() => setBackendFilter(bk)}
                    className="cursor-pointer rounded-lg px-2.5 py-1 font-bold uppercase"
                    style={
                      backendFilter === bk
                        ? {
                            backgroundColor: 'var(--md-sys-color-secondary-container)',
                            color: 'var(--md-sys-color-on-secondary-container)',
                          }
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

        {subTab === 'throughput' && (
          <div
            className="flex flex-wrap items-center justify-between gap-2 border-t pt-3"
            style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 40%, transparent)' }}
          >
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 font-mono text-[10.5px] uppercase opacity-70">Hardware:</span>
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

      {subTab === 'throughput' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <MagicBentoCard className="min-w-0 space-y-3 p-5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-black tracking-tight uppercase">
                  Throughput (vec/s) · Batch {batchSize}
                </h3>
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
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-black tracking-tight uppercase">
                  p50 Latency (ms) · Batch {batchSize}
                </h3>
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

          <MagicBentoCard className="min-w-0 space-y-3 p-5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-black tracking-tight uppercase">
                Peak Speedup vs CPU · Batch {batchSize}
              </h3>
              <Badge tone="ok">Relative to cpu_f32</Badge>
            </div>
            <HorizontalSpeedupChart items={peakSpeedupItems} />
          </MagicBentoCard>
        </div>
      )}

      {subTab === 'kernels' && (
        <div className="space-y-6">
          <MagicBentoCard className="min-w-0 space-y-4 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-base font-black tracking-tight uppercase">
                {activeKernelDevice.fullName}
              </h3>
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

          <MagicBentoCard className="min-w-0 p-5">
            <div className="overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
              <table className="w-full border-collapse text-left font-mono text-xs">
                <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                  <tr>
                    <th className="px-3.5 py-2.5">Workload</th>
                    <th className="px-3.5 py-2.5 text-right">CPU Golden</th>
                    <th className="px-3.5 py-2.5 text-right">wgpu GPU</th>
                    <th className="px-3.5 py-2.5 text-right">Speedup</th>
                    <th className="px-3.5 py-2.5">Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}>
                  {activeKernelDevice.kernels.map((k) => (
                    <tr key={k.id}>
                      <td className="px-3.5 py-2 font-semibold">{k.label}</td>
                      <td className="px-3.5 py-2 text-right tabular-nums">
                        {k.cpu !== null ? `${k.cpu.toFixed(2)} ${k.unit}` : 'n/a'}
                      </td>
                      <td className="px-3.5 py-2 text-right tabular-nums">
                        {k.gpu !== null ? `${k.gpu.toFixed(2)} ${k.unit}` : 'n/a'}
                      </td>
                      <td
                        className="px-3.5 py-2 text-right font-bold tabular-nums"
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
                      <td className="px-3.5 py-2 opacity-75">{k.note ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </MagicBentoCard>
        </div>
      )}

      {subTab === 'tables' && (
        <MagicBentoCard className="min-w-0 space-y-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1.5">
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

          <div
            className="rounded-xl border p-3 font-mono text-[11px]"
            style={{
              borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
              backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
              color: 'var(--md-sys-color-on-surface-variant)',
            }}
          >
            {activeTableDevice.fullName} · {activeTableDevice.driver} · {activeTableDevice.f16SupportNote}
          </div>

          <div className="overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
            <table className="w-full border-collapse text-left font-mono text-xs">
              <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                <tr>
                  <th className="px-3.5 py-2.5">Precision</th>
                  <th className="px-3.5 py-2.5 text-right">Batch</th>
                  <th className="px-3.5 py-2.5 text-right">p50 (ms)</th>
                  <th className="px-3.5 py-2.5 text-right">p95 (ms)</th>
                  <th className="px-3.5 py-2.5 text-right">Throughput</th>
                  <th className="px-3.5 py-2.5 text-right">vs CPU</th>
                  <th className="px-3.5 py-2.5 text-right">Cosine</th>
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}>
                {(activeTableDevice.matrix[effectiveTableBackend] ?? []).map((r, idx) => (
                  <tr key={`${r.precision}-${r.batchSize}-${idx}`}>
                    <td className="px-3.5 py-2 font-semibold">
                      {r.precision}
                      {r.note && <span className="ml-1.5 text-[10px] opacity-65">({r.note})</span>}
                    </td>
                    <td className="px-3.5 py-2 text-right tabular-nums">{r.batchSize}</td>
                    <td className="px-3.5 py-2 text-right tabular-nums">{r.p50Ms.toFixed(2)}</td>
                    <td className="px-3.5 py-2 text-right tabular-nums">{r.p95Ms.toFixed(2)}</td>
                    <td className="px-3.5 py-2 text-right tabular-nums">{r.vecPerSec.toFixed(1)} vec/s</td>
                    <td
                      className="px-3.5 py-2 text-right font-bold tabular-nums"
                      style={{ color: r.speedupVsCpu > 1 ? 'var(--md-ext-success)' : undefined }}
                    >
                      {r.speedupVsCpu.toFixed(2)}x
                    </td>
                    <td className="px-3.5 py-2 text-right tabular-nums">{r.cosine.toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </MagicBentoCard>
      )}
    </div>
  );
}
