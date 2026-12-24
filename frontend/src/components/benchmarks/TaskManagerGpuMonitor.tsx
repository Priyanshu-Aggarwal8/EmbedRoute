import { useId } from 'react';
import type { GpuStatusResponse } from '@/api/schemas';
import { RefreshIcon } from '@/components/ui/Icons';
import { Badge, Button, M3Switch } from '@/components/ui/Primitives';

export interface GpuMonitorSample {
  readonly label: string;
  readonly gpuUtilPct: number | null;
  readonly memUtilPct: number | null;
  readonly gpuMemUsedMb: number | null;
  readonly gpuMemTotalMb: number | null;
  readonly selfGpuMemMb: number | null;
  readonly processRssMb: number | null;
  readonly weightMb: number;
  readonly tempC: number | null;
  readonly powerW: number | null;
  readonly powerLimitW: number | null;
}

const MAX_WINDOW = 60;

function formatGb(mb: number | null | undefined): string {
  if (mb === null || mb === undefined || !Number.isFinite(mb)) return 'n/a';
  return `${(mb / 1024).toFixed(1)} GB`;
}

function shortProcessName(raw: string): string {
  const parts = raw.split(/[\\/]/);
  return parts[parts.length - 1] || raw;
}

function GridChartPanel({
  title,
  valueLabel,
  series,
  secondarySeries,
  maxValue,
  strokeColor,
  secondaryColor,
  heightClass = 'h-[116px]',
  ariaLabel,
  footerHint,
}: {
  readonly title: string;
  readonly valueLabel: string;
  readonly series: readonly (number | null)[];
  readonly secondarySeries?: readonly (number | null)[];
  readonly maxValue: number;
  readonly strokeColor: string;
  readonly secondaryColor?: string;
  readonly heightClass?: string;
  readonly ariaLabel: string;
  readonly footerHint?: string;
}) {
  const uid = useId().replace(/:/g, '');
  const W = 520;
  const H = 120;
  const safeMax = Math.max(maxValue, 0.01);

  const buildPath = (vals: readonly (number | null)[]) => {
    const startIdx = Math.max(0, MAX_WINDOW - vals.length);
    const pts: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) continue;
      const slot = startIdx + i;
      const x = (slot / (MAX_WINDOW - 1)) * W;
      const y = H - (Math.min(safeMax, Math.max(0, v)) / safeMax) * (H - 4) - 2;
      pts.push({ x, y });
    }
    if (pts.length === 0) return { line: '', area: '' };
    const first = pts[0]!;
    const last = pts[pts.length - 1]!;
    if (pts.length === 1) {
      const line = `M ${Math.max(0, first.x - 10).toFixed(1)} ${first.y.toFixed(1)} L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
      const area = `${line} L ${last.x.toFixed(1)} ${H} L ${Math.max(0, first.x - 10).toFixed(1)} ${H} Z`;
      return { line, area };
    }
    const line = pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(' ');
    const area = `${line} L ${last.x.toFixed(1)} ${H} L ${first.x.toFixed(1)} ${H} Z`;
    return { line, area };
  };

  const pri = buildPath(series);
  const sec = secondarySeries ? buildPath(secondarySeries) : { line: '', area: '' };

  return (
    <div className="min-w-0 space-y-1">
      <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
        <span className="truncate font-semibold" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
          {title}
        </span>
        <span className="shrink-0 font-bold tabular-nums" style={{ color: 'var(--md-sys-color-on-surface)' }}>
          {valueLabel}
        </span>
      </div>
      <div
        className={`relative overflow-hidden rounded-[3px] border ${heightClass}`}
        style={{
          backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 94%, transparent)',
          borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 42%, var(--md-sys-color-outline-variant))',
        }}
      >
        <svg
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          className="block h-full w-full"
          role="img"
          aria-label={ariaLabel}
        >
          <defs>
            <pattern id={`${uid}-grid`} width="40" height="24" patternUnits="userSpaceOnUse">
              <path
                d="M 40 0 L 0 0 0 24"
                fill="none"
                stroke="var(--md-sys-color-outline-variant)"
                strokeOpacity="0.34"
                strokeWidth="0.9"
              />
            </pattern>
          </defs>
          <rect width={W} height={H} fill={`url(#${uid}-grid)`} />
          {sec.area && secondaryColor && (
            <path d={sec.area} fill={secondaryColor} fillOpacity="0.16" />
          )}
          {pri.area && <path d={pri.area} fill={strokeColor} fillOpacity="0.24" />}
          {sec.line && secondaryColor && (
            <path
              d={sec.line}
              fill="none"
              stroke={secondaryColor}
              strokeWidth="1.6"
              strokeDasharray="4 3"
              vectorEffect="non-scaling-stroke"
            />
          )}
          {pri.line && (
            <path
              d={pri.line}
              fill="none"
              stroke={strokeColor}
              strokeWidth="1.8"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        {footerHint && (
          <span
            className="pointer-events-none absolute right-2 bottom-1 font-mono text-[9.5px] opacity-60"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            {footerHint}
          </span>
        )}
      </div>
    </div>
  );
}

export function TaskManagerGpuMonitor({
  gpuStatus,
  samples,
  busy,
  monitorLive,
  onToggleMonitor,
  onSampleNow,
}: {
  readonly gpuStatus: GpuStatusResponse | null;
  readonly samples: readonly GpuMonitorSample[];
  readonly busy: boolean;
  readonly monitorLive: boolean;
  readonly onToggleMonitor: (next: boolean) => void;
  readonly onSampleNow: () => void;
}) {
  const hasNvidia = gpuStatus?.telemetry_source === 'nvidia-smi' && Boolean(gpuStatus.nvidia?.gpus[0]);
  const nv = gpuStatus?.nvidia?.gpus[0] ?? null;
  const latest = samples[samples.length - 1] ?? null;

  const activeAdapterEntry =
    gpuStatus?.adapters.find((a) =>
      gpuStatus.active_adapter.toLowerCase().includes(a.name.toLowerCase()),
    ) ?? gpuStatus?.adapters[0] ?? null;

  const sortedProcesses = [...(gpuStatus?.nvidia?.processes ?? [])].sort((a, b) => {
    if (a.is_self !== b.is_self) return a.is_self ? -1 : 1;
    const am = a.used_memory_mb ?? -1;
    const bm = b.used_memory_mb ?? -1;
    if (am !== bm) return bm - am;
    return a.pid - b.pid;
  });

  const powerMax = Math.max(
    nv?.power_limit_w ?? 0,
    ...samples.map((s) => s.powerW ?? 0),
    60,
  );
  const processMemMax = Math.max(
    ...samples.map((s) => Math.max(s.processRssMb ?? 0, s.weightMb)),
    128,
  ) * 1.25;

  return (
    <div
      className="space-y-4 rounded-3xl border p-4 sm:p-5"
      style={{
        backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-low) 92%, transparent)',
        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 60%, transparent)',
      }}
    >
      {/* Task Manager Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-3" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)' }}>
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="text-xl font-black tracking-tight uppercase sm:text-2xl">GPU</h2>
          <Badge tone={busy ? 'warn' : monitorLive ? 'ok' : 'neutral'}>
            <span
              className={busy || monitorLive ? 'status-sonar mr-1 h-1.5 w-1.5 rounded-full' : 'mr-1 h-1.5 w-1.5 rounded-full'}
              style={{ backgroundColor: 'currentColor' }}
            />
            {busy ? 'BENCHMARKING · 0.75s' : monitorLive ? 'LIVE · 1.5s' : 'PAUSED'}
          </Badge>
          <Badge tone={hasNvidia ? 'info' : 'neutral'}>
            {hasNvidia ? 'nvidia-smi' : 'process+weights'}
          </Badge>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <span className="font-mono text-xs font-semibold sm:text-sm" style={{ color: 'var(--md-sys-color-on-surface)' }}>
            {nv?.name ?? gpuStatus?.active_adapter ?? 'Detecting GPU adapter...'}
          </span>
          <M3Switch checked={monitorLive} onChange={onToggleMonitor} label="Live" />
          <Button size="sm" variant="outlined" onClick={onSampleNow}>
            <RefreshIcon className="h-3.5 w-3.5" />
            <span>Sample</span>
          </Button>
        </div>
      </div>

      {/* 2x2 Task Manager Engine Grid */}
      {hasNvidia ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <GridChartPanel
            title="GPU Compute / 3D"
            valueLabel={latest?.gpuUtilPct !== null && latest?.gpuUtilPct !== undefined ? `${latest.gpuUtilPct.toFixed(0)}%` : 'n/a'}
            series={samples.map((s) => s.gpuUtilPct)}
            maxValue={100}
            strokeColor="var(--md-sys-color-primary)"
            heightClass="h-[118px] sm:h-[132px]"
            ariaLabel="Live GPU core utilization percentage"
            footerHint="60s window"
          />
          <GridChartPanel
            title="Memory Controller"
            valueLabel={latest?.memUtilPct !== null && latest?.memUtilPct !== undefined ? `${latest.memUtilPct.toFixed(0)}%` : 'n/a'}
            series={samples.map((s) => s.memUtilPct)}
            maxValue={100}
            strokeColor="var(--md-sys-color-tertiary)"
            heightClass="h-[118px] sm:h-[132px]"
            ariaLabel="Live GPU memory controller utilization"
            footerHint="bandwidth"
          />
          <GridChartPanel
            title="Power Draw"
            valueLabel={
              latest?.powerW !== null && latest?.powerW !== undefined
                ? `${latest.powerW.toFixed(1)} W`
                : 'n/a'
            }
            series={samples.map((s) => s.powerW)}
            maxValue={powerMax}
            strokeColor="var(--md-ext-warn)"
            heightClass="h-[118px] sm:h-[132px]"
            ariaLabel="Live GPU power draw in watts"
            footerHint={nv?.power_limit_w ? `cap ${nv.power_limit_w.toFixed(0)} W` : `scale ${powerMax.toFixed(0)} W`}
          />
          <GridChartPanel
            title="Temperature"
            valueLabel={
              latest?.tempC !== null && latest?.tempC !== undefined
                ? `${latest.tempC.toFixed(0)} °C`
                : 'n/a'
            }
            series={samples.map((s) => s.tempC)}
            maxValue={100}
            strokeColor="var(--md-ext-success)"
            heightClass="h-[118px] sm:h-[132px]"
            ariaLabel="Live GPU temperature in Celsius"
            footerHint="0–100 °C"
          />
        </div>
      ) : (
        <div
          className="rounded-xl border border-dashed px-4 py-3 font-mono text-xs"
          style={{
            borderColor: 'var(--md-sys-color-outline-variant)',
            color: 'var(--md-sys-color-on-surface-variant)',
          }}
        >
          Core/power/temperature engine graphs require <code className="font-bold">nvidia-smi</code>. Showing live host process RSS and exact GPU weight buffer memory below (no fabricated utilization metrics).
        </div>
      )}

      {/* Full-Width Horizontal Memory Strips (Exact Task Manager style) */}
      <div className="space-y-3">
        {hasNvidia && nv?.memory_total_mb ? (
          <GridChartPanel
            title="Dedicated GPU memory"
            valueLabel={`${formatGb(nv.memory_used_mb)} / ${formatGb(nv.memory_total_mb)}`}
            series={samples.map((s) => s.gpuMemUsedMb)}
            maxValue={nv.memory_total_mb}
            strokeColor="var(--md-sys-color-primary)"
            heightClass="h-[64px]"
            ariaLabel="Dedicated GPU VRAM usage strip"
            footerHint={`${nv.memory_used_mb?.toFixed(0) ?? 0} / ${nv.memory_total_mb.toFixed(0)} MiB`}
          />
        ) : null}

        <GridChartPanel
          title="EmbedRoute process RSS & resident weight buffers"
          valueLabel={`${latest?.processRssMb?.toFixed(0) ?? '—'} MB RSS · ${(latest?.weightMb ?? 0).toFixed(1)} MB weights`}
          series={samples.map((s) => s.processRssMb)}
          secondarySeries={samples.map((s) => s.weightMb)}
          maxValue={processMemMax}
          strokeColor="var(--md-ext-success)"
          secondaryColor="var(--md-sys-color-primary)"
          heightClass="h-[64px]"
          ariaLabel="EmbedRoute server process RSS and resident GPU weight buffers"
          footerHint={`dashed = model weights`}
        />
      </div>

      {/* Bottom Task Manager Counters + Hardware Specs */}
      <div
        className="space-y-4 border-t pt-4"
        style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)' }}
      >
        {/* Big Stacked Readouts */}
        <div className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4">
          <div>
            <div className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Utilization
            </div>
            <div className="font-mono text-2xl font-bold tabular-nums">
              {nv?.utilization_gpu_pct !== null && nv?.utilization_gpu_pct !== undefined
                ? `${nv.utilization_gpu_pct.toFixed(0)}%`
                : 'n/a'}
            </div>
          </div>
          <div>
            <div className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Dedicated VRAM
            </div>
            <div className="font-mono text-lg font-bold tabular-nums sm:text-xl">
              {nv ? `${formatGb(nv.memory_used_mb)} / ${formatGb(nv.memory_total_mb)}` : 'n/a'}
            </div>
          </div>
          <div>
            <div className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Process / Weights
            </div>
            <div className="font-mono text-lg font-bold tabular-nums sm:text-xl">
              {latest?.processRssMb !== null && latest?.processRssMb !== undefined
                ? `${latest.processRssMb.toFixed(0)} MB`
                : 'n/a'}
              <span className="ml-1 text-xs font-normal opacity-70">
                / {(latest?.weightMb ?? 0).toFixed(1)} MB
              </span>
            </div>
          </div>
          <div>
            <div className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Temperature
            </div>
            <div className="font-mono text-2xl font-bold tabular-nums">
              {nv?.temperature_c !== null && nv?.temperature_c !== undefined
                ? `${nv.temperature_c.toFixed(0)} °C`
                : 'n/a'}
            </div>
          </div>
        </div>

        {/* Spec Key/Value Table */}
        <dl className="grid grid-cols-1 gap-x-8 gap-y-1.5 border-t pt-3 font-mono text-[11px] sm:grid-cols-2 lg:grid-cols-3" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 30%, transparent)' }}>
          <div className="flex justify-between gap-2">
            <dt style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>Driver version:</dt>
            <dd className="truncate font-semibold">{nv?.driver_version ?? activeAdapterEntry?.driver ?? 'n/a'}</dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>Backend:</dt>
            <dd className="truncate font-semibold">{gpuStatus?.active_backend.toUpperCase() ?? 'n/a'}</dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>PCI bus ID:</dt>
            <dd className="truncate font-semibold">{nv?.pci_bus_id ?? 'n/a'}</dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>Core / Mem clock:</dt>
            <dd className="truncate font-semibold tabular-nums">
              {nv?.clock_graphics_mhz ? `${nv.clock_graphics_mhz.toFixed(0)} MHz` : 'n/a'}
              {nv?.clock_memory_mhz ? ` / ${nv.clock_memory_mhz.toFixed(0)} MHz` : ''}
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>P-State / F16:</dt>
            <dd className="truncate font-semibold">
              {nv?.pstate ?? 'n/a'} · {activeAdapterEntry?.supports_shader_f16 ? 'SHADER_F16' : 'f16_packed'}
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>Server PID / Free:</dt>
            <dd className="truncate font-semibold tabular-nums">
              {gpuStatus?.pid ?? 'n/a'}
              {nv?.memory_free_mb ? ` · ${formatGb(nv.memory_free_mb)} free` : ''}
            </dd>
          </div>
        </dl>
      </div>

      {/* Active GPU Processes & Resident Weight Buffers */}
      <div className="grid grid-cols-1 gap-4 border-t pt-3 lg:grid-cols-2" style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)' }}>
        <div className="min-w-0 space-y-1.5">
          <div className="flex items-center justify-between font-mono text-[10.5px] font-bold uppercase">
            <span>GPU Compute Processes</span>
            <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              {sortedProcesses.length} tracked
            </span>
          </div>
          <div className="max-h-40 overflow-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
            <table className="w-full border-collapse text-left font-mono text-[11px]">
              <thead className="sticky top-0" style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                <tr>
                  <th className="px-2.5 py-1.5">PID</th>
                  <th className="px-2.5 py-1.5">Process</th>
                  <th className="px-2.5 py-1.5 text-right">VRAM</th>
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                {sortedProcesses.length > 0 ? (
                  sortedProcesses.slice(0, 8).map((p) => (
                    <tr
                      key={p.pid}
                      style={p.is_self ? { backgroundColor: 'color-mix(in srgb, var(--md-sys-color-primary) 12%, transparent)' } : undefined}
                    >
                      <td className="px-2.5 py-1 tabular-nums">{p.pid}</td>
                      <td className="max-w-[12rem] truncate px-2.5 py-1" title={p.process_name}>
                        {shortProcessName(p.process_name)}
                        {p.is_self && <span className="ml-1.5 text-[9.5px] font-bold" style={{ color: 'var(--md-sys-color-primary)' }}>SELF</span>}
                      </td>
                      <td className="px-2.5 py-1 text-right tabular-nums">
                        {p.used_memory_mb !== null && p.used_memory_mb !== undefined
                          ? `${p.used_memory_mb.toFixed(0)} MiB`
                          : 'N/A'}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={3} className="px-2.5 py-2.5 text-center opacity-70">
                      {hasNvidia ? 'No GPU compute processes reported.' : 'nvidia-smi unavailable on this adapter.'}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="min-w-0 space-y-1.5">
          <div className="flex items-center justify-between font-mono text-[10.5px] font-bold uppercase">
            <span>Resident Model Weight Buffers</span>
            <span className="tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
              {((gpuStatus?.total_weight_bytes ?? 0) / (1024 * 1024)).toFixed(2)} MB total
            </span>
          </div>
          <div className="max-h-40 overflow-auto rounded-xl border" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
            <table className="w-full border-collapse text-left font-mono text-[11px]">
              <thead className="sticky top-0" style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                <tr>
                  <th className="px-2.5 py-1.5">Model</th>
                  <th className="px-2.5 py-1.5">Prec</th>
                  <th className="px-2.5 py-1.5 text-right">Dim</th>
                  <th className="px-2.5 py-1.5 text-right">Weights</th>
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                {(gpuStatus?.loaded_models ?? []).length > 0 ? (
                  gpuStatus!.loaded_models.map((m) => (
                    <tr key={m.id}>
                      <td className="max-w-[10rem] truncate px-2.5 py-1">{m.id}</td>
                      <td className="px-2.5 py-1">{m.precision}</td>
                      <td className="px-2.5 py-1 text-right tabular-nums">{m.dim}d</td>
                      <td className="px-2.5 py-1 text-right tabular-nums">
                        {m.weight_bytes ? `${(m.weight_bytes / (1024 * 1024)).toFixed(2)} MB` : 'n/a'}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={4} className="px-2.5 py-2.5 text-center opacity-70">
                      Connect to running server to inspect resident model buffers.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
