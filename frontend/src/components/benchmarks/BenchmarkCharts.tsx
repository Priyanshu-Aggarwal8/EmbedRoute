import { useId, useState } from 'react';
import { cn } from '@/lib/utils';

export interface GroupedBarSeries {
  readonly key: string;
  readonly label: string;
  readonly color: string;
  readonly values: readonly (number | null)[];
  readonly formatValue?: (v: number) => string;
}

export function GroupedBarChart({
  categories,
  series,
  unit = '',
  ariaLabel,
  height = 248,
  valueFormatter,
  maxValue,
}: {
  readonly categories: readonly string[];
  readonly series: readonly GroupedBarSeries[];
  readonly unit?: string;
  readonly ariaLabel: string;
  readonly height?: number;
  readonly valueFormatter?: (v: number) => string;
  readonly maxValue?: number;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const activeIdx =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < categories.length ? hoverIdx : null;

  const fmt = (v: number): string => {
    if (valueFormatter) return valueFormatter(v);
    if (v >= 1000) return `${v.toFixed(0)}${unit}`;
    if (v >= 100) return `${v.toFixed(1)}${unit}`;
    return `${v.toFixed(2)}${unit}`;
  };

  const allVals = series.flatMap((s) => s.values.filter((v): v is number => v !== null && Number.isFinite(v)));
  const rawMax = allVals.length > 0 ? Math.max(...allVals, 0.01) : 1;
  const maxVal = maxValue !== undefined && maxValue > 0 ? maxValue : rawMax * 1.14;

  const W = 720;
  const H = height;
  const padL = 54;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baselineY = padT + plotH;

  const groupCount = Math.max(1, categories.length);
  const groupW = plotW / groupCount;
  const innerPad = Math.min(18, groupW * 0.16);
  const availW = Math.max(8, groupW - innerPad * 2);
  const sCount = Math.max(1, series.length);
  const barGap = Math.min(5, availW * 0.08);
  const barW = Math.max(5, (availW - barGap * (sCount - 1)) / sCount);

  const ticks = [1, 0.75, 0.5, 0.25, 0].map((f) => maxVal * f);
  const activeLeftPct = activeIdx !== null ? ((padL + (activeIdx + 0.5) * groupW) / W) * 100 : 50;
  const alignRight = activeLeftPct > 60;

  return (
    <div className="space-y-3 select-none">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px]">
        {series.map((s) => (
          <span key={s.key} className="inline-flex items-center gap-1.5 font-mono">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: s.color }} />
            <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>{s.label}</span>
          </span>
        ))}
      </div>

      <div className="relative overflow-x-auto pb-1" onMouseLeave={() => setHoverIdx(null)}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto min-h-[190px] w-full min-w-[460px] sm:min-w-0"
          role="img"
          aria-label={ariaLabel}
        >
          {ticks.map((val, i) => {
            const y = padT + (i / 4) * plotH;
            return (
              <g key={i}>
                <line
                  x1={padL}
                  x2={W - padR}
                  y1={y}
                  y2={y}
                  stroke="var(--md-sys-color-outline-variant)"
                  strokeOpacity="0.4"
                  strokeDasharray="3 4"
                  strokeWidth="1"
                />
                <text
                  x={padL - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fill="var(--md-sys-color-on-surface-variant)"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  opacity="0.78"
                >
                  {val >= 1000
                    ? `${(val / 1000).toFixed(1)}k`
                    : val >= 10
                      ? val.toFixed(0)
                      : maxValue !== undefined && maxValue <= 2
                        ? val.toFixed(2)
                        : val.toFixed(1)}
                </text>
              </g>
            );
          })}

          {categories.map((cat, gIdx) => {
            const gx = padL + gIdx * groupW;
            const isHovered = gIdx === activeIdx;
            return (
              <g key={cat + gIdx}>
                {isHovered && (
                  <rect
                    x={gx + 2}
                    y={padT}
                    width={groupW - 4}
                    height={plotH}
                    rx="8"
                    fill="var(--md-sys-color-primary)"
                    fillOpacity="0.06"
                  />
                )}
                {series.map((s, sIdx) => {
                  const raw = s.values[gIdx];
                  if (raw === null || raw === undefined || !Number.isFinite(raw) || raw < 0) {
                    return null;
                  }
                  const h = Math.max(2, (raw / maxVal) * plotH);
                  const bx = gx + innerPad + sIdx * (barW + barGap);
                  const by = baselineY - h;
                  return (
                    <rect
                      key={s.key}
                      x={bx}
                      y={by}
                      width={barW}
                      height={h}
                      rx="3"
                      fill={s.color}
                      fillOpacity={activeIdx === null || isHovered ? 0.92 : 0.45}
                      className="transition-opacity duration-150"
                    >
                      <title>{`${cat} · ${s.label}: ${s.formatValue ? s.formatValue(raw) : fmt(raw)}`}</title>
                    </rect>
                  );
                })}
                <text
                  x={gx + groupW / 2}
                  y={H - 10}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontFamily="var(--font-mono)"
                  fontWeight={isHovered ? '700' : '400'}
                  fill={
                    isHovered
                      ? 'var(--md-sys-color-primary)'
                      : 'var(--md-sys-color-on-surface-variant)'
                  }
                >
                  {cat}
                </text>
                <rect
                  x={gx}
                  y={padT}
                  width={groupW}
                  height={plotH + padB}
                  fill="transparent"
                  className="cursor-pointer"
                  onMouseEnter={() => setHoverIdx(gIdx)}
                  onClick={() => setHoverIdx(gIdx)}
                />
              </g>
            );
          })}

          <line
            x1={padL}
            x2={W - padR}
            y1={baselineY}
            y2={baselineY}
            stroke="var(--md-sys-color-outline-variant)"
            strokeWidth="1"
          />
        </svg>

        {activeIdx !== null && categories[activeIdx] && (
          <div
            style={{
              left: alignRight ? undefined : `calc(${Math.min(82, activeLeftPct)}% + 8px)`,
              right: alignRight ? `calc(${Math.min(82, 100 - activeLeftPct)}% + 8px)` : undefined,
              top: '6px',
              backgroundColor: 'var(--md-sys-color-surface-container-highest)',
              borderColor: 'var(--md-sys-color-outline-variant)',
              color: 'var(--md-sys-color-on-surface)',
            }}
            className="pointer-events-none hidden min-w-40 rounded-xl border px-3 py-2 text-[11px] shadow-xl backdrop-blur-md sm:absolute sm:block"
          >
            <div
              className="mb-1 font-mono text-[10px] font-bold uppercase"
              style={{ color: 'var(--md-sys-color-primary)' }}
            >
              {categories[activeIdx]}
            </div>
            <div className="space-y-1">
              {series.map((s) => {
                const v = s.values[activeIdx];
                return (
                  <div key={s.key} className="flex items-center justify-between gap-3 font-mono">
                    <span className="inline-flex items-center gap-1.5 opacity-85">
                      <span className="h-2 w-2 rounded-sm" style={{ backgroundColor: s.color }} />
                      <span className="max-w-28 truncate">{s.label}</span>
                    </span>
                    <span className="font-semibold tabular-nums">
                      {v === null || v === undefined ? 'n/a' : s.formatValue ? s.formatValue(v) : fmt(v)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export interface HorizontalSpeedupItem {
  readonly id: string;
  readonly label: string;
  readonly value: number;
  readonly detail: string;
  readonly color?: string;
}

export function HorizontalSpeedupChart({
  items,
  baseline = 1,
  baselineLabel = '1.0x CPU baseline',
}: {
  readonly items: readonly HorizontalSpeedupItem[];
  readonly baseline?: number;
  readonly baselineLabel?: string;
}) {
  const maxVal = Math.max(...items.map((i) => i.value), baseline, 1);
  const baselinePct = Math.min(100, (baseline / maxVal) * 100);

  return (
    <div className="space-y-2.5">
      <div className="space-y-2">
        {items.map((item) => {
          const pct = Math.max(1.5, Math.min(100, (item.value / maxVal) * 100));
          const isRegression = item.value < baseline;
          const barColor =
            item.color ?? (isRegression ? 'var(--md-sys-color-error)' : 'var(--md-sys-color-primary)');
          return (
            <div key={item.id} className="space-y-1">
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                <span className="min-w-0 truncate font-semibold" style={{ color: 'var(--md-sys-color-on-surface)' }}>
                  {item.label}
                </span>
                <span className="flex shrink-0 items-center gap-2 tabular-nums">
                  <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>{item.detail}</span>
                  <span
                    className="font-bold"
                    style={{
                      color: isRegression ? 'var(--md-sys-color-error)' : 'var(--md-ext-success)',
                    }}
                  >
                    {item.value.toFixed(2)}x
                  </span>
                </span>
              </div>
              <div
                className="relative h-3 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: 'var(--md-sys-color-surface-container-highest)' }}
              >
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${pct}%`, backgroundColor: barColor }}
                />
                {baseline > 0 && baselinePct > 1 && baselinePct < 98 && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-y-0 w-[1.5px] opacity-80"
                    style={{
                      left: `${baselinePct}%`,
                      backgroundColor: 'var(--md-sys-color-on-surface)',
                    }}
                  />
                )}
              </div>
            </div>
          );
        })}
      </div>
      <div
        className="flex flex-wrap items-center justify-between gap-2 pt-1 font-mono text-[10px]"
        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
      >
        <span>Marker line: {baselineLabel}</span>
        <span>Red bars indicate CPU outperformed GPU on small dispatch</span>
      </div>
    </div>
  );
}

export interface LiveSeriesPoint {
  readonly label: string;
  readonly primary: number;
  readonly secondary?: number | null;
  readonly primaryText: string;
  readonly secondaryText?: string;
}

function catmullRom(pts: readonly { x: number; y: number }[], baselineY: number): {
  line: string;
  area: string;
} {
  if (pts.length === 0) return { line: '', area: '' };
  const first = pts[0]!;
  if (pts.length === 1) {
    return {
      line: `M ${first.x} ${first.y}`,
      area: `M ${first.x} ${baselineY} L ${first.x} ${first.y} L ${first.x} ${baselineY} Z`,
    };
  }
  const tension = 0.22;
  let line = `M ${first.x.toFixed(2)} ${first.y.toFixed(2)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)]!;
    const p1 = pts[i]!;
    const p2 = pts[i + 1]!;
    const p3 = pts[Math.min(pts.length - 1, i + 2)]!;
    const cp1x = p1.x + (p2.x - p0.x) * tension;
    const cp1y = Math.min(baselineY, Math.max(4, p1.y + (p2.y - p0.y) * tension));
    const cp2x = p2.x - (p3.x - p1.x) * tension;
    const cp2y = Math.min(baselineY, Math.max(4, p2.y - (p3.y - p1.y) * tension));
    line += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
  }
  const last = pts[pts.length - 1]!;
  return {
    line,
    area: `${line} L ${last.x.toFixed(2)} ${baselineY.toFixed(2)} L ${first.x.toFixed(2)} ${baselineY.toFixed(2)} Z`,
  };
}

export function LiveMetricSplineChart({
  data,
  primaryLabel,
  secondaryLabel,
  primaryColor = 'var(--md-sys-color-primary)',
  secondaryColor = 'var(--md-ext-success)',
  maxValue,
  unit = '',
  referenceLine,
  referenceLabel,
  ariaLabel,
  height = 200,
}: {
  readonly data: readonly LiveSeriesPoint[];
  readonly primaryLabel: string;
  readonly secondaryLabel?: string;
  readonly primaryColor?: string;
  readonly secondaryColor?: string;
  readonly maxValue: number;
  readonly unit?: string;
  readonly referenceLine?: number;
  readonly referenceLabel?: string;
  readonly ariaLabel: string;
  readonly height?: number;
}) {
  const uid = useId().replace(/:/g, '');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const safeMax = Math.max(maxValue, 0.01);
  const W = 460;
  const H = height;
  const padL = 50;
  const padR = 14;
  const padT = 18;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baselineY = padT + plotH;

  const primaryCoords = data.map((d, i) => ({
    x: data.length === 1 ? padL + plotW / 2 : padL + (i / (data.length - 1)) * plotW,
    y: baselineY - (Math.min(safeMax, Math.max(0, d.primary)) / safeMax) * plotH,
  }));
  const secondaryCoords = secondaryLabel
    ? data
        .map((d, i) =>
          d.secondary === null || d.secondary === undefined
            ? null
            : {
                x: data.length === 1 ? padL + plotW / 2 : padL + (i / (data.length - 1)) * plotW,
                y: baselineY - (Math.min(safeMax, Math.max(0, d.secondary)) / safeMax) * plotH,
              },
        )
        .filter((p): p is { x: number; y: number } => p !== null)
    : [];

  const priPath = catmullRom(primaryCoords, baselineY);
  const secPath = catmullRom(secondaryCoords, baselineY);

  const activeIdx =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < data.length
      ? hoverIdx
      : Math.max(0, data.length - 1);
  const activePt = data[activeIdx];
  const activeCoord = primaryCoords[activeIdx];
  const refY =
    referenceLine !== undefined && referenceLine <= safeMax
      ? baselineY - (referenceLine / safeMax) * plotH
      : null;

  return (
    <div className="space-y-2 select-none" onMouseLeave={() => setHoverIdx(null)}>
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-3 font-mono">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: primaryColor }} />
            <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>{primaryLabel}</span>
          </span>
          {secondaryLabel && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: secondaryColor }} />
              <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>{secondaryLabel}</span>
            </span>
          )}
        </div>
        {activePt && (
          <span className="font-mono text-[11px] font-bold tabular-nums" style={{ color: primaryColor }}>
            {activePt.label}: {activePt.primaryText}
            {activePt.secondaryText ? ` · ${activePt.secondaryText}` : ''}
          </span>
        )}
      </div>

      {data.length === 0 ? (
        <div
          className="flex h-36 items-center justify-center rounded-2xl border border-dashed font-mono text-xs"
          style={{
            borderColor: 'var(--md-sys-color-outline-variant)',
            color: 'var(--md-sys-color-on-surface-variant)',
          }}
        >
          Waiting for telemetry samples...
        </div>
      ) : (
        <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto min-h-[155px] w-full" role="img" aria-label={ariaLabel}>
          <defs>
            <linearGradient id={`${uid}-p`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={primaryColor} stopOpacity="0.34" />
              <stop offset="100%" stopColor={primaryColor} stopOpacity="0.02" />
            </linearGradient>
            <linearGradient id={`${uid}-s`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={secondaryColor} stopOpacity="0.18" />
              <stop offset="100%" stopColor={secondaryColor} stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {[1, 0.5, 0].map((f, i) => {
            const val = safeMax * f;
            const y = padT + (1 - f) * plotH;
            return (
              <g key={i}>
                <line
                  x1={padL}
                  x2={W - padR}
                  y1={y}
                  y2={y}
                  stroke="var(--md-sys-color-outline-variant)"
                  strokeOpacity="0.38"
                  strokeDasharray="3 4"
                />
                <text
                  x={padL - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize="11.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--md-sys-color-on-surface-variant)"
                  opacity="0.82"
                >
                  {val >= 1000 ? `${(val / 1000).toFixed(1)}k` : val.toFixed(0)}
                  {unit}
                </text>
              </g>
            );
          })}

          {refY !== null && referenceLabel && (
            <g>
              <line
                x1={padL}
                x2={W - padR}
                y1={refY}
                y2={refY}
                stroke="var(--md-ext-warn)"
                strokeDasharray="5 4"
                strokeWidth="1.2"
                strokeOpacity="0.85"
              />
              <text
                x={W - padR - 4}
                y={Math.max(12, refY - 4)}
                textAnchor="end"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--md-ext-warn)"
              >
                {referenceLabel}
              </text>
            </g>
          )}

          {secPath.area && <path d={secPath.area} fill={`url(#${uid}-s)`} />}
          {priPath.area && <path d={priPath.area} fill={`url(#${uid}-p)`} />}
          {secPath.line && (
            <path d={secPath.line} fill="none" stroke={secondaryColor} strokeWidth="2" strokeLinecap="round" />
          )}
          {priPath.line && (
            <path d={priPath.line} fill="none" stroke={primaryColor} strokeWidth="2.4" strokeLinecap="round" />
          )}

          {data.length === 1 && activeCoord && (
            <line
              x1={padL}
              x2={W - padR}
              y1={activeCoord.y}
              y2={activeCoord.y}
              stroke={primaryColor}
              strokeOpacity="0.35"
              strokeDasharray="4 4"
              strokeWidth="1.4"
            />
          )}

          {activeCoord && (
            <g>
              <line
                x1={activeCoord.x}
                x2={activeCoord.x}
                y1={activeCoord.y}
                y2={baselineY}
                stroke={primaryColor}
                strokeOpacity="0.55"
                strokeWidth="1.4"
              />
              <circle cx={activeCoord.x} cy={activeCoord.y} r="7.5" fill={primaryColor} fillOpacity="0.22" />
              <circle cx={activeCoord.x} cy={activeCoord.y} r="4.2" fill={primaryColor} />
            </g>
          )}

          {data.map((pt, i) => {
            const x = primaryCoords[i]!.x;
            const hitW = data.length > 1 ? plotW / data.length : plotW;
            const showLabel =
              data.length <= 6 || i === 0 || i === data.length - 1 || i === Math.floor(data.length / 2);
            return (
              <g key={`${pt.label}-${i}`}>
                {showLabel && (
                  <text
                    x={x}
                    y={H - 7}
                    textAnchor="middle"
                    fontSize="11.5"
                    fontFamily="var(--font-mono)"
                    fill="var(--md-sys-color-on-surface-variant)"
                    opacity="0.78"
                  >
                    {pt.label}
                  </text>
                )}
                <rect
                  x={x - hitW / 2}
                  y={padT}
                  width={hitW}
                  height={plotH + padB}
                  fill="transparent"
                  className="cursor-pointer"
                  onMouseEnter={() => setHoverIdx(i)}
                  onClick={() => setHoverIdx(i)}
                />
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

export interface MemoryBreakdownItem {
  readonly id: string;
  readonly label: string;
  readonly subtitle?: string;
  readonly segments: readonly {
    readonly key: string;
    readonly label: string;
    readonly bytes: number | null | undefined;
    readonly color: string;
  }[];
  readonly peakEstimateBytes?: number | null;
  readonly processRssBytes?: number | null;
}

function formatChartBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return 'n/a';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

export function MemoryBreakdownBars({
  items,
  className,
}: {
  readonly items: readonly MemoryBreakdownItem[];
  readonly className?: string;
}) {
  const totals = items.map((item) =>
    item.segments.reduce(
      (sum, seg) =>
        sum + (seg.bytes !== null && seg.bytes !== undefined && Number.isFinite(seg.bytes) ? Math.max(0, seg.bytes) : 0),
      0,
    ),
  );
  const maxTotal = Math.max(...totals, 1);
  const legend = items[0]?.segments ?? [];

  return (
    <div className={cn('space-y-3', className)}>
      {legend.length > 0 && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 font-mono text-[11px]">
          {legend.map((seg) => (
            <span key={seg.key} className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: seg.color }} />
              <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>{seg.label}</span>
            </span>
          ))}
        </div>
      )}

      <div className="space-y-3">
        {items.map((item, idx) => {
          const total = totals[idx] ?? 0;
          const rowPct = total > 0 ? Math.max(3, (total / maxTotal) * 100) : 0;
          return (
            <div key={item.id} className="space-y-1">
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  <span className="font-bold">{item.label}</span>
                  {item.subtitle && (
                    <span className="opacity-70" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                      {item.subtitle}
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2.5 tabular-nums">
                  <span style={{ color: 'var(--md-sys-color-primary)' }}>
                    buf {formatChartBytes(total)}
                  </span>
                  {item.peakEstimateBytes !== undefined && item.peakEstimateBytes !== null && (
                    <span style={{ color: 'var(--md-ext-warn)' }}>
                      peak {formatChartBytes(item.peakEstimateBytes)}
                    </span>
                  )}
                  <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    RSS {formatChartBytes(item.processRssBytes)}
                  </span>
                </div>
              </div>
              <div
                className="flex h-3 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: 'var(--md-sys-color-surface-container-highest)' }}
              >
                <div className="flex h-full overflow-hidden rounded-full transition-all duration-300" style={{ width: `${rowPct}%` }}>
                  {item.segments.map((seg) => {
                    const val =
                      seg.bytes !== null && seg.bytes !== undefined && Number.isFinite(seg.bytes)
                        ? Math.max(0, seg.bytes)
                        : 0;
                    if (val <= 0 || total <= 0) return null;
                    return (
                      <div
                        key={seg.key}
                        className="h-full"
                        style={{
                          width: `${(val / total) * 100}%`,
                          backgroundColor: seg.color,
                        }}
                        title={`${item.label} · ${seg.label}: ${formatChartBytes(seg.bytes)}`}
                      />
                    );
                  })}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function WeightFootprintBars({
  items,
  className,
}: {
  readonly items: readonly {
    readonly precision: string;
    readonly weightsMb: number;
    readonly compression: string;
    readonly cosine: number;
  }[];
  readonly className?: string;
}) {
  const maxMb = Math.max(...items.map((i) => i.weightsMb), 1);
  return (
    <div className={cn('space-y-3', className)}>
      {items.map((item) => {
        const pct = Math.max(4, (item.weightsMb / maxMb) * 100);
        return (
          <div key={item.precision} className="space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
              <span className="font-bold">{item.precision}</span>
              <span className="flex flex-wrap items-center gap-2 tabular-nums">
                <span style={{ color: 'var(--md-sys-color-primary)' }}>{item.weightsMb.toFixed(2)} MB</span>
                <span style={{ color: 'var(--md-ext-success)' }}>{item.compression}</span>
                <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                  cos {item.cosine.toFixed(5)}
                </span>
              </span>
            </div>
            <div
              className="h-3 w-full overflow-hidden rounded-full"
              style={{ backgroundColor: 'var(--md-sys-color-surface-container-highest)' }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${pct}%`,
                  background:
                    'linear-gradient(90deg, var(--md-sys-color-primary) 0%, var(--md-sys-color-tertiary) 100%)',
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
