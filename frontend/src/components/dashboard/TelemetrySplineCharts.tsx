import { useId, useState } from 'react';
import { cn } from '@/lib/utils';

export interface SplinePoint {
  readonly label: string;
  readonly primary: number;
  readonly secondary: number;
  readonly primaryText: string;
  readonly secondaryText: string;
}

interface Coord {
  readonly x: number;
  readonly y: number;
}

function buildCatmullRomPaths(
  coords: readonly Coord[],
  baselineY: number,
  tension = 0.22,
): { readonly linePath: string; readonly areaPath: string } {
  if (coords.length === 0) {
    return { linePath: '', areaPath: '' };
  }
  const first = coords[0]!;
  if (coords.length === 1) {
    return {
      linePath: `M ${first.x} ${first.y}`,
      areaPath: `M ${first.x} ${baselineY} L ${first.x} ${first.y} L ${first.x} ${baselineY} Z`,
    };
  }

  let line = `M ${first.x.toFixed(2)} ${first.y.toFixed(2)}`;
  for (let i = 0; i < coords.length - 1; i++) {
    const p0 = coords[Math.max(0, i - 1)]!;
    const p1 = coords[i]!;
    const p2 = coords[i + 1]!;
    const p3 = coords[Math.min(coords.length - 1, i + 2)]!;

    const cp1x = p1.x + (p2.x - p0.x) * tension;
    const cp1y = Math.min(baselineY, Math.max(4, p1.y + (p2.y - p0.y) * tension));
    const cp2x = p2.x - (p3.x - p1.x) * tension;
    const cp2y = Math.min(baselineY, Math.max(4, p2.y - (p3.y - p1.y) * tension));

    line += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
  }

  const last = coords[coords.length - 1]!;
  const area = `${line} L ${last.x.toFixed(2)} ${baselineY.toFixed(2)} L ${first.x.toFixed(2)} ${baselineY.toFixed(2)} Z`;
  return { linePath: line, areaPath: area };
}

export function DualSplineAreaChart({
  data,
  primaryLabel,
  secondaryLabel,
  yTicks,
  maxValue = 100,
  defaultFocusIndex,
  ariaLabel,
}: {
  readonly data: readonly SplinePoint[];
  readonly primaryLabel: string;
  readonly secondaryLabel: string;
  readonly yTicks: readonly string[];
  readonly maxValue?: number;
  readonly defaultFocusIndex?: number;
  readonly ariaLabel: string;
}) {
  const uid = useId().replace(/:/g, '');
  const safeDefault =
    defaultFocusIndex !== undefined && defaultFocusIndex >= 0 && defaultFocusIndex < data.length
      ? defaultFocusIndex
      : Math.max(0, data.length - 2);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const activeIdx = Math.min(data.length - 1, Math.max(0, hoveredIdx ?? safeDefault));

  const W = 680;
  const H = 228;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baselineY = padT + plotH;
  const safeMax = Math.max(maxValue, 0.001);

  const toCoords = (selector: (pt: SplinePoint) => number): Coord[] =>
    data.map((pt, idx) => {
      const x =
        data.length === 1 ? padL + plotW / 2 : padL + (idx / (data.length - 1)) * plotW;
      const clamped = Math.min(safeMax, Math.max(0, selector(pt)));
      const y = baselineY - (clamped / safeMax) * plotH;
      return { x, y };
    });

  const primaryCoords = toCoords((pt) => pt.primary);
  const secondaryCoords = toCoords((pt) => pt.secondary);
  const primaryPaths = buildCatmullRomPaths(primaryCoords, baselineY);
  const secondaryPaths = buildCatmullRomPaths(secondaryCoords, baselineY);

  const activePoint = data[activeIdx];
  const activeP = primaryCoords[activeIdx];
  const activeS = secondaryCoords[activeIdx];
  const tooltipLeftPct = activeP ? (activeP.x / W) * 100 : 50;
  const tooltipAlignRight = tooltipLeftPct > 64;

  return (
    <div className="relative select-none" onMouseLeave={() => setHoveredIdx(null)}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="h-56 w-full overflow-visible"
        role="img"
        aria-label={ariaLabel}
      >
        <defs>
          <linearGradient id={`${uid}-pri`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--md-sys-color-primary)" stopOpacity="0.34" />
            <stop offset="100%" stopColor="var(--md-sys-color-primary)" stopOpacity="0.01" />
          </linearGradient>
          <linearGradient id={`${uid}-sec`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#F59E0B" stopOpacity="0.16" />
            <stop offset="100%" stopColor="#F59E0B" stopOpacity="0.0" />
          </linearGradient>
        </defs>

        {yTicks.map((tickLabel, idx) => {
          const frac = yTicks.length > 1 ? idx / (yTicks.length - 1) : 0;
          const y = padT + frac * plotH;
          return (
            <g key={tickLabel + idx}>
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
                opacity="0.75"
              >
                {tickLabel}
              </text>
            </g>
          );
        })}

        {secondaryPaths.areaPath && (
          <path d={secondaryPaths.areaPath} fill={`url(#${uid}-sec)`} />
        )}
        {primaryPaths.areaPath && (
          <path d={primaryPaths.areaPath} fill={`url(#${uid}-pri)`} />
        )}

        {secondaryPaths.linePath && (
          <path
            d={secondaryPaths.linePath}
            fill="none"
            stroke="#F59E0B"
            strokeWidth="2"
            strokeLinecap="round"
            strokeOpacity="0.88"
          />
        )}
        {primaryPaths.linePath && (
          <path
            d={primaryPaths.linePath}
            fill="none"
            stroke="var(--md-sys-color-primary)"
            strokeWidth="2.5"
            strokeLinecap="round"
          />
        )}

        {activeP && (
          <line
            x1={activeP.x}
            x2={activeP.x}
            y1={Math.min(activeP.y, activeS?.y ?? activeP.y)}
            y2={baselineY}
            stroke="var(--md-sys-color-primary)"
            strokeWidth="1.5"
            strokeOpacity="0.7"
          />
        )}

        {activeS && (
          <g>
            <circle
              cx={activeS.x}
              cy={activeS.y}
              r="5.5"
              fill="#F59E0B"
              fillOpacity="0.22"
            />
            <circle
              cx={activeS.x}
              cy={activeS.y}
              r="3.2"
              fill="var(--md-sys-color-surface-container-low)"
              stroke="#F59E0B"
              strokeWidth="2"
            />
          </g>
        )}

        {activeP && (
          <g>
            <circle
              cx={activeP.x}
              cy={activeP.y}
              r="7.5"
              fill="var(--md-sys-color-primary)"
              fillOpacity="0.2"
            />
            <circle
              cx={activeP.x}
              cy={activeP.y}
              r="4"
              fill="var(--md-sys-color-surface-container-low)"
              stroke="var(--md-sys-color-primary)"
              strokeWidth="2.2"
            />
          </g>
        )}

        {data.map((pt, idx) => {
          const coord = primaryCoords[idx]!;
          const hitW = data.length > 1 ? plotW / data.length : plotW;
          const isCurrent = idx === activeIdx;
          return (
            <g key={pt.label + idx}>
              <text
                x={coord.x}
                y={H - 6}
                textAnchor="middle"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fontWeight={isCurrent ? '700' : '400'}
                fill={
                  isCurrent
                    ? 'var(--md-sys-color-primary)'
                    : 'var(--md-sys-color-on-surface-variant)'
                }
                opacity={isCurrent ? 1 : 0.72}
              >
                {pt.label}
              </text>
              <rect
                x={coord.x - hitW / 2}
                y={padT}
                width={hitW}
                height={plotH + padB}
                fill="transparent"
                className="cursor-pointer"
                onMouseEnter={() => setHoveredIdx(idx)}
                onClick={() => setHoveredIdx(idx)}
              />
            </g>
          );
        })}
      </svg>

      {activePoint && activeP && (
        <div
          style={{
            left: tooltipAlignRight ? undefined : `calc(${tooltipLeftPct}% + 10px)`,
            right: tooltipAlignRight ? `calc(${100 - tooltipLeftPct}% + 10px)` : undefined,
            top: '8px',
            backgroundColor: 'var(--md-sys-color-surface-container-highest)',
            borderColor: 'var(--md-sys-color-outline-variant)',
            color: 'var(--md-sys-color-on-surface)',
          }}
          className="pointer-events-none absolute z-10 min-w-36 rounded-xl border px-3 py-2 text-[11px] shadow-lg backdrop-blur-md transition-all duration-150"
        >
          <div
            className="mb-1 font-mono text-[10px] font-semibold uppercase"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            {activePoint.label}
          </div>
          <div className="flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: 'var(--md-sys-color-primary)' }}
              />
              <span className="font-mono font-semibold tabular-nums">{activePoint.primaryText}</span>
            </span>
            <span className="opacity-70">{primaryLabel}</span>
          </div>
          <div className="mt-1 flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-amber-400" />
              <span className="font-mono font-semibold tabular-nums">{activePoint.secondaryText}</span>
            </span>
            <span className="opacity-70">{secondaryLabel}</span>
          </div>
        </div>
      )}
    </div>
  );
}

export function CompactSparklineChart({
  values,
  badgeText,
  accentHex,
  ariaLabel,
  className,
}: {
  readonly values: readonly number[];
  readonly badgeText: string;
  readonly accentHex: string;
  readonly ariaLabel: string;
  readonly className?: string;
}) {
  const uid = useId().replace(/:/g, '');
  const safeVals = values.length >= 2 ? values : [0.3, 0.55, 0.42, 0.78, 0.65];
  const minV = Math.min(...safeVals);
  const maxV = Math.max(...safeVals);
  const span = Math.max(maxV - minV, 0.001);

  const W = 180;
  const H = 74;
  const padX = 8;
  const padT = 26;
  const baselineY = H - 6;
  const plotH = baselineY - padT;

  const coords: Coord[] = safeVals.map((v, i) => ({
    x: padX + (i / (safeVals.length - 1)) * (W - padX * 2),
    y: baselineY - ((v - minV) / span) * plotH * 0.85 - plotH * 0.08,
  }));

  const focusIdx = Math.max(1, coords.length - 2);
  const focus = coords[focusIdx] ?? coords[coords.length - 1]!;
  const { linePath, areaPath } = buildCatmullRomPaths(coords, baselineY, 0.24);
  const badgeLeftPct = Math.min(72, Math.max(24, (focus.x / W) * 100));

  return (
    <div className={cn('relative h-[74px] w-full select-none', className)}>
      <span
        style={{
          left: `${badgeLeftPct}%`,
          top: '2px',
          transform: 'translateX(-50%)',
          backgroundColor: accentHex,
          color: '#FFFFFF',
        }}
        className="pointer-events-none absolute z-10 rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold whitespace-nowrap shadow-sm"
      >
        {badgeText}
      </span>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="h-full w-full overflow-visible"
        role="img"
        aria-label={ariaLabel}
      >
        <defs>
          <linearGradient id={`${uid}-spark`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={accentHex} stopOpacity="0.34" />
            <stop offset="100%" stopColor={accentHex} stopOpacity="0.0" />
          </linearGradient>
        </defs>
        <path d={areaPath} fill={`url(#${uid}-spark)`} />
        <path
          d={linePath}
          fill="none"
          stroke={accentHex}
          strokeWidth="2.2"
          strokeLinecap="round"
        />
        <line
          x1={focus.x}
          x2={focus.x}
          y1={focus.y}
          y2={baselineY}
          stroke={accentHex}
          strokeOpacity="0.35"
          strokeWidth="1.2"
          strokeDasharray="2 3"
        />
        <circle cx={focus.x} cy={focus.y} r="6.5" fill={accentHex} fillOpacity="0.22" />
        <circle
          cx={focus.x}
          cy={focus.y}
          r="3.5"
          fill="var(--md-sys-color-surface-container-low)"
          stroke={accentHex}
          strokeWidth="2.2"
        />
      </svg>
    </div>
  );
}
