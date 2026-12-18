import { useRef, useState } from 'react';
import { prefersReducedMotion } from '@/components/motion/MotionPrimitives';
import { BoltIcon, LayersIcon, RouterIcon, VerifyIcon } from '@/components/ui/Icons';

export function GpuXRayStage({
  adapter,
  backend,
  model,
  precision,
  activeRoute,
  online,
}: {
  readonly adapter: string;
  readonly backend: string;
  readonly model: string;
  readonly precision: string;
  readonly activeRoute: string | null;
  readonly online: boolean;
}) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [lens, setLens] = useState({ x: 52, y: 48, hovering: false });
  const [locked, setLocked] = useState(false);

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (prefersReducedMotion()) return;
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect) return;
    const x = Math.min(100, Math.max(0, ((e.clientX - rect.left) / rect.width) * 100));
    const y = Math.min(100, Math.max(0, ((e.clientY - rect.top) / rect.height) * 100));
    setLens({ x, y, hovering: true });
  };

  const revealRadius = locked ? '85%' : lens.hovering ? '165px' : '96px';

  return (
    <div
      ref={stageRef}
      onMouseMove={handleMove}
      onMouseLeave={() => setLens((prev) => ({ ...prev, hovering: false }))}
      style={{
        backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
      }}
      className="relative w-full overflow-hidden rounded-3xl border shadow-2xl select-none"
    >
      {/* Top interactive strip bar */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-5 py-3 text-[11px]"
        style={{
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
          backgroundColor: 'var(--md-sys-color-surface-container-low)',
        }}
      >
        <div className="flex items-center gap-2 font-mono">
          <span
            className="h-2 w-2 rounded-full"
            style={{ backgroundColor: online ? 'var(--md-ext-success)' : 'var(--md-sys-color-error)' }}
          />
          <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            SILICON X-RAY // MOVE CURSOR TO REVEAL WGSL COMPUTE FABRIC
          </span>
        </div>

        <button
          type="button"
          onClick={() => setLocked((v) => !v)}
          style={{
            backgroundColor: locked
              ? 'var(--md-sys-color-primary)'
              : 'var(--md-sys-color-surface-container-high)',
            color: locked
              ? 'var(--md-sys-color-on-primary)'
              : 'var(--md-sys-color-on-surface)',
          }}
          className="cursor-pointer rounded-full px-3 py-1 font-mono text-[10px] font-semibold tracking-wider uppercase transition-colors"
        >
          {locked ? 'X-Ray Locked' : 'Tap to Lock X-Ray'}
        </button>
      </div>

      {/* Stage Area */}
      <div className="relative aspect-[960/380] min-h-[190px] w-full">
        {/* Layer 1: Blueprint Wireframe Architecture */}
        <svg
          viewBox="0 0 960 380"
          className="h-full w-full"
          role="img"
          aria-label="Interactive GPU WGSL compute fabric and semantic routing mesh"
        >
          <defs>
            <pattern id="wgsl-wire-grid" width="32" height="32" patternUnits="userSpaceOnUse">
              <path
                d="M 32 0 L 0 0 0 32"
                fill="none"
                stroke="var(--md-sys-color-outline-variant)"
                strokeWidth="0.6"
                strokeOpacity="0.28"
              />
            </pattern>
          </defs>
          <rect width="960" height="380" fill="url(#wgsl-wire-grid)" />

          {/* Wireframe Silicon Bus Lines */}
          <g
            fill="none"
            stroke="var(--md-sys-color-outline)"
            strokeOpacity="0.32"
            strokeWidth="1.2"
          >
            <path d="M 110 190 L 290 190" strokeDasharray="4 4" />
            <path d="M 290 190 L 385 115 L 575 115" strokeDasharray="4 4" />
            <path d="M 290 190 L 575 190" />
            <path d="M 290 190 L 385 265 L 575 265" strokeDasharray="4 4" />
            <path d="M 575 115 L 675 190 L 850 190" strokeDasharray="4 4" />
            <path d="M 575 190 L 850 190" />
            <path d="M 575 265 L 675 190" strokeDasharray="4 4" />
          </g>

          {/* Wireframe Node Outlines */}
          {[
            { x: 60, y: 145, w: 150, h: 90, label: 'SAFE_TENSORS', sub: 'GGUF / BERT / CLIP' },
            { x: 265, y: 70, w: 170, h: 80, label: 'NAGA_IR COMPILER', sub: 'WGSL -> SPIR-V / MSL' },
            { x: 265, y: 230, w: 170, h: 80, label: 'BLOCK_PACKER', sub: 'F16 / INT8 / INT4' },
            { x: 470, y: 130, w: 190, h: 120, label: 'TILED MATMUL CORE', sub: 'FLASH_ATTN + KV-CACHE' },
            { x: 730, y: 145, w: 170, h: 90, label: 'HNSW ROUTER', sub: 'TOP-K + SEMANTIC LRU' },
          ].map((node) => (
            <g key={node.label}>
              <rect
                x={node.x}
                y={node.y}
                width={node.w}
                height={node.h}
                rx="14"
                fill="var(--md-sys-color-surface-container-lowest)"
                fillOpacity="0.65"
                stroke="var(--md-sys-color-outline-variant)"
                strokeWidth="1.2"
                strokeDasharray="5 3"
              />
              <text
                x={node.x + 14}
                y={node.y + 34}
                fill="var(--md-sys-color-on-surface-variant)"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                opacity="0.72"
              >
                {node.label}
              </text>
              <text
                x={node.x + 14}
                y={node.y + 54}
                fill="var(--md-sys-color-on-surface-variant)"
                fontSize="10"
                fontFamily="var(--font-mono)"
                opacity="0.45"
              >
                {node.sub}
              </text>
            </g>
          ))}
        </svg>

        {/* Layer 2: Illuminated Live GPU X-Ray Layer Clipped by Cursor Lens */}
        <div
          style={{
            clipPath: `circle(${revealRadius} at ${lens.x}% ${lens.y}%)`,
            background:
              'radial-gradient(circle at 50% 50%, color-mix(in srgb, var(--md-sys-color-primary) 16%, var(--md-sys-color-surface-container)) 0%, var(--md-sys-color-surface-container-lowest) 95%)',
          }}
          className="pointer-events-none absolute inset-0 transition-[clip-path] duration-150 ease-out"
        >
          <svg viewBox="0 0 960 380" className="h-full w-full" aria-hidden="true">
            <defs>
              <linearGradient id="xray-beam" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="var(--md-sys-color-primary)" stopOpacity="0.35" />
                <stop offset="50%" stopColor="var(--md-sys-color-primary)" stopOpacity="1" />
                <stop offset="100%" stopColor="var(--md-sys-color-tertiary)" stopOpacity="0.85" />
              </linearGradient>
            </defs>

            {/* Glowing Data Paths */}
            <g fill="none" stroke="url(#xray-beam)" strokeWidth="2.8" strokeLinecap="round">
              <path d="M 135 190 L 290 190 L 470 190 L 730 190" />
              <path d="M 290 190 L 350 110 L 565 130" />
              <path d="M 290 190 L 350 270 L 565 250" />
            </g>

            {/* Active Silicon Tiles */}
            {[
              { x: 60, y: 145, w: 150, h: 90, title: model, sub: `${precision.toUpperCase()} ACTIVE` },
              { x: 265, y: 70, w: 170, h: 80, title: `${backend.toUpperCase()} PIPELINE`, sub: 'ZERO CUDA LOCK-IN' },
              { x: 265, y: 230, w: 170, h: 80, title: 'WEIGHTS PACKED', sub: 'UP TO 8x INT4 VRAM' },
              { x: 470, y: 130, w: 190, h: 120, title: 'WGSL CORE [16x16]', sub: 'FUSED FLASH ATTENTION' },
              { x: 730, y: 145, w: 170, h: 90, title: activeRoute ? `ROUTE: ${activeRoute}` : 'SEMANTIC CACHE', sub: 'COSINE SIM >= 0.999' },
            ].map((node) => (
              <g key={node.title + node.x}>
                <rect
                  x={node.x}
                  y={node.y}
                  width={node.w}
                  height={node.h}
                  rx="14"
                  fill="var(--md-sys-color-primary-container)"
                  fillOpacity="0.92"
                  stroke="var(--md-sys-color-primary)"
                  strokeWidth="2"
                />
                <text
                  x={node.x + 14}
                  y={node.y + 34}
                  fill="var(--md-sys-color-on-primary-container)"
                  fontSize="11.5"
                  fontWeight="800"
                  fontFamily="var(--font-mono)"
                >
                  {node.title}
                </text>
                <text
                  x={node.x + 14}
                  y={node.y + 56}
                  fill="var(--md-sys-color-primary)"
                  fontSize="10"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                >
                  {node.sub}
                </text>
              </g>
            ))}

            {/* 4x4 ALU Compute Matrix Highlight inside Core */}
            <g transform="translate(486, 198)">
              {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => (
                <rect
                  key={i}
                  x={i * 20}
                  y="0"
                  width="14"
                  height="14"
                  rx="3"
                  fill="var(--md-sys-color-primary)"
                  fillOpacity={0.35 + ((i % 3) * 0.25)}
                />
              ))}
            </g>
          </svg>
        </div>

        {/* Lens Ring Reticle */}
        <div
          aria-hidden="true"
          style={{
            left: `${lens.x}%`,
            top: `${lens.y}%`,
            transform: 'translate(-50%, -50%)',
            borderColor: 'var(--md-sys-color-primary)',
            opacity: locked ? 0 : lens.hovering ? 0.9 : 0.45,
          }}
          className="pointer-events-none absolute h-44 w-44 rounded-full border border-dashed transition-opacity duration-200"
        />

        {/* Lando-style Bottom-Left Chamfered Telemetry Corner Badge */}
        <div
          style={{
            backgroundColor: 'var(--md-sys-color-surface-container-low)',
            borderColor: 'var(--md-sys-color-outline-variant)',
          }}
          className="chamfer-corner-sm hidden border px-3.5 py-2.5 shadow-lg backdrop-blur-md sm:absolute sm:bottom-3 sm:left-3 sm:block"
        >
          <div className="flex items-center gap-2 font-mono text-[10px] font-semibold tracking-wider uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
            <BoltIcon className="h-3.5 w-3.5" />
            <span>Active Hardware Target</span>
          </div>
          <div className="mt-0.5 font-mono text-xs font-bold">{adapter}</div>
          <div
            className="mt-1 flex flex-wrap items-center gap-3 font-mono text-[10px]"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            <span className="inline-flex items-center gap-1">
              <LayersIcon className="h-3 w-3" />
              {backend.toUpperCase()}
            </span>
            <span className="inline-flex items-center gap-1">
              <VerifyIcon className="h-3 w-3" />
              {precision}
            </span>
            <span className="inline-flex items-center gap-1">
              <RouterIcon className="h-3 w-3" />
              {activeRoute ?? 'ready'}
            </span>
          </div>
        </div>
      </div>

      <div
        style={{
          backgroundColor: 'var(--md-sys-color-surface-container-low)',
          borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
        }}
        className="flex flex-wrap items-center justify-between gap-2 border-t px-4 py-2.5 sm:hidden"
      >
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 font-mono text-[9.5px] font-semibold tracking-wider uppercase" style={{ color: 'var(--md-sys-color-primary)' }}>
            <BoltIcon className="h-3 w-3" />
            <span>Active Hardware</span>
          </div>
          <div className="truncate font-mono text-[11px] font-bold">{adapter}</div>
        </div>
        <div className="flex flex-wrap items-center gap-2.5 font-mono text-[10px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
          <span>{backend.toUpperCase()}</span>
          <span>{precision}</span>
          <span>{activeRoute ?? 'ready'}</span>
        </div>
      </div>
    </div>
  );
}
