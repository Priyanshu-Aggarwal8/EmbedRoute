import { useEffect, useRef, useState, type ReactNode } from 'react';
import { prefersReducedMotion } from '@/components/motion/MotionPrimitives';
import { cn } from '@/lib/utils';
import type { ThemeMode } from '@/theme/m3Theme';

const CIPHER_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/+-*#@';

export function DecryptedText({
  text,
  className,
  speedMs = 28,
}: {
  readonly text: string;
  readonly className?: string;
  readonly speedMs?: number;
}) {
  const [rendered, setRendered] = useState(text);
  const [replaySeed, setReplaySeed] = useState(0);

  useEffect(() => {
    if (prefersReducedMotion()) {
      setRendered(text);
      return;
    }
    let step = 0;
    const total = text.length;
    const id = window.setInterval(() => {
      step += 1;
      const out = text
        .split('')
        .map((ch, idx) => {
          if (ch === ' ' || ch === '·' || ch === '/') return ch;
          if (idx < step) return ch;
          return CIPHER_CHARS[(idx * 7 + step * 3) % CIPHER_CHARS.length];
        })
        .join('');
      setRendered(out);
      if (step >= total) {
        window.clearInterval(id);
        setRendered(text);
      }
    }, speedMs);

    return () => window.clearInterval(id);
  }, [text, speedMs, replaySeed]);

  return (
    <span
      className={cn('inline-block', className)}
      onMouseEnter={() => setReplaySeed((s) => s + 1)}
    >
      {rendered}
    </span>
  );
}

export function BlurText({
  text,
  className,
  delayPerWordMs = 55,
}: {
  readonly text: string;
  readonly className?: string;
  readonly delayPerWordMs?: number;
}) {
  const [visible, setVisible] = useState(() => prefersReducedMotion());

  useEffect(() => {
    if (prefersReducedMotion()) return;
    const id = window.requestAnimationFrame(() => setVisible(true));
    return () => window.cancelAnimationFrame(id);
  }, []);

  const words = text.split(' ');
  return (
    <span className={cn('inline-flex flex-wrap justify-center gap-x-[0.26em]', className)}>
      {words.map((word, idx) => (
        <span
          key={`${word}-${idx}`}
          style={{
            transitionDelay: `${idx * delayPerWordMs}ms`,
            opacity: visible ? 1 : 0,
            filter: visible ? 'blur(0px)' : 'blur(10px)',
            transform: visible ? 'translateY(0px)' : 'translateY(14px)',
          }}
          className="inline-block transition-[opacity,filter,transform] duration-600 ease-out"
        >
          {word}
        </span>
      ))}
    </span>
  );
}

export function Magnet({
  children,
  className,
  strength = 0.24,
}: {
  readonly children: ReactNode;
  readonly className?: string;
  readonly strength?: number;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [offset, setOffset] = useState({ x: 0, y: 0 });

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (prefersReducedMotion()) return;
    const rect = wrapRef.current?.getBoundingClientRect();
    if (!rect) return;
    const dx = e.clientX - (rect.left + rect.width / 2);
    const dy = e.clientY - (rect.top + rect.height / 2);
    setOffset({ x: dx * strength, y: dy * strength });
  };

  return (
    <div
      ref={wrapRef}
      onMouseMove={handleMove}
      onMouseLeave={() => setOffset({ x: 0, y: 0 })}
      style={{
        transform: `translate3d(${offset.x.toFixed(1)}px, ${offset.y.toFixed(1)}px, 0)`,
      }}
      className={cn('inline-block transition-transform duration-200 ease-out', className)}
    >
      {children}
    </div>
  );
}

export function TiltedCard({
  children,
  className,
  maxTilt = 8,
}: {
  readonly children: ReactNode;
  readonly className?: string;
  readonly maxTilt?: number;
}) {
  const cardRef = useRef<HTMLDivElement>(null);
  const [tilt, setTilt] = useState({ rx: 0, ry: 0, gx: 50, gy: 50, active: false });

  const onMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (prefersReducedMotion()) return;
    const rect = cardRef.current?.getBoundingClientRect();
    if (!rect) return;
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    setTilt({
      rx: (0.5 - py) * maxTilt * 2,
      ry: (px - 0.5) * maxTilt * 2,
      gx: px * 100,
      gy: py * 100,
      active: true,
    });
  };

  return (
    <div
      ref={cardRef}
      onMouseMove={onMove}
      onMouseLeave={() => setTilt({ rx: 0, ry: 0, gx: 50, gy: 50, active: false })}
      style={{
        transform: `perspective(950px) rotateX(${tilt.rx.toFixed(2)}deg) rotateY(${tilt.ry.toFixed(2)}deg) scale3d(${tilt.active ? 1.012 : 1}, ${tilt.active ? 1.012 : 1}, 1)`,
        backgroundColor: 'var(--md-sys-color-surface-container-low)',
        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 60%, transparent)',
      }}
      className={cn(
        'relative overflow-hidden rounded-3xl border transition-transform duration-200 ease-out will-change-transform',
        className,
      )}
    >
      <div
        aria-hidden="true"
        style={{
          opacity: tilt.active ? 1 : 0,
          background: `radial-gradient(280px circle at ${tilt.gx}% ${tilt.gy}%, color-mix(in srgb, var(--md-sys-color-primary) 16%, transparent), transparent 65%)`,
        }}
        className="pointer-events-none absolute inset-0 transition-opacity duration-200"
      />
      <div className="relative z-1">{children}</div>
    </div>
  );
}

export function MagicBentoCard({
  children,
  className,
  onClick,
}: {
  readonly children: ReactNode;
  readonly className?: string;
  readonly onClick?: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);

  const updatePointer = (e: React.MouseEvent<HTMLDivElement>, active: boolean) => {
    const el = ref.current;
    if (!el || prefersReducedMotion()) return;
    const rect = el.getBoundingClientRect();
    el.style.setProperty('--glow-x', `${e.clientX - rect.left}px`);
    el.style.setProperty('--glow-y', `${e.clientY - rect.top}px`);
    el.style.setProperty('--glow-opacity', active ? '1' : '0');
  };

  return (
    <div
      ref={ref}
      onClick={onClick}
      onMouseMove={(e) => updatePointer(e, true)}
      onMouseEnter={(e) => updatePointer(e, true)}
      onMouseLeave={(e) => updatePointer(e, false)}
      style={{
        backgroundColor: 'var(--md-sys-color-surface-container-low)',
        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
      }}
      className={cn(
        'magic-bento-card rounded-3xl border p-6 transition-transform duration-200 hover:-translate-y-0.5',
        onClick && 'cursor-pointer',
        className,
      )}
    >
      <div className="relative z-1">{children}</div>
    </div>
  );
}

export function CountUp({
  to,
  decimals = 0,
  suffix = '',
  className,
}: {
  readonly to: number;
  readonly decimals?: number;
  readonly suffix?: string;
  readonly className?: string;
}) {
  const spanRef = useRef<HTMLSpanElement>(null);
  const [value, setValue] = useState(to);

  useEffect(() => {
    if (prefersReducedMotion()) {
      setValue(to);
      return;
    }
    const el = spanRef.current;
    if (!el) return;
    let rafId = 0;

    const run = () => {
      const start = performance.now();
      const dur = 850;
      const tick = (now: number) => {
        const t = Math.min(1, (now - start) / dur);
        const eased = 1 - Math.pow(1 - t, 3);
        setValue(to * eased);
        if (t < 1) {
          rafId = window.requestAnimationFrame(tick);
        }
      };
      rafId = window.requestAnimationFrame(tick);
    };

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          observer.disconnect();
          run();
        }
      },
      { threshold: 0.25 },
    );
    observer.observe(el);

    return () => {
      observer.disconnect();
      window.cancelAnimationFrame(rafId);
    };
  }, [to]);

  const formatted =
    decimals > 0
      ? value.toFixed(decimals)
      : Math.round(value).toLocaleString();

  return (
    <span ref={spanRef} className={cn('tabular-nums', className)}>
      {formatted}
      {suffix}
    </span>
  );
}

export function ScrollRevealWords({
  text,
  accentWords,
  className,
}: {
  readonly text: string;
  readonly accentWords?: readonly string[];
  readonly className?: string;
}) {
  const containerRef = useRef<HTMLParagraphElement>(null);
  const [progress, setProgress] = useState(() => (prefersReducedMotion() ? 1 : 0.2));

  useEffect(() => {
    if (prefersReducedMotion()) return;
    const handleScroll = () => {
      const el = containerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const vh = window.innerHeight || 800;
      const raw = (vh * 0.88 - rect.top) / (vh * 0.62);
      setProgress(Math.min(1, Math.max(0.08, raw)));
    };
    handleScroll();
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  const words = text.split(' ');
  const accentSet = new Set((accentWords ?? []).map((w) => w.toLowerCase()));

  return (
    <p ref={containerRef} className={cn('leading-snug', className)}>
      {words.map((word, idx) => {
        const clean = word.replace(/[^a-zA-Z0-9-]/g, '').toLowerCase();
        const isAccent = accentSet.has(clean);
        const threshold = idx / Math.max(1, words.length);
        const lit = progress >= threshold;
        return (
          <span
            key={`${word}-${idx}`}
            style={{
              opacity: lit ? 1 : 0.24,
              color: isAccent ? 'var(--md-sys-color-primary)' : undefined,
            }}
            className={cn(
              'mr-[0.26em] inline-block transition-opacity duration-300',
              isAccent && 'font-editorial-serif italic font-normal',
            )}
          >
            {word}
          </span>
        );
      })}
    </p>
  );
}

export function AuroraContourCanvas({
  mode,
  className,
}: {
  readonly mode: ThemeMode;
  readonly className?: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const pointerRef = useRef({ x: 0.5, y: 0.35 });

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      pointerRef.current = {
        x: e.clientX / Math.max(1, window.innerWidth),
        y: e.clientY / Math.max(1, window.innerHeight),
      };
    };
    window.addEventListener('mousemove', onMove, { passive: true });
    return () => window.removeEventListener('mousemove', onMove);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    const reduced = prefersReducedMotion();

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      canvas.width = Math.floor(canvas.clientWidth * dpr);
      canvas.height = Math.floor(canvas.clientHeight * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    const drawFrame = (timeMs: number) => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);

      const t = reduced ? 0 : timeMs * 0.00035;
      const px = pointerRef.current.x;
      const py = pointerRef.current.y;
      const isDark = mode === 'dark';

      // Flowing ReactBits Aurora glow anchored softly near pointer
      const auroraX = w * (0.35 + px * 0.3);
      const auroraY = h * (0.2 + py * 0.25);
      const g1 = ctx.createRadialGradient(auroraX, auroraY, 20, auroraX, auroraY, Math.max(w, h) * 0.58);
      if (isDark) {
        g1.addColorStop(0, 'rgba(79, 116, 255, 0.24)');
        g1.addColorStop(0.45, 'rgba(139, 92, 246, 0.10)');
        g1.addColorStop(1, 'rgba(13, 14, 19, 0)');
      } else {
        g1.addColorStop(0, 'rgba(0, 137, 123, 0.18)');
        g1.addColorStop(0.45, 'rgba(38, 166, 154, 0.08)');
        g1.addColorStop(1, 'rgba(255, 255, 255, 0)');
      }
      ctx.fillStyle = g1;
      ctx.fillRect(0, 0, w, h);

      // Lando-inspired drifting topographic contour bands
      ctx.strokeStyle = isDark ? 'rgba(184, 196, 255, 0.07)' : 'rgba(0, 107, 95, 0.09)';
      ctx.lineWidth = 1;
      const lineCount = 9;
      for (let i = 0; i < lineCount; i++) {
        const yBase = (h / (lineCount + 1)) * (i + 1);
        ctx.beginPath();
        for (let x = 0; x <= w; x += 28) {
          const nx = x / Math.max(1, w);
          const wave =
            Math.sin(nx * 4.5 + t + i * 0.7) * 24 +
            Math.cos(nx * 2.2 - t * 0.8 + i) * 14 +
            (py - 0.5) * 18 * Math.sin(nx * Math.PI);
          const y = yBase + wave;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      if (!reduced) {
        rafId = window.requestAnimationFrame(drawFrame);
      }
    };

    rafId = window.requestAnimationFrame(drawFrame);
    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
    };
  }, [mode]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={cn('pointer-events-none absolute inset-0 h-full w-full', className)}
    />
  );
}
