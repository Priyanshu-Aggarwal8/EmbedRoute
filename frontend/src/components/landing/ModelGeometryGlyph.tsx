export function ModelGeometryGlyph({
  index,
  active,
  sizeClass = 'h-24 w-24',
}: {
  readonly index: number;
  readonly active: boolean;
  readonly sizeClass?: string;
}) {
  const shapes = [
    <polygon key="p1" points="60,18 96,40 96,82 60,104 24,82 24,40" />,
    <rect key="r1" x="28" y="28" width="64" height="64" rx="14" transform="rotate(45 60 60)" />,
    <circle key="c1" cx="60" cy="60" r="36" />,
    <polygon key="p2" points="60,16 100,92 20,92" />,
  ];

  return (
    <svg viewBox="0 0 120 120" className={sizeClass} aria-hidden="true">
      <circle
        cx="60"
        cy="60"
        r="46"
        fill="none"
        stroke="var(--md-sys-color-outline-variant)"
        strokeOpacity="0.45"
        strokeDasharray="4 4"
        strokeWidth="1"
      />
      <g
        fill={active ? 'var(--md-sys-color-primary-container)' : 'none'}
        fillOpacity={active ? '0.65' : '0'}
        stroke={active ? 'var(--md-sys-color-primary)' : 'var(--md-sys-color-on-surface-variant)'}
        strokeWidth="2"
      >
        {shapes[index % shapes.length]}
      </g>
      <circle
        cx="60"
        cy="60"
        r="7"
        fill={active ? 'var(--md-sys-color-primary)' : 'var(--md-sys-color-outline)'}
      />
    </svg>
  );
}
