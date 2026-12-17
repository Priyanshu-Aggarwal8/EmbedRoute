import type { ReactNode } from 'react';
import type { IconComponent } from '@/components/ui/Icons';

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
}: {
  readonly icon: IconComponent;
  readonly title: string;
  readonly description: string;
  readonly action?: ReactNode;
}) {
  return (
    <div
      style={{
        backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 75%, transparent)',
        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
      }}
      className="flex flex-col items-center justify-center rounded-3xl border border-dashed px-6 py-10 text-center backdrop-blur-md"
    >
      <div
        style={{
          backgroundColor: 'var(--md-sys-color-surface-container-high)',
          color: 'var(--md-sys-color-primary)',
        }}
        className="mb-3 grid h-11 w-11 place-items-center rounded-2xl"
      >
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="text-sm font-semibold">{title}</h3>
      <p
        className="mt-1 max-w-sm text-xs leading-relaxed"
        style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
      >
        {description}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
