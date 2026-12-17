import { useState } from 'react';
import { CheckIcon, CopyIcon } from '@/components/ui/Icons';
import { Button } from '@/components/ui/Primitives';

export function CodeBlock({
  code,
  language,
  label,
}: {
  readonly code: string;
  readonly language: string;
  readonly label?: string;
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div
      style={{
        backgroundColor: 'color-mix(in srgb, var(--md-sys-color-surface-container-lowest) 88%, transparent)',
        borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
      }}
      className="overflow-hidden rounded-2xl border backdrop-blur-md"
    >
      <div
        className="flex items-center justify-between border-b px-3.5 py-2"
        style={{
          backgroundColor: 'var(--md-sys-color-surface-container-low)',
          borderColor: 'var(--md-sys-color-outline-variant)',
        }}
      >
        <div className="flex items-center gap-2 font-mono text-[11px]">
          <span style={{ color: 'var(--md-sys-color-primary)' }}>{language}</span>
          {label && (
            <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>· {label}</span>
          )}
        </div>
        <Button size="sm" variant="text" onClick={() => void handleCopy()}>
          {copied ? <CheckIcon className="h-3.5 w-3.5" /> : <CopyIcon className="h-3.5 w-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </Button>
      </div>
      <pre className="overflow-x-auto p-3.5 font-mono text-xs leading-relaxed">
        <code>{code}</code>
      </pre>
    </div>
  );
}
