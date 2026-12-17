import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router';
import {
  ActivityIcon,
  ArrowForwardIcon,
  BenchmarksIcon,
  CloseIcon,
  DashboardIcon,
  DarkModeIcon,
  HubIcon,
  LightModeIcon,
  ModelsIcon,
  PlaygroundIcon,
  RouterIcon,
  SearchIcon,
  VisionIcon,
  type IconComponent,
} from '@/components/ui/Icons';
import { useStudio } from '@/context/StudioContext';

interface CommandAction {
  readonly id: string;
  readonly title: string;
  readonly subtitle: string;
  readonly group: 'Navigate' | 'Preferences';
  readonly icon: IconComponent;
  readonly run: () => void;
}

export function CommandPalette({
  open,
  onClose,
}: {
  readonly open: boolean;
  readonly onClose: () => void;
}) {
  const navigate = useNavigate();
  const { themeMode, setThemeMode } = useStudio();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setQuery('');
      dlg.showModal();
      window.requestAnimationFrame(() => inputRef.current?.focus());
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  const actions = useMemo<readonly CommandAction[]>(() => {
    const closeAnd = (fn: () => void) => {
      if (dialogRef.current?.open) dialogRef.current.close();
      onClose();
      fn();
    };
    const go = (path: string) => closeAnd(() => navigate(path));
    return [
      { id: 'showcase', title: 'Interactive Showcase', subtitle: 'Full-bleed WGSL X-Ray landing page', group: 'Navigate', icon: ArrowForwardIcon, run: () => go('/') },
      { id: 'overview', title: 'Console Overview', subtitle: 'Metrics dashboard & verification pipeline', group: 'Navigate', icon: DashboardIcon, run: () => go('/dashboard') },
      { id: 'hub', title: 'HuggingFace Model Hub', subtitle: 'Download SafeTensors presets in 1 click', group: 'Navigate', icon: HubIcon, run: () => go('/hub') },
      { id: 'models', title: 'Models & Quantization', subtitle: 'Pack weights f16/i8/i4 and run CPU parity', group: 'Navigate', icon: ModelsIcon, run: () => go('/models') },
      { id: 'emb', title: 'Playground · Embeddings', subtitle: 'Batch embeddings & cosine matrix', group: 'Navigate', icon: PlaygroundIcon, run: () => go('/playground/embeddings') },
      { id: 'rerank', title: 'Playground · Reranker', subtitle: 'Cross-Encoder & ColBERT MaxSim', group: 'Navigate', icon: PlaygroundIcon, run: () => go('/playground/rerank') },
      { id: 'chat', title: 'Playground · Causal Chat', subtitle: 'PagedAttention SSE & JSON schema', group: 'Navigate', icon: PlaygroundIcon, run: () => go('/playground/chat') },
      { id: 'router', title: 'Semantic Router', subtitle: 'Intent debugging & manifest hot-reload', group: 'Navigate', icon: RouterIcon, run: () => go('/router') },
      { id: 'vision', title: 'Vision Lab', subtitle: 'ViT / CLIP / SigLIP image embeddings', group: 'Navigate', icon: VisionIcon, run: () => go('/vision') },
      { id: 'bench', title: 'Hardware Benchmarks', subtitle: 'Throughput matrix & CPU speedup', group: 'Navigate', icon: BenchmarksIcon, run: () => go('/benchmarks') },
      { id: 'activity', title: 'Telemetry & API', subtitle: 'Task audit stream, /metrics, & SDK code', group: 'Navigate', icon: ActivityIcon, run: () => go('/activity') },
      {
        id: 'theme',
        title: themeMode === 'dark' ? 'Switch to Light Mode (Vulkan Teal)' : 'Switch to Dark Mode (Compute Cobalt)',
        subtitle: 'Apply Material Design 3 HCT theme scheme',
        group: 'Preferences',
        icon: themeMode === 'dark' ? LightModeIcon : DarkModeIcon,
        run: () => closeAnd(() => setThemeMode(themeMode === 'dark' ? 'light' : 'dark')),
      },
    ];
  }, [navigate, onClose, setThemeMode, themeMode]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) => a.title.toLowerCase().includes(q) || a.subtitle.toLowerCase().includes(q),
    );
  }, [actions, query]);

  return (
    <dialog
      ref={dialogRef}
      aria-label="Command palette"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
      style={{
        backgroundColor: 'var(--md-sys-color-surface-container-high)',
        color: 'var(--md-sys-color-on-surface)',
        borderColor: 'var(--md-sys-color-outline-variant)',
      }}
      className="m-auto mt-16 w-[min(34rem,92vw)] rounded-2xl border p-0 shadow-2xl backdrop:bg-black/65 backdrop:backdrop-blur-xs"
    >
      <div
        className="flex items-center gap-2.5 border-b px-4 py-3"
        style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
      >
        <SearchIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
        <label htmlFor="cmd-palette-input" className="visually-hidden">
          Jump to route or action
        </label>
        <input
          id="cmd-palette-input"
          ref={inputRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && filtered[0]) {
              e.preventDefault();
              e.stopPropagation();
              const selectedAction = filtered[0];
              window.setTimeout(() => selectedAction.run(), 0);
            }
          }}
          placeholder="Jump to page or toggle theme..."
          className="flex-1 bg-transparent text-sm outline-none"
        />
        <button
          type="button"
          aria-label="Close command palette"
          onClick={onClose}
          className="cursor-pointer rounded-md p-1 opacity-70 hover:opacity-100"
        >
          <CloseIcon className="h-4 w-4" />
        </button>
      </div>

      <div className="max-h-80 overflow-y-auto p-2">
        {filtered.length === 0 ? (
          <p
            className="px-3 py-6 text-center text-xs"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            No matching routes or commands.
          </p>
        ) : (
          <ul className="space-y-1">
            {filtered.map((item) => {
              const Icon = item.icon;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={item.run}
                    className="m3-interactive flex w-full cursor-pointer items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-left transition-colors hover:bg-black/15"
                  >
                    <md-ripple />
                    <span className="flex min-w-0 items-center gap-3">
                      <span
                        style={{
                          backgroundColor: 'var(--md-sys-color-surface-container)',
                          color: 'var(--md-sys-color-primary)',
                        }}
                        className="grid h-8 w-8 shrink-0 place-items-center rounded-lg"
                      >
                        <Icon className="h-4 w-4" />
                      </span>
                      <span className="min-w-0">
                        <span className="block truncate text-xs font-semibold">{item.title}</span>
                        <span
                          className="block truncate text-[11px]"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          {item.subtitle}
                        </span>
                      </span>
                    </span>
                    <ArrowForwardIcon
                      className="h-3.5 w-3.5 shrink-0 opacity-60"
                    />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </dialog>
  );
}
