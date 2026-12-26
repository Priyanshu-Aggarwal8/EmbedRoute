import { useMemo, useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router';
import type { PresetKind } from '@/api/schemas';
import { ModelGeometryGlyph } from '@/components/landing/ModelGeometryGlyph';
import { MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import {
  ArrowForwardIcon,
  CheckIcon,
  CloseIcon,
  DownloadIcon,
  HubIcon,
  SearchIcon,
} from '@/components/ui/Icons';
import {
  Badge,
  Button,
  Card,
  M3FilterChip,
  M3LinearProgress,
  PageHeader,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMb } from '@/lib/utils';

const FILTERS: readonly { readonly id: 'all' | PresetKind; readonly label: string }[] = [
  { id: 'all', label: 'All Models' },
  { id: 'embed', label: 'Embeddings' },
  { id: 'rerank', label: 'Rerankers' },
  { id: 'chat', label: 'Causal Chat' },
  { id: 'vision', label: 'Vision' },
];

export function HubPage() {
  const {
    presets,
    downloads,
    quant,
    triggerDownload,
    abortDownload,
    setSelectedModelPath,
    setModelAlias,
    setVisionModelPath,
    setVisionModelId,
  } = useStudio();
  const navigate = useNavigate();

  const [kindFilter, setKindFilter] = useState<'all' | PresetKind>('all');
  const [query, setQuery] = useState('');
  const [customRepo, setCustomRepo] = useState('');
  const [submittingCustom, setSubmittingCustom] = useState(false);

  const jobByRepo = useMemo(() => {
    const map = new Map<string, (typeof downloads)[number]>();
    for (const job of downloads) {
      if (!map.has(job.repo_id)) map.set(job.repo_id, job);
    }
    return map;
  }, [downloads]);

  const filteredPresets = useMemo(() => {
    const q = query.trim().toLowerCase();
    return presets.filter((p) => {
      if (kindFilter !== 'all' && p.kind !== kindFilter) return false;
      if (!q) return true;
      return (
        p.id.toLowerCase().includes(q) ||
        p.repo_id.toLowerCase().includes(q) ||
        p.arch.toLowerCase().includes(q)
      );
    });
  }, [presets, kindFilter, query]);

  const downloadedCount = presets.filter((p) => p.downloaded).length;

  const handleUseModel = (modelPath: string, kind: PresetKind | string, id: string) => {
    if (kind === 'vision') {
      setVisionModelPath(modelPath);
      setVisionModelId(id);
      navigate('/vision');
    } else {
      setSelectedModelPath(modelPath);
      setModelAlias(`${id}-${quant}`);
      navigate('/models');
    }
  };

  const handleCustomSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const repo = customRepo.trim();
    if (!repo) return;
    setSubmittingCustom(true);
    try {
      await triggerDownload(repo);
      setCustomRepo('');
    } finally {
      setSubmittingCustom(false);
    }
  };

  return (
    <div className="min-w-0">
      <PageHeader
        eyebrow="Model Marketplace"
        title="HuggingFace Model Hub"
        description="Browse curated architectures or fetch any compatible SafeTensors repository directly to models/."
        actions={
          <Badge tone="info" className="px-3 py-1 text-xs">
            <HubIcon className="h-3.5 w-3.5" />
            {downloadedCount}/{presets.length} Presets Downloaded
          </Badge>
        }
      />

      <MagicBentoCard className="mb-6 p-6">
        <form onSubmit={handleCustomSubmit} className="grid grid-cols-1 gap-4 md:grid-cols-[minmax(0,1fr)_auto]">
          <div className="min-w-0">
            <label
              htmlFor="custom-hf-repo"
              className="mb-1.5 block font-mono text-[11px] font-semibold uppercase"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Fetch Any HuggingFace Repository (owner/repo)
            </label>
            <input
              id="custom-hf-repo"
              value={customRepo}
              onChange={(e) => setCustomRepo(e.target.value)}
              placeholder="e.g. intfloat/e5-small-v2 or BAAI/bge-m3"
              className="m3-input w-full px-3.5 py-2.5 font-mono text-xs"
            />
          </div>
          <div className="flex items-end">
            <Magnet strength={0.14}>
              <Button type="submit" variant="primary" disabled={submittingCustom || !customRepo.trim()}>
                <DownloadIcon className="h-4 w-4" />
                <span>{submittingCustom ? 'Starting...' : 'Download Repo'}</span>
              </Button>
            </Magnet>
          </div>
        </form>
      </MagicBentoCard>

      <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Filter models by task">
          {FILTERS.map((f) => (
            <M3FilterChip
              key={f.id}
              label={f.label}
              selected={kindFilter === f.id}
              onClick={() => setKindFilter(f.id)}
            />
          ))}
        </div>

        <div className="relative w-full sm:w-64">
          <SearchIcon
            className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          />
          <label htmlFor="hub-search" className="visually-hidden">
            Search presets
          </label>
          <input
            id="hub-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter presets..."
            className="m3-input rounded-full py-1.5 pr-3 pl-9 text-xs"
          />
        </div>
      </div>

      {filteredPresets.length === 0 ? (
        <Card>
          <p className="text-sm" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            No curated presets match your current filter.
          </p>
        </Card>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {filteredPresets.map((preset, idx) => {
            const job = jobByRepo.get(preset.repo_id);
            const isActive =
              job !== undefined && (job.status === 'queued' || job.status === 'downloading');
            const ratio =
              job && job.total_bytes && job.total_bytes > 0
                ? Math.min(1, job.bytes_downloaded / job.total_bytes)
                : undefined;

            return (
              <MagicBentoCard key={preset.id} className="chamfer-tile flex min-w-0 flex-col justify-between p-5">
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-3">
                      <ModelGeometryGlyph index={idx} active={preset.downloaded} sizeClass="h-11 w-11 shrink-0" />
                      <div className="min-w-0">
                        <div className="truncate font-mono text-sm font-bold">{preset.id}</div>
                        <div
                          className="truncate font-mono text-[11px]"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          {preset.repo_id}
                        </div>
                      </div>
                    </div>
                    {preset.downloaded ? (
                      <Badge tone="ok" className="chamfer-corner-sm">
                        <CheckIcon className="h-3 w-3" />
                        On Disk
                      </Badge>
                    ) : (
                      <Badge tone="neutral" className="chamfer-corner-sm">~{preset.approx_mb} MB</Badge>
                    )}
                  </div>

                  <div className="mt-3 flex flex-wrap gap-1.5">
                    <Badge tone="info">{preset.kind}</Badge>
                    <Badge>{preset.arch}</Badge>
                  </div>
                </div>

                <div
                  className="mt-5 border-t pt-4"
                  style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)' }}
                >
                  {isActive && job ? (
                    <div className="space-y-2">
                      <div className="flex items-center justify-between font-mono text-[11px]">
                        <span className="truncate">{job.current_file}</span>
                        {ratio !== undefined && (
                          <span className="tabular-nums">{Math.round(ratio * 100)}%</span>
                        )}
                      </div>
                      <M3LinearProgress value={ratio} indeterminate={ratio === undefined} />
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span
                          className="font-mono text-[11px] tabular-nums"
                          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                        >
                          {formatMb(job.bytes_downloaded)}
                          {job.total_bytes ? ` / ${formatMb(job.total_bytes)}` : ''}
                        </span>
                        <Button
                          size="sm"
                          variant="danger"
                          onClick={() => void abortDownload(job.job_id)}
                        >
                          <CloseIcon className="h-3 w-3" />
                          Cancel
                        </Button>
                      </div>
                    </div>
                  ) : preset.downloaded && preset.model_path ? (
                    <Button
                      variant="tonal"
                      className="w-full"
                      onClick={() => handleUseModel(preset.model_path!, preset.kind, preset.id)}
                    >
                      <span>Configure & Load</span>
                      <ArrowForwardIcon className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                    </Button>
                  ) : (
                    <div>
                      <Button
                        variant="primary"
                        className="w-full"
                        onClick={() => void triggerDownload(preset.id)}
                      >
                        <DownloadIcon className="h-3.5 w-3.5" />
                        <span>Fetch (~{preset.approx_mb} MB)</span>
                      </Button>
                      {job && job.status === 'failed' && job.error && (
                        <p className="mt-2 font-mono text-[11px]" style={{ color: 'var(--md-sys-color-error)' }}>
                          {job.error}
                        </p>
                      )}
                    </div>
                  )}
                </div>
              </MagicBentoCard>
            );
          })}
        </div>
      )}

      {downloads.length > 0 && (
        <Card className="mt-6">
          <h2 className="mb-3 text-sm font-semibold">Download Activity</h2>
          <div
            className="overflow-x-auto rounded-xl border"
            style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
            tabIndex={0}
          >
            <table className="w-full border-collapse text-left text-xs">
              <caption className="visually-hidden">HuggingFace download job history</caption>
              <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                <tr>
                  <th scope="col" className="px-3 py-2.5 font-medium">Job</th>
                  <th scope="col" className="px-3 py-2.5 font-medium">Repository</th>
                  <th scope="col" className="px-3 py-2.5 font-medium">Status</th>
                  <th scope="col" className="px-3 py-2.5 font-medium">Progress</th>
                  <th scope="col" className="px-3 py-2.5 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                {downloads.map((d) => (
                  <tr key={d.job_id}>
                    <td className="px-3 py-2 font-mono">{d.job_id}</td>
                    <td className="px-3 py-2 font-mono">{d.repo_id}</td>
                    <td className="px-3 py-2">
                      <Badge
                        tone={
                          d.status === 'completed'
                            ? 'ok'
                            : d.status === 'failed' || d.status === 'cancelled'
                              ? 'err'
                              : 'info'
                        }
                      >
                        {d.status}
                      </Badge>
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums">
                      {formatMb(d.bytes_downloaded)}
                      {d.total_bytes ? ` / ${formatMb(d.total_bytes)}` : ''}
                    </td>
                    <td className="px-3 py-2 text-right">
                      {d.status === 'completed' ? (
                        <Button
                          size="sm"
                          onClick={() =>
                            handleUseModel(
                              d.model_path,
                              d.kind,
                              d.preset_id ?? d.repo_id.split('/').pop() ?? 'model',
                            )
                          }
                        >
                          Use
                        </Button>
                      ) : d.status === 'downloading' || d.status === 'queued' ? (
                        <Button
                          size="sm"
                          variant="danger"
                          onClick={() => void abortDownload(d.job_id)}
                        >
                          Cancel
                        </Button>
                      ) : (
                        <Button size="sm" onClick={() => void triggerDownload(d.repo_id)}>
                          Retry
                        </Button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
