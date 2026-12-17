import { useEffect, useState } from 'react';
import { fetchRoutesManifest, reloadRoutesManifest, routeQuery } from '@/api/client';
import { RouteManifestSchema, type RouteDecision } from '@/api/schemas';
import { CountUp, MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import { EmptyState } from '@/components/ui/EmptyState';
import { BoltIcon, RefreshIcon, RouterIcon } from '@/components/ui/Icons';
import {
  Badge,
  Button,
  M3CircularProgress,
  M3LinearProgress,
  PageHeader,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMs } from '@/lib/utils';

const QUICK_SAMPLES = [
  'Compile WGSL shaders for Metal',
  'Update my credit card and invoice',
  'Rotate expired API keys and OAuth2',
  'Best recipe for chocolate cake',
] as const;

export function RouterPage() {
  const { apiKey, routesPath, refreshAll, notify } = useStudio();
  const [query, setQuery] = useState('Compile WGSL shaders for Metal');
  const [topK, setTopK] = useState(3);
  const [running, setRunning] = useState(false);
  const [decision, setDecision] = useState<RouteDecision | null>(null);

  const [manifestView, setManifestView] = useState<'visual' | 'json'>('visual');
  const [manifestText, setManifestText] = useState('');
  const [manifestSaving, setManifestSaving] = useState(false);

  const loadManifest = async () => {
    try {
      const data = await fetchRoutesManifest(apiKey || undefined);
      setManifestText(JSON.stringify(data, null, 2));
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Failed to load routes manifest');
    }
  };

  useEffect(() => {
    void loadManifest();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runRoute = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q) return;
    if (overrideQuery) setQuery(overrideQuery);
    setRunning(true);
    try {
      const res = await routeQuery({ input: q, top_k: topK }, apiKey || undefined);
      setDecision(res.data);
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Routing failed');
    } finally {
      setRunning(false);
    }
  };

  const handleHotReload = async () => {
    setManifestSaving(true);
    try {
      const parsed = JSON.parse(manifestText);
      const res = await reloadRoutesManifest(parsed, apiKey || undefined);
      await refreshAll();
      notify('ok', `Hot-reloaded ${res.utterances} utterances (gpu=${String(res.gpu_scorer)})`);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Invalid route manifest');
    } finally {
      setManifestSaving(false);
    }
  };

  const parsedSummary = (() => {
    try {
      return RouteManifestSchema.safeParse(JSON.parse(manifestText));
    } catch {
      return null;
    }
  })();

  return (
    <div>
      <PageHeader
        eyebrow="Semantic Policy"
        title="Semantic Router & Cache"
        description="Test sub-millisecond intent matching, inspect Top-K cosine candidates, and hot-reload route definitions."
        actions={routesPath ? <Badge>{routesPath}</Badge> : undefined}
      />

      <div className="grid gap-6 lg:grid-cols-2">
        <MagicBentoCard className="space-y-4 p-5">
          <div className="flex items-center gap-2">
            <RouterIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
            <h2 className="text-sm font-semibold">Live Query Debugger</h2>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-[minmax(0,1fr)_5.5rem_auto]">
            <div>
              <label
                htmlFor="route-query-input"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                User Utterance
              </label>
              <input
                id="route-query-input"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="m3-input px-3 py-2 text-xs"
              />
            </div>
            <div>
              <label
                htmlFor="route-topk-input"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Top-K
              </label>
              <input
                id="route-topk-input"
                type="number"
                min={1}
                max={10}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value) || 3)}
                className="m3-input px-3 py-2 font-mono text-xs"
              />
            </div>
            <div className="flex items-end">
              <Magnet strength={0.14}>
                <Button variant="primary" onClick={() => void runRoute()} disabled={running}>
                  {running ? <M3CircularProgress /> : <BoltIcon className="h-4 w-4" />}
                  <span>Route</span>
                </Button>
              </Magnet>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {QUICK_SAMPLES.map((sample) => (
              <button
                key={sample}
                type="button"
                onClick={() => void runRoute(sample)}
                style={{
                  backgroundColor: 'var(--md-sys-color-surface-container-highest)',
                  color: 'var(--md-sys-color-on-surface-variant)',
                }}
                className="m3-interactive cursor-pointer rounded-full px-3 py-1 text-[11px] font-medium"
              >
                <md-ripple />
                {sample}
              </button>
            ))}
          </div>

          {decision ? (
            <div
              className="space-y-3 rounded-2xl border p-4"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 45%, transparent)',
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={decision.matched ? 'ok' : 'warn'} className="chamfer-corner-sm">
                    route={decision.route}
                  </Badge>
                  <Badge tone={decision.cache_hit ? 'tertiary' : 'neutral'} className="chamfer-corner-sm">
                    cache_hit={String(decision.cache_hit)}
                  </Badge>
                  <Badge>{formatMs(decision.latency_ms)}</Badge>
                </div>
                <span className="font-mono text-sm font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                  <CountUp to={decision.score * 100} decimals={1} suffix="%" />
                </span>
              </div>

              {decision.top_k.length > 0 && (
                <div className="space-y-2.5 pt-2">
                  <div
                    className="text-[11px] font-medium"
                    style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                  >
                    Top Candidates
                  </div>
                  {decision.top_k.map((cand) => (
                    <div key={cand.route} className="space-y-1">
                      <div className="flex justify-between font-mono text-xs">
                        <span>{cand.route}</span>
                        <span className="tabular-nums">{cand.score.toFixed(4)}</span>
                      </div>
                      <M3LinearProgress value={Math.max(0, Math.min(1, cand.score))} />
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <EmptyState
              icon={RouterIcon}
              title="Ready to Classify"
              description="Pick a sample utterance above or enter any query to inspect cosine routing scores and semantic cache behavior."
            />
          )}
        </MagicBentoCard>

        <MagicBentoCard className="space-y-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold">Route Manifest</h2>
              <p className="text-xs" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                Inspect intent clusters or hot-reload JSON live
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              <Button
                size="sm"
                variant={manifestView === 'visual' ? 'tonal' : 'text'}
                onClick={() => setManifestView('visual')}
              >
                Visual
              </Button>
              <Button
                size="sm"
                variant={manifestView === 'json' ? 'tonal' : 'text'}
                onClick={() => setManifestView('json')}
              >
                JSON
              </Button>
              <Button size="sm" variant="outlined" onClick={() => void loadManifest()}>
                <RefreshIcon className="h-3.5 w-3.5" />
                Reload
              </Button>
              <Button
                size="sm"
                variant="primary"
                disabled={manifestSaving}
                onClick={() => void handleHotReload()}
              >
                Hot-Reload
              </Button>
            </div>
          </div>

          {manifestView === 'visual' && parsedSummary?.success ? (
            <div className="space-y-2.5">
              {parsedSummary.data.routes.map((r) => (
                <div
                  key={r.name}
                  style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
                  className="rounded-xl p-3.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold">{r.name}</span>
                    <Badge tone="info">{r.utterances.length} utterances</Badge>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {r.utterances.map((u, i) => (
                      <span
                        key={i}
                        style={{
                          backgroundColor: 'var(--md-sys-color-surface-container-high)',
                          color: 'var(--md-sys-color-on-surface-variant)',
                        }}
                        className="rounded-lg px-2 py-0.5 text-[11px]"
                      >
                        {u}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div>
              <label htmlFor="routes-manifest-json" className="visually-hidden">
                Routes manifest JSON
              </label>
              <textarea
                id="routes-manifest-json"
                rows={13}
                value={manifestText}
                onChange={(e) => setManifestText(e.target.value)}
                className="m3-input p-3 font-mono text-xs"
              />
            </div>
          )}
        </MagicBentoCard>
      </div>
    </div>
  );
}
