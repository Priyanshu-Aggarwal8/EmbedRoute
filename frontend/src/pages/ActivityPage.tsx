import { useCallback, useMemo, useState, type FormEvent } from 'react';
import { ApiError, fetchRouteState, mutateRoute } from '@/api/client';
import type { MutationOutcome, RouteStateSummary } from '@/api/schemas';
import { CountUp, MagicBentoCard } from '@/components/motion/ReactBits';
import { CodeBlock } from '@/components/ui/CodeBlock';
import { EmptyState } from '@/components/ui/EmptyState';
import { ActivityIcon, RefreshIcon, RouterIcon, TerminalIcon } from '@/components/ui/Icons';
import { Badge, Button, M3Switch, PageHeader } from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMs } from '@/lib/utils';

type SdkLang = 'curl' | 'python' | 'typescript';
type MutationOp = 'upsert' | 'delete';

function parseEmbedMs(summary: string): number | null {
  const match = summary.match(/embed_ms=([0-9]+(?:\.[0-9]+)?)/);
  if (!match?.[1]) return null;
  const val = Number(match[1]);
  return Number.isFinite(val) ? val : null;
}

export function ActivityPage() {
  const { tasks, metrics, polling, setPolling, activeModel, apiKey, notify, refreshAll } =
    useStudio();
  const [kindFilter, setKindFilter] = useState('all');
  const [sdkTab, setSdkTab] = useState<SdkLang>('curl');

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [routeState, setRouteState] = useState<RouteStateSummary | null>(null);
  const [routeLoading, setRouteLoading] = useState(false);
  const [routeError, setRouteError] = useState<string | null>(null);
  const [storeUnavailable, setStoreUnavailable] = useState(false);
  const [lastOutcome, setLastOutcome] = useState<MutationOutcome | null>(null);

  const [mutationOp, setMutationOp] = useState<MutationOp>('upsert');
  const [routeName, setRouteName] = useState('');
  const [mutationGen, setMutationGen] = useState('1');
  const [threshold, setThreshold] = useState('0.75');
  const [utterancesText, setUtterancesText] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const kinds = useMemo(() => {
    const s = new Set(tasks.map((t) => t.kind));
    return ['all', ...Array.from(s).sort()];
  }, [tasks]);

  const mutateStats = useMemo(() => {
    const events = tasks.filter((t) => t.kind === 'routes_mutate');
    let applied = 0;
    let ignoredStale = 0;
    for (const ev of events) {
      if (/\bapplied=true\b/.test(ev.summary)) {
        applied += 1;
      } else if (/\bapplied=false\b/.test(ev.summary)) {
        ignoredStale += 1;
      }
    }
    const latest = events[0];
    const latestEmbedMs = latest ? parseEmbedMs(latest.summary) : null;
    const latestAcceptToVisibleMs = latest ? latest.latency_ms : null;
    return {
      total: events.length,
      applied,
      ignoredStale,
      latestEmbedMs,
      latestAcceptToVisibleMs,
    };
  }, [tasks]);

  const filteredTasks = useMemo(
    () => (kindFilter === 'all' ? tasks : tasks.filter((t) => t.kind === kindFilter)),
    [tasks, kindFilter],
  );

  const loadRouteState = useCallback(async () => {
    setRouteLoading(true);
    setRouteError(null);
    try {
      const state = await fetchRouteState(apiKey || undefined);
      setRouteState(state);
      setStoreUnavailable(false);
      setMutationGen((current) => {
        const parsed = Number(current);
        if (!Number.isFinite(parsed) || parsed <= state.active_generation) {
          return String(state.active_generation + 1);
        }
        return current;
      });
    } catch (err) {
      if (err instanceof ApiError && err.status === 501) {
        setRouteState(null);
        setStoreUnavailable(true);
        setRouteError(
          'RouteStore is not configured on this server (HTTP 501). Enable incremental RouteStore to inspect tombstones or apply mutations.',
        );
      } else {
        setRouteError(err instanceof Error ? err.message : 'Failed to fetch route state.');
      }
    } finally {
      setRouteLoading(false);
    }
  }, [apiKey]);

  const handleMutateSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const trimmedName = routeName.trim();
    const trimmedGen = mutationGen.trim();
    const gen = /^\d+$/.test(trimmedGen) ? Number(trimmedGen) : NaN;
    if (!trimmedName) {
      setRouteError('Route name is required.');
      return;
    }
    if (!Number.isSafeInteger(gen) || gen < 0) {
      setRouteError('Generation must be a non-negative integer.');
      return;
    }

    const utterances = utterancesText
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
    const parsedThreshold = Number(threshold);
    if (mutationOp === 'upsert') {
      if (utterances.length === 0) {
        setRouteError('Enter at least one utterance (one per line) for upsert.');
        return;
      }
      if (!Number.isFinite(parsedThreshold) || parsedThreshold < -1 || parsedThreshold > 1) {
        setRouteError('Threshold must be between -1 and 1.');
        return;
      }
    }

    setSubmitting(true);
    setRouteError(null);
    try {
      const payload =
        mutationOp === 'upsert'
          ? {
              op: 'upsert' as const,
              generation: gen,
              route: {
                name: trimmedName,
                utterances,
                threshold: parsedThreshold,
              },
            }
          : {
              op: 'delete' as const,
              generation: gen,
              name: trimmedName,
            };
      const { data } = await mutateRoute(payload, apiKey || undefined);
      setLastOutcome(data);
      setStoreUnavailable(false);
      setMutationGen(String(data.active_generation + 1));
      notify(
        data.applied ? 'ok' : 'info',
        data.applied
          ? `Applied ${mutationOp} on "${trimmedName}" (active gen ${data.active_generation})`
          : `Ignored stale ${mutationOp} on "${trimmedName}" (active gen ${data.active_generation})`,
      );
      await Promise.all([loadRouteState(), refreshAll()]);
    } catch (err) {
      if (err instanceof ApiError && err.status === 501) {
        setStoreUnavailable(true);
        setRouteError(
          'Incremental route mutations are unavailable because RouteStore is not configured on this server (HTTP 501).',
        );
      } else {
        setRouteError(err instanceof Error ? err.message : 'Mutation failed.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  const embedMs = lastOutcome?.embed_ms ?? mutateStats.latestEmbedMs ?? 0;
  const acceptToVisibleMs =
    lastOutcome?.accept_to_visible_ms ?? mutateStats.latestAcceptToVisibleMs ?? 0;
  const hasLatencySample = lastOutcome !== null || mutateStats.latestAcceptToVisibleMs !== null;
  const maxLatencyMs = Math.max(embedMs, acceptToVisibleMs, 0.001);
  const embedBarPct =
    hasLatencySample && embedMs > 0 ? Math.max(4, Math.min(100, (embedMs / maxLatencyMs) * 100)) : 0;
  const visibleBarPct =
    hasLatencySample && acceptToVisibleMs > 0
      ? Math.max(4, Math.min(100, (acceptToVisibleMs / maxLatencyMs) * 100))
      : 0;

  const modelName = activeModel || 'bge-small-en-v1.5';
  const snippets: Record<SdkLang, { language: string; label: string; code: string }> = {
    curl: {
      language: 'bash',
      label: 'POST /v1/embeddings',
      code: `curl -sS http://127.0.0.1:8080/v1/embeddings \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${modelName}","input":["Hardware-agnostic WGSL shaders"]}'`,
    },
    python: {
      language: 'python',
      label: 'openai-python',
      code: `from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.embeddings.create(
    model="${modelName}",
    input=["Hardware-agnostic WGSL shaders"],
)
print(len(resp.data[0].embedding))`,
    },
    typescript: {
      language: 'typescript',
      label: 'fetch',
      code: `const res = await fetch("http://127.0.0.1:8080/v1/embeddings", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: "${modelName}",
    input: ["Hardware-agnostic WGSL shaders"],
  }),
});
const { data } = await res.json();`,
    },
  };

  const activeSnippet = snippets[sdkTab];

  return (
    <div>
      <PageHeader
        eyebrow="Observability"
        title="Telemetry & API Snippets"
        description="Inspect live inference audit logs, Prometheus metrics, and OpenAI-compatible client snippets."
        actions={
          <>
            <M3Switch checked={polling} onChange={setPolling} label="Live polling (1.2s)" />
            <Button size="sm" variant="tonal" onClick={() => void refreshAll()}>
              <RefreshIcon className="h-3.5 w-3.5" />
              <span>Refresh</span>
            </Button>
          </>
        }
      />

      <div className="space-y-6">
        <div className="grid gap-4 sm:grid-cols-3">
          <MagicBentoCard className="chamfer-corner-sm p-4">
            <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Recorded Session Tasks
            </div>
            <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
              <CountUp to={tasks.length} />
            </div>
          </MagicBentoCard>
          <MagicBentoCard className="chamfer-corner-sm p-4">
            <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Vectors Embedded
            </div>
            <div className="mt-1 font-mono text-2xl font-black tabular-nums">
              <CountUp to={metrics.vectorsTotal} />
            </div>
          </MagicBentoCard>
          <MagicBentoCard className="chamfer-corner-sm p-4">
            <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
              Route Dispatches
            </div>
            <div className="mt-1 font-mono text-2xl font-black tabular-nums" style={{ color: 'var(--md-ext-success)' }}>
              <CountUp to={metrics.routerRequestsTotal} />
            </div>
          </MagicBentoCard>
        </div>

        <MagicBentoCard className="p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <RouterIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
              <h2 className="text-sm font-semibold">Route State &amp; Mutations</h2>
              {routeState && (
                <Badge tone="info">gen {routeState.active_generation}</Badge>
              )}
              {storeUnavailable && <Badge tone="warn">501 · No RouteStore</Badge>}
            </div>
            <Button
              size="sm"
              variant="outlined"
              aria-expanded={drawerOpen}
              aria-controls="activity_route_state_drawer"
              onClick={() => {
                const nextOpen = !drawerOpen;
                setDrawerOpen(nextOpen);
                if (nextOpen && routeState === null && !storeUnavailable && !routeLoading) {
                  void loadRouteState();
                }
              }}
            >
              {drawerOpen ? 'Hide Inspector' : 'Inspect Route State'}
            </Button>
          </div>

          {drawerOpen && (
            <div
              id="activity_route_state_drawer"
              className="mt-4 space-y-4 border-t pt-4"
              style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone="ok">applied: {mutateStats.applied}</Badge>
                  <Badge tone="warn">ignored_stale: {mutateStats.ignoredStale}</Badge>
                  {lastOutcome && (
                    <Badge tone={lastOutcome.applied ? 'ok' : 'warn'}>
                      last: {lastOutcome.applied ? 'applied' : 'ignored_stale'} (gen{' '}
                      {lastOutcome.accepted_generation} → {lastOutcome.active_generation})
                    </Badge>
                  )}
                </div>
                <Button
                  size="sm"
                  variant="tonal"
                  disabled={routeLoading}
                  onClick={() => void loadRouteState()}
                >
                  <RefreshIcon className="h-3.5 w-3.5" />
                  <span>{routeLoading ? 'Loading...' : 'Refresh State'}</span>
                </Button>
              </div>

              {routeError && (
                <div
                  role="alert"
                  className="rounded-xl border px-3 py-2 text-xs"
                  style={{
                    borderColor: storeUnavailable
                      ? 'var(--md-ext-warn-container)'
                      : 'var(--md-sys-color-error-container)',
                    backgroundColor: storeUnavailable
                      ? 'var(--md-ext-warn-container)'
                      : 'var(--md-sys-color-error-container)',
                    color: storeUnavailable
                      ? 'var(--md-ext-on-warn-container)'
                      : 'var(--md-sys-color-on-error-container)',
                  }}
                >
                  {routeError}
                </div>
              )}

              <div className="grid gap-3 sm:grid-cols-3">
                <div
                  className="rounded-xl border p-3"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  }}
                >
                  <div
                    className="font-mono text-[10px] uppercase"
                    style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                  >
                    Active Generation
                  </div>
                  <div className="mt-1 font-mono text-lg font-bold tabular-nums">
                    {routeState ? routeState.active_generation : '—'}
                  </div>
                </div>
                <div
                  className="rounded-xl border p-3"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  }}
                >
                  <div
                    className="font-mono text-[10px] uppercase"
                    style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                  >
                    Active Routes
                  </div>
                  <div
                    className="mt-1 font-mono text-lg font-bold tabular-nums"
                    style={{ color: 'var(--md-ext-success)' }}
                  >
                    {routeState ? routeState.active_count : '—'}
                  </div>
                </div>
                <div
                  className="rounded-xl border p-3"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  }}
                >
                  <div
                    className="font-mono text-[10px] uppercase"
                    style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                  >
                    Tombstones
                  </div>
                  <div className="mt-1 font-mono text-lg font-bold tabular-nums">
                    {routeState ? routeState.tombstone_count : '—'}
                  </div>
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div
                  className="rounded-xl border p-3"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  }}
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono">embed_ms</span>
                    <span className="font-mono font-semibold tabular-nums">
                      {hasLatencySample ? formatMs(embedMs) : '—'}
                    </span>
                  </div>
                  <div
                    className="mt-2 h-2 overflow-hidden rounded-full"
                    style={{ backgroundColor: 'var(--md-sys-color-surface-container-highest)' }}
                  >
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${embedBarPct}%`,
                        backgroundColor: 'var(--md-sys-color-primary)',
                      }}
                    />
                  </div>
                </div>
                <div
                  className="rounded-xl border p-3"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  }}
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono">accept_to_visible_ms</span>
                    <span className="font-mono font-semibold tabular-nums">
                      {hasLatencySample ? formatMs(acceptToVisibleMs) : '—'}
                    </span>
                  </div>
                  <div
                    className="mt-2 h-2 overflow-hidden rounded-full"
                    style={{ backgroundColor: 'var(--md-sys-color-surface-container-highest)' }}
                  >
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${visibleBarPct}%`,
                        backgroundColor: 'var(--md-sys-color-tertiary)',
                      }}
                    />
                  </div>
                </div>
              </div>

              <div className="grid gap-4 lg:grid-cols-2">
                <form
                  onSubmit={(e) => void handleMutateSubmit(e)}
                  className="space-y-3 rounded-xl border p-3"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  }}
                >
                  <div className="font-mono text-[11px] font-semibold uppercase">
                    Apply Mutation (POST /v1/routes/mutate)
                  </div>
                  <div className="grid gap-2 sm:grid-cols-3">
                    <label className="space-y-1 text-xs">
                      <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>Op</span>
                      <select
                        value={mutationOp}
                        onChange={(e) => setMutationOp(e.target.value as MutationOp)}
                        className="m3-input w-full px-2.5 py-1.5 text-xs"
                      >
                        <option value="upsert">upsert</option>
                        <option value="delete">delete</option>
                      </select>
                    </label>
                    <label className="space-y-1 text-xs">
                      <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>Route</span>
                      <input
                        type="text"
                        value={routeName}
                        onChange={(e) => setRouteName(e.target.value)}
                        placeholder="billing"
                        className="m3-input w-full px-2.5 py-1.5 text-xs"
                      />
                    </label>
                    <label className="space-y-1 text-xs">
                      <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                        Generation
                      </span>
                      <input
                        type="number"
                        min={0}
                        step={1}
                        value={mutationGen}
                        onChange={(e) => setMutationGen(e.target.value)}
                        className="m3-input w-full px-2.5 py-1.5 font-mono text-xs"
                      />
                    </label>
                  </div>

                  {mutationOp === 'upsert' && (
                    <div className="grid gap-2 sm:grid-cols-3">
                      <label className="space-y-1 text-xs sm:col-span-2">
                        <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                          Utterances (one per line)
                        </span>
                        <textarea
                          rows={2}
                          value={utterancesText}
                          onChange={(e) => setUtterancesText(e.target.value)}
                          placeholder={'check my invoice\nbilling statement'}
                          className="m3-input w-full px-2.5 py-1.5 text-xs"
                        />
                      </label>
                      <label className="space-y-1 text-xs">
                        <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                          Threshold
                        </span>
                        <input
                          type="number"
                          min={-1}
                          max={1}
                          step={0.05}
                          value={threshold}
                          onChange={(e) => setThreshold(e.target.value)}
                          className="m3-input w-full px-2.5 py-1.5 font-mono text-xs"
                        />
                      </label>
                    </div>
                  )}

                  <div className="flex justify-end">
                    <Button type="submit" size="sm" variant="primary" disabled={submitting}>
                      {submitting ? 'Applying...' : `Send ${mutationOp}`}
                    </Button>
                  </div>
                </form>

                <div
                  className="rounded-xl border p-3"
                  style={{
                    borderColor: 'var(--md-sys-color-outline-variant)',
                    backgroundColor: 'var(--md-sys-color-surface-container-low)',
                  }}
                >
                  <div className="mb-2 font-mono text-[11px] font-semibold uppercase">
                    Snapshot Records ({routeState?.routes.length ?? 0})
                  </div>
                  {!routeState || routeState.routes.length === 0 ? (
                    <p
                      className="text-xs"
                      style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                    >
                      {storeUnavailable
                        ? 'Unavailable without a configured RouteStore.'
                        : 'No route records in the active snapshot yet.'}
                    </p>
                  ) : (
                    <div className="max-h-40 overflow-auto">
                      <table className="w-full border-collapse text-left text-xs">
                        <thead>
                          <tr style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                            <th scope="col" className="pb-1.5 pr-2 font-medium">Route</th>
                            <th scope="col" className="pb-1.5 pr-2 font-medium">Kind</th>
                            <th scope="col" className="pb-1.5 pr-2 font-medium">Gen</th>
                            <th scope="col" className="pb-1.5 font-medium">Utterances</th>
                          </tr>
                        </thead>
                        <tbody
                          className="divide-y"
                          style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
                        >
                          {routeState.routes.map((rec) => (
                            <tr key={rec.name}>
                              <td className="py-1.5 pr-2 font-mono">{rec.name}</td>
                              <td className="py-1.5 pr-2">
                                <Badge tone={rec.kind === 'active' ? 'ok' : 'warn'}>
                                  {rec.kind}
                                </Badge>
                              </td>
                              <td className="py-1.5 pr-2 font-mono tabular-nums">
                                {rec.generation}
                              </td>
                              <td className="py-1.5 font-mono tabular-nums">
                                {rec.utterance_count ?? '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </MagicBentoCard>

        <MagicBentoCard className="p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <ActivityIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
              <h2 className="text-sm font-semibold">Task Execution Stream</h2>
              <Badge tone={polling ? 'ok' : 'neutral'}>{polling ? 'Live · 1.2s' : 'Paused'}</Badge>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                className="cursor-pointer rounded-full focus-visible:outline-2"
                onClick={() =>
                  setKindFilter((cur) => (cur === 'routes_mutate' ? 'all' : 'routes_mutate'))
                }
                title="Toggle routes_mutate filter"
              >
                <Badge tone={kindFilter === 'routes_mutate' ? 'info' : 'neutral'}>
                  routes_mutate · {mutateStats.total}
                </Badge>
              </button>
              <label
                htmlFor="task-kind-filter"
                className="text-xs"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Kind
              </label>
              <select
                id="task-kind-filter"
                value={kindFilter}
                onChange={(e) => setKindFilter(e.target.value)}
                className="m3-input w-auto px-3 py-1 text-xs"
              >
                {kinds.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {filteredTasks.length === 0 ? (
            <EmptyState
              icon={ActivityIcon}
              title="No Executed Tasks Recorded Yet"
              description="Run an embedding, route query, benchmark, or HuggingFace download to stream live audit telemetry."
            />
          ) : (
            <div
              className="max-h-96 overflow-auto rounded-xl border"
              style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
              tabIndex={0}
            >
              <table className="w-full border-collapse text-left text-xs">
                <caption className="visually-hidden">Recent inference and management operations</caption>
                <thead className="sticky top-0" style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                  <tr>
                    <th scope="col" className="px-3 py-2.5">#</th>
                    <th scope="col" className="px-3 py-2.5">Task</th>
                    <th scope="col" className="px-3 py-2.5">Model / Prec</th>
                    <th scope="col" className="px-3 py-2.5">Status</th>
                    <th scope="col" className="px-3 py-2.5">Latency</th>
                    <th scope="col" className="px-3 py-2.5">Details</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                  {filteredTasks.map((t) => (
                    <tr key={t.seq}>
                      <td className="px-3 py-2 font-mono tabular-nums">{t.seq}</td>
                      <td className="px-3 py-2 font-semibold">{t.kind}</td>
                      <td className="px-3 py-2 font-mono">
                        {t.model}{' '}
                        <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                          {t.precision}
                        </span>
                      </td>
                      <td className="px-3 py-2">
                        <Badge tone={t.status >= 200 && t.status < 300 ? 'ok' : 'err'}>
                          {t.status}
                        </Badge>
                      </td>
                      <td className="px-3 py-2 font-mono tabular-nums">{formatMs(t.latency_ms)}</td>
                      <td className="px-3 py-2">{t.summary}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </MagicBentoCard>

        <MagicBentoCard className="space-y-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <TerminalIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
              <h2 className="text-sm font-semibold">Client Integration Snippets</h2>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  { id: 'curl', label: 'cURL' },
                  { id: 'python', label: 'Python SDK' },
                  { id: 'typescript', label: 'TypeScript' },
                ] as const
              ).map((tab) => (
                <Button
                  key={tab.id}
                  size="sm"
                  variant={sdkTab === tab.id ? 'tonal' : 'text'}
                  onClick={() => setSdkTab(tab.id)}
                >
                  {tab.label}
                </Button>
              ))}
            </div>
          </div>

          <CodeBlock
            code={activeSnippet.code}
            language={activeSnippet.language}
            label={activeSnippet.label}
          />
        </MagicBentoCard>

        <MagicBentoCard className="p-5">
          <details>
            <summary className="cursor-pointer font-mono text-xs font-semibold uppercase">
              Raw Prometheus Exposition (/metrics)
            </summary>
            <pre
              className="mt-3 max-h-64 overflow-auto rounded-xl p-3 font-mono text-[11px]"
              style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
            >
              {metrics.raw || 'Waiting for /metrics...'}
            </pre>
          </details>
        </MagicBentoCard>
      </div>
    </div>
  );
}
