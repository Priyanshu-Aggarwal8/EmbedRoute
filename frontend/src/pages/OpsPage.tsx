import { useCallback, useEffect, useState } from 'react';
import { ApiError, fetchGatewayUpstreams, fetchHaStatus } from '@/api/client';
import type { HaStatus, UpstreamStatus } from '@/api/schemas';
import { CountUp, MagicBentoCard } from '@/components/motion/ReactBits';
import { CodeBlock } from '@/components/ui/CodeBlock';
import { EmptyState } from '@/components/ui/EmptyState';
import { ClusterIcon, RefreshIcon, ShieldIcon } from '@/components/ui/Icons';
import { Badge, Button, M3LinearProgress, PageHeader } from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';

const GATEWAY_CONFIG_SAMPLE = `{
  "upstreams": {
    "vllm-primary": {
      "base_url": "http://127.0.0.1:8000",
      "model": "Qwen/Qwen2.5-0.5B-Instruct",
      "failure_threshold": 3,
      "cooldown_ms": 15000,
      "fallback_upstream": "vllm-backup"
    }
  }
}`;

function circuitBadgeTone(state: string): 'ok' | 'warn' | 'err' {
  const s = state.toLowerCase();
  if (s === 'closed') return 'ok';
  if (s === 'half_open' || s === 'halfopen') return 'warn';
  return 'err';
}

function roleBadgeTone(role: string): 'ok' | 'info' | 'neutral' {
  const r = role.toLowerCase();
  if (r === 'leader') return 'ok';
  if (r === 'standby') return 'info';
  return 'neutral';
}

export function OpsPage() {
  const { apiKey, metrics, online, notify } = useStudio();
  const [ha, setHa] = useState<HaStatus | null>(null);
  const [upstreams, setUpstreams] = useState<UpstreamStatus[]>([]);
  const [gatewayConfigured, setGatewayConfigured] = useState(true);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const haRes = await fetchHaStatus(apiKey || undefined);
      setHa(haRes);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Failed to load HA status');
    }
    try {
      const gwRes = await fetchGatewayUpstreams(apiKey || undefined);
      setGatewayConfigured(true);
      setUpstreams(gwRes.upstreams);
    } catch (err) {
      if (err instanceof ApiError && err.status === 501) {
        setGatewayConfigured(false);
        setUpstreams([]);
      } else {
        notify('err', err instanceof Error ? err.message : 'Failed to load gateway upstreams');
      }
    } finally {
      setLoading(false);
    }
  }, [apiKey, notify]);

  useEffect(() => {
    if (online) {
      void refresh();
    }
  }, [online, refresh]);

  const kvUsed = metrics?.kvPagesUsed ?? 0;
  const kvTotal = metrics?.kvPagesTotal ?? 0;
  const kvUtil = kvTotal > 0 ? Math.min(1, kvUsed / kvTotal) : 0;
  const expiresLabel =
    ha?.expires_at_ms !== null && ha?.expires_at_ms !== undefined
      ? new Date(ha.expires_at_ms).toLocaleTimeString()
      : 'n/a';

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Operations & Resilience"
        title="Gateway & HA"
        description="Inspect vLLM upstream circuit breakers, cluster lease election, PagedAttention KV pool usage, and replication lag."
        actions={
          <Button variant="tonal" size="sm" onClick={() => void refresh()} disabled={loading || !online}>
            <RefreshIcon className="h-4 w-4" />
            <span>{loading ? 'Refreshing…' : 'Refresh'}</span>
          </Button>
        }
      />

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MagicBentoCard className="p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>HA Role</span>
            <Badge tone={roleBadgeTone(ha?.role ?? 'standalone')}>
              {(ha?.role ?? 'unknown').toUpperCase()}
            </Badge>
          </div>
          <div className="mt-2 truncate font-mono text-lg font-bold">
            {ha?.node_id ?? '—'}
          </div>
          <div className="mt-1 font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            epoch {ha?.leader_epoch ?? 0} · holder {ha?.lease_holder ?? 'none'}
          </div>
        </MagicBentoCard>

        <MagicBentoCard className="p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>KV Cache Pages</span>
            <Badge tone={kvTotal > 0 ? 'info' : 'neutral'}>
              {kvTotal > 0 ? `${Math.round(kvUtil * 100)}%` : 'idle'}
            </Badge>
          </div>
          <div className="mt-2 font-mono text-2xl font-black tabular-nums">
            <CountUp to={kvUsed} />
            <span className="ml-1 text-xs font-semibold opacity-65">/ {kvTotal}</span>
          </div>
          <div className="mt-2">
            <M3LinearProgress value={kvUtil} />
          </div>
        </MagicBentoCard>

        <MagicBentoCard className="p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>Prefix Cache & Preemptions</span>
            <Badge tone={(metrics?.kvPreemptionsTotal ?? 0) > 0 ? 'warn' : 'ok'}>
              {(metrics?.kvPreemptionsTotal ?? 0)} preempt
            </Badge>
          </div>
          <div className="mt-2 font-mono text-2xl font-black tabular-nums">
            <CountUp to={metrics?.kvCachedPrefixes ?? 0} />
          </div>
          <div className="mt-1 font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            cached KV prefixes
          </div>
        </MagicBentoCard>

        <MagicBentoCard className="p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            <span>Replication Lag</span>
            <Badge tone={(metrics?.replicationLagGenerations ?? 0) > 0 ? 'warn' : 'ok'}>
              {(metrics?.tenantRateLimitedTotal ?? 0)} 429s
            </Badge>
          </div>
          <div className="mt-2 font-mono text-2xl font-black tabular-nums">
            <CountUp to={metrics?.replicationLagGenerations ?? 0} />
          </div>
          <div className="mt-1 font-mono text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
            generations behind · lease exp {expiresLabel}
          </div>
        </MagicBentoCard>
      </section>

      <MagicBentoCard className="p-6">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <ClusterIcon className="h-5 w-5" style={{ color: 'var(--md-sys-color-primary)' }} />
            <h2 className="text-sm font-semibold">Upstream vLLM Gateway Circuit Breakers</h2>
          </div>
          <Badge tone={gatewayConfigured ? 'ok' : 'neutral'}>
            {gatewayConfigured ? `${upstreams.length} configured` : 'NOT CONFIGURED'}
          </Badge>
        </div>

        {!gatewayConfigured ? (
          <div className="space-y-4">
            <EmptyState
              icon={ShieldIcon}
              title="Upstream gateway is disabled"
              description="Set EMBEDROUTE_UPSTREAMS_CONFIG to a JSON file to enable vLLM/OpenAI chat proxying with circuit breakers, fallback chains, tenant cache isolation, and optional PII redaction."
            />
            <CodeBlock label="upstreams.json" language="json" code={GATEWAY_CONFIG_SAMPLE} />
          </div>
        ) : upstreams.length === 0 ? (
          <EmptyState
            icon={ClusterIcon}
            title="No upstreams reported"
            description="Add entries under upstreams in EMBEDROUTE_UPSTREAMS_CONFIG and restart the server."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead>
                <tr className="border-b opacity-70" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                  <th className="py-2 pr-4">Upstream</th>
                  <th className="py-2 pr-4">Circuit</th>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4 text-right">Requests</th>
                  <th className="py-2 pr-4 text-right">Errors</th>
                  <th className="py-2 pr-4 text-right">Fail Streak</th>
                  <th className="py-2">Fallback</th>
                </tr>
              </thead>
              <tbody>
                {upstreams.map((u) => {
                  const errRate = u.requests > 0 ? ((u.errors / u.requests) * 100).toFixed(1) : '0.0';
                  return (
                    <tr
                      key={u.name}
                      className="border-b"
                      style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 35%, transparent)' }}
                    >
                      <td className="py-2.5 pr-4">
                        <div className="font-bold">{u.name}</div>
                        <div className="text-[10.5px] opacity-65">{u.base_url}</div>
                      </td>
                      <td className="py-2.5 pr-4">
                        <Badge tone={circuitBadgeTone(u.state)}>{u.state.toUpperCase()}</Badge>
                      </td>
                      <td className="py-2.5 pr-4">{u.model ?? 'passthrough'}</td>
                      <td className="py-2.5 pr-4 text-right tabular-nums">{u.requests}</td>
                      <td className="py-2.5 pr-4 text-right tabular-nums">
                        {u.errors} ({errRate}%)
                      </td>
                      <td className="py-2.5 pr-4 text-right tabular-nums">{u.consecutive_failures}</td>
                      <td className="py-2.5">{u.fallback_upstream ?? '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </MagicBentoCard>
    </div>
  );
}
