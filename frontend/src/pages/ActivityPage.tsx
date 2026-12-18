import { useMemo, useState } from 'react';
import { CountUp, MagicBentoCard } from '@/components/motion/ReactBits';
import { CodeBlock } from '@/components/ui/CodeBlock';
import { EmptyState } from '@/components/ui/EmptyState';
import { ActivityIcon, RefreshIcon, TerminalIcon } from '@/components/ui/Icons';
import { Badge, Button, M3Switch, PageHeader } from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMs } from '@/lib/utils';

type SdkLang = 'curl' | 'python' | 'typescript';

export function ActivityPage() {
  const { tasks, metrics, polling, setPolling, activeModel, refreshAll } = useStudio();
  const [kindFilter, setKindFilter] = useState('all');
  const [sdkTab, setSdkTab] = useState<SdkLang>('curl');

  const kinds = useMemo(() => {
    const s = new Set(tasks.map((t) => t.kind));
    return ['all', ...Array.from(s).sort()];
  }, [tasks]);

  const filteredTasks = useMemo(
    () => (kindFilter === 'all' ? tasks : tasks.filter((t) => t.kind === kindFilter)),
    [tasks, kindFilter],
  );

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

        <MagicBentoCard className="p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <ActivityIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
              <h2 className="text-sm font-semibold">Task Execution Stream</h2>
              <Badge tone={polling ? 'ok' : 'neutral'}>{polling ? 'Live · 1.2s' : 'Paused'}</Badge>
            </div>
            <div className="flex items-center gap-2">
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
