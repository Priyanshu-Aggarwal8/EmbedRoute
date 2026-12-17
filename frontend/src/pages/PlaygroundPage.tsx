import { useState, type FormEvent } from 'react';
import { Link, NavLink, Navigate, Route, Routes } from 'react-router';
import { createEmbeddings, rerankDocuments, streamChatCompletion } from '@/api/client';
import { MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import { EmptyState } from '@/components/ui/EmptyState';
import { ChatIcon, CopyIcon, PlaygroundIcon, SendIcon, TrophyIcon } from '@/components/ui/Icons';
import {
  Badge,
  Button,
  M3CircularProgress,
  M3LinearProgress,
  M3Switch,
  PageHeader,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { cosineSimilarity, formatMs } from '@/lib/utils';

function EmbeddingsWorkspace() {
  const { activeModel, apiKey, refreshAll, notify } = useStudio();
  const [inputsText, setInputsText] = useState(
    'Compile WGSL compute shaders with Naga for Vulkan and Metal\nWrite portable GPU kernels across Apple Silicon and NVIDIA\nReset my account billing credit card and invoice',
  );
  const [dims, setDims] = useState('');
  const [encodingFormat, setEncodingFormat] = useState<'float' | 'base64'>('float');
  const [loading, setLoading] = useState(false);
  const [resultSummary, setResultSummary] = useState<string | null>(null);
  const [vectors, setVectors] = useState<number[][]>([]);
  const [linesUsed, setLinesUsed] = useState<string[]>([]);

  const handleRun = async () => {
    const lines = inputsText
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    if (lines.length === 0) return;
    setLoading(true);
    try {
      const res = await createEmbeddings(
        {
          model: activeModel || undefined,
          input: lines,
          dimensions: dims ? Number(dims) : undefined,
          encoding_format: encodingFormat,
        },
        apiKey || undefined,
      );
      const first = res.data.data[0]?.embedding;
      const preview = Array.isArray(first)
        ? `[${first
            .slice(0, 8)
            .map((v) => v.toFixed(4))
            .join(', ')}, ...]`
        : `${String(first ?? '').slice(0, 64)}...`;
      setResultSummary(
        `model=${res.data.model} · items=${res.data.data.length} · dim=${Array.isArray(first) ? first.length : 'base64'} · tokens=${res.data.usage.total_tokens} · roundtrip=${formatMs(res.latencyMs)}\nsample[0]=${preview}`,
      );
      if (Array.isArray(first)) {
        setVectors(
          res.data.data
            .map((d) => d.embedding)
            .filter((v): v is number[] => Array.isArray(v)),
        );
        setLinesUsed(lines);
      } else {
        setVectors([]);
      }
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Embedding request failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <MagicBentoCard className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <label
            htmlFor="embed-batch-input"
            className="text-xs font-medium"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            Batch Input Texts (one prompt per line)
          </label>
          <div className="flex flex-wrap gap-1.5">
            {[
              {
                label: 'GPU Shaders vs Billing',
                text: 'Compile WGSL compute shaders with Naga for Vulkan and Metal\nWrite portable GPU kernels across Apple Silicon and NVIDIA\nReset my account billing credit card and invoice',
              },
              {
                label: 'Auth & Infrastructure',
                text: 'Rotate OAuth2 client credentials cleanly\nRefresh short-lived API bearer tokens\nConfigure automatic batch coalescing window',
              },
            ].map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => setInputsText(preset.text)}
                style={{
                  backgroundColor: 'var(--md-sys-color-surface-container-highest)',
                  color: 'var(--md-sys-color-on-surface-variant)',
                }}
                className="m3-interactive cursor-pointer rounded-full px-2.5 py-0.5 text-[11px]"
              >
                <md-ripple />
                {preset.label}
              </button>
            ))}
          </div>
        </div>
        <textarea
          id="embed-batch-input"
          rows={4}
          value={inputsText}
          onChange={(e) => setInputsText(e.target.value)}
          className="m3-input p-3 font-mono text-xs"
        />

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <div>
            <label
              htmlFor="embed-dims-select"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Matryoshka Truncation
            </label>
            <select
              id="embed-dims-select"
              value={dims}
              onChange={(e) => setDims(e.target.value)}
              className="m3-input px-3 py-2 text-xs"
            >
              <option value="">Full Model Dimension</option>
              <option value="256">256 dims</option>
              <option value="128">128 dims</option>
              <option value="64">64 dims</option>
            </select>
          </div>
          <div>
            <label
              htmlFor="embed-format-select"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Encoding Format
            </label>
            <select
              id="embed-format-select"
              value={encodingFormat}
              onChange={(e) =>
                setEncodingFormat(e.target.value === 'base64' ? 'base64' : 'float')
              }
              className="m3-input px-3 py-2 text-xs"
            >
              <option value="float">float (JSON array)</option>
              <option value="base64">base64 (IEEE-754)</option>
            </select>
          </div>
          <div className="flex items-end">
            <Magnet strength={0.14} className="w-full">
              <Button variant="primary" className="w-full" onClick={handleRun} disabled={loading}>
                {loading ? <M3CircularProgress /> : <PlaygroundIcon className="h-4 w-4" />}
                <span>Run /v1/embeddings</span>
              </Button>
            </Magnet>
          </div>
        </div>

        {resultSummary && (
          <div className="mt-4 space-y-2">
            <div className="flex items-center justify-between">
              <Badge tone="ok" className="chamfer-corner-sm">200 OK</Badge>
              {vectors.length > 0 && (
                <Button
                  size="sm"
                  variant="text"
                  onClick={async () => {
                    await navigator.clipboard.writeText(JSON.stringify(vectors));
                    notify('ok', 'Copied normalized float vectors to clipboard');
                  }}
                >
                  <CopyIcon className="h-3.5 w-3.5" />
                  Copy Vectors JSON
                </Button>
              )}
            </div>
            <pre
              className="overflow-x-auto rounded-xl p-3 font-mono text-xs"
              style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
            >
              {resultSummary}
            </pre>
          </div>
        )}
      </MagicBentoCard>

      {vectors.length > 1 && (
        <MagicBentoCard className="p-5">
          <h2 className="mb-3 text-sm font-semibold">Pairwise Cosine Similarity Matrix</h2>
          <div
            className="overflow-x-auto rounded-xl border"
            style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
            tabIndex={0}
          >
            <table className="w-full border-collapse text-center font-mono text-xs">
              <caption className="visually-hidden">Pairwise cosine similarity scores</caption>
              <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                <tr>
                  <th scope="col" className="px-3 py-2 text-left">Input</th>
                  {linesUsed.map((_, i) => (
                    <th key={i} scope="col" className="px-3 py-2">#{i + 1}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                {vectors.map((vi, i) => (
                  <tr key={i}>
                    <th
                      scope="row"
                      className="px-3 py-2 text-left font-normal"
                      style={{ backgroundColor: 'var(--md-sys-color-surface-container-low)' }}
                    >
                      #{i + 1}: {(linesUsed[i] ?? '').slice(0, 26)}...
                    </th>
                    {vectors.map((vj, j) => {
                      const sim = cosineSimilarity(vi, vj);
                      const pct = Math.max(8, Math.min(42, Math.round(Math.abs(sim) * 42)));
                      return (
                        <td
                          key={j}
                          className="px-3 py-2 tabular-nums"
                          style={{
                            backgroundColor: `color-mix(in srgb, var(--md-sys-color-primary) ${pct}%, transparent)`,
                          }}
                        >
                          {sim.toFixed(4)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </MagicBentoCard>
      )}
    </div>
  );
}

function RerankWorkspace() {
  const { activeModel, apiKey, refreshAll, notify } = useStudio();
  const [query, setQuery] = useState('How does EmbedRoute run shaders across AMD, Apple, and NVIDIA?');
  const [docsText, setDocsText] = useState(
    'EmbedRoute compiles portable WGSL shaders via Naga to Vulkan SPIR-V, Apple Metal, and DX12.\nConfigure quarterly enterprise invoice payments and billing alerts.\nReset OAuth2 client secrets and rotate API keys safely.',
  );
  const [strategy, setStrategy] = useState<'auto' | 'cross_encoder' | 'maxsim'>('auto');
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<
    Array<{ index: number; relevance_score: number; text: string }>
  >([]);
  const [meta, setMeta] = useState<string | null>(null);

  const handleRerank = async () => {
    const documents = docsText
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    if (!query.trim() || documents.length === 0) return;
    setLoading(true);
    try {
      const res = await rerankDocuments(
        {
          model: activeModel || undefined,
          query,
          documents,
          top_n: documents.length,
          return_documents: true,
          strategy,
        },
        apiKey || undefined,
      );
      setResults(
        res.data.results.map((r) => ({
          index: r.index,
          relevance_score: r.relevance_score,
          text: r.document?.text ?? documents[r.index] ?? '',
        })),
      );
      setMeta(
        `model=${res.data.model} · strategy=${strategy} · tokens=${res.data.usage.total_tokens} · ${formatMs(res.latencyMs)}`,
      );
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Rerank failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <MagicBentoCard className="space-y-4 p-5">
      <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_12rem_auto]">
        <div>
          <label
            htmlFor="rerank-query"
            className="mb-1.5 block text-xs font-medium"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            Search Query
          </label>
          <input
            id="rerank-query"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="m3-input px-3 py-2 text-xs"
          />
        </div>
        <div>
          <label
            htmlFor="rerank-strategy"
            className="mb-1.5 block text-xs font-medium"
            style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
          >
            Scoring Strategy
          </label>
          <select
            id="rerank-strategy"
            value={strategy}
            onChange={(e) => {
              const v = e.target.value;
              if (v === 'cross_encoder' || v === 'maxsim') setStrategy(v);
              else setStrategy('auto');
            }}
            className="m3-input px-3 py-2 text-xs"
          >
            <option value="auto">Auto</option>
            <option value="cross_encoder">Cross-Encoder</option>
            <option value="maxsim">ColBERT MaxSim</option>
          </select>
        </div>
        <div className="flex items-end">
          <Magnet strength={0.14}>
            <Button variant="primary" onClick={handleRerank} disabled={loading}>
              {loading ? <M3CircularProgress /> : <TrophyIcon className="h-4 w-4" />}
              <span>{loading ? 'Scoring...' : 'Run /v1/rerank'}</span>
            </Button>
          </Magnet>
        </div>
      </div>

      <div>
        <label
          htmlFor="rerank-docs"
          className="mb-1.5 block text-xs font-medium"
          style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
        >
          Candidate Documents (one per line)
        </label>
        <textarea
          id="rerank-docs"
          rows={4}
          value={docsText}
          onChange={(e) => setDocsText(e.target.value)}
          className="m3-input p-3 font-mono text-xs"
        />
      </div>

      {meta && <Badge tone="info">{meta}</Badge>}

      {results.length > 0 ? (
        <ul className="space-y-2.5">
          {results.map((r, rank) => (
            <li
              key={r.index}
              style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
              className="rounded-xl p-3.5"
            >
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="flex items-center gap-2 font-semibold">
                  <Badge tone={rank === 0 ? 'ok' : 'neutral'} className="chamfer-corner-sm">Rank #{rank + 1}</Badge>
                  <span className="font-mono" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    (doc[{r.index}])
                  </span>
                </span>
                <span className="font-mono tabular-nums" style={{ color: 'var(--md-sys-color-primary)' }}>
                  score {r.relevance_score.toFixed(4)}
                </span>
              </div>
              <M3LinearProgress
                value={Math.max(0, Math.min(1, r.relevance_score))}
                className="my-2"
              />
              <p className="text-xs" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                {r.text}
              </p>
            </li>
          ))}
        </ul>
      ) : (
        <EmptyState
          icon={TrophyIcon}
          title="No Documents Scored Yet"
          description="Enter a search query and candidate lines above, then run Cross-Encoder or ColBERT MaxSim reranking."
        />
      )}
    </MagicBentoCard>
  );
}

interface ChatTurn {
  readonly role: 'user' | 'assistant';
  readonly content: string;
}

function ChatWorkspace() {
  const { activeModel, loadedModels, apiKey, refreshAll, notify } = useStudio();
  const activeMeta = loadedModels.find((m) => m.id === activeModel);
  const supportsChat = activeMeta?.supports_chat ?? false;

  const [systemPrompt, setSystemPrompt] = useState('You are a concise technical assistant.');
  const [prompt, setPrompt] = useState('Explain zero-CUDA WGSL shaders in two sentences.');
  const [turns, setTurns] = useState<readonly ChatTurn[]>([]);
  const [maxTokens, setMaxTokens] = useState(96);
  const [temperature, setTemperature] = useState(0);
  const [streamSse, setStreamSse] = useState(true);
  const [jsonMode, setJsonMode] = useState(false);
  const [generating, setGenerating] = useState(false);

  const handleSend = async (e: FormEvent) => {
    e.preventDefault();
    const text = prompt.trim();
    if (!text || generating) return;

    const historyMessages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      ...(systemPrompt.trim() ? [{ role: 'system' as const, content: systemPrompt.trim() }] : []),
      ...turns.map((t) => ({ role: t.role, content: t.content })),
      { role: 'user' as const, content: text },
    ];

    setPrompt('');
    setTurns((prev) => [...prev, { role: 'user', content: text }, { role: 'assistant', content: '' }]);
    setGenerating(true);

    try {
      await streamChatCompletion(
        {
          model: activeModel || undefined,
          messages: historyMessages,
          max_tokens: maxTokens,
          temperature,
          stream: streamSse,
          response_format: jsonMode ? { type: 'json_object' } : undefined,
        },
        {
          apiKey: apiKey || undefined,
          onToken: (delta) => {
            setTurns((prev) => {
              const last = prev[prev.length - 1];
              if (!last || last.role !== 'assistant') return prev;
              return [...prev.slice(0, -1), { role: 'assistant', content: last.content + delta }];
            });
          },
        },
      );
      await refreshAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Chat completion error';
      notify('err', msg);
      setTurns((prev) => {
        const last = prev[prev.length - 1];
        if (!last || last.role !== 'assistant' || last.content) return prev;
        return [...prev.slice(0, -1), { role: 'assistant', content: `Error: ${msg}` }];
      });
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-4">
      {!supportsChat && (
        <div
          className="flex flex-wrap items-center justify-between gap-2 rounded-2xl px-4 py-3 text-xs"
          style={{
            backgroundColor: 'var(--md-ext-warn-container)',
            color: 'var(--md-ext-on-warn-container)',
          }}
        >
          <span>
            Active model <strong>{activeModel || 'none'}</strong> is an encoder. Fetch and load{' '}
            <code className="font-mono">smollm2</code> or <code className="font-mono">qwen2.5</code>{' '}
            for causal PagedAttention chat.
          </span>
          <Link to="/hub" className="font-semibold underline">
            Open Model Hub
          </Link>
        </div>
      )}

      <MagicBentoCard className="space-y-4 p-5">
        <div className="grid gap-3 sm:grid-cols-4">
          <div className="sm:col-span-2">
            <label
              htmlFor="chat-system"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              System Prompt
            </label>
            <input
              id="chat-system"
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              className="m3-input px-3 py-1.5 text-xs"
            />
          </div>
          <div>
            <label
              htmlFor="chat-max-tokens"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Max Tokens
            </label>
            <input
              id="chat-max-tokens"
              type="number"
              min={8}
              max={1024}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value) || 96)}
              className="m3-input px-3 py-1.5 font-mono text-xs"
            />
          </div>
          <div>
            <label
              htmlFor="chat-temp"
              className="mb-1.5 block text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Temperature
            </label>
            <input
              id="chat-temp"
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value) || 0)}
              className="m3-input px-3 py-1.5 font-mono text-xs"
            />
          </div>
        </div>

        <div className="flex flex-wrap gap-6">
          <M3Switch checked={streamSse} onChange={setStreamSse} label="Stream SSE tokens" />
          <M3Switch checked={jsonMode} onChange={setJsonMode} label="Enforce JSON Schema FSM" />
        </div>

        <div
          className="min-h-48 max-h-96 space-y-3 overflow-y-auto rounded-2xl p-4"
          style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
        >
          {turns.length === 0 ? (
            <div
              className="flex h-36 flex-col items-center justify-center text-center text-xs"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              <ChatIcon className="mb-2 h-5 w-5" />
              <span>Send a message to start a PagedAttention causal completion.</span>
            </div>
          ) : (
            turns.map((turn, idx) => (
              <div
                key={idx}
                style={
                  turn.role === 'user'
                    ? {
                        backgroundColor: 'var(--md-sys-color-primary-container)',
                        color: 'var(--md-sys-color-on-primary-container)',
                      }
                    : {
                        backgroundColor: 'var(--md-sys-color-surface-container-high)',
                        color: 'var(--md-sys-color-on-surface)',
                      }
                }
                className={
                  turn.role === 'user'
                    ? 'ml-8 rounded-2xl rounded-tr-xs px-4 py-3 text-xs leading-relaxed'
                    : 'mr-8 rounded-2xl rounded-tl-xs px-4 py-3 text-xs leading-relaxed'
                }
              >
                <div className="mb-1 font-mono text-[10px] uppercase opacity-75">{turn.role}</div>
                <div className="whitespace-pre-wrap">{turn.content || '...'}</div>
              </div>
            ))
          )}
        </div>

        <form onSubmit={handleSend} className="flex gap-2">
          <label htmlFor="chat-prompt-input" className="visually-hidden">
            Prompt message
          </label>
          <input
            id="chat-prompt-input"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Ask anything..."
            className="m3-input flex-1 rounded-full px-4 py-2 text-xs"
          />
          <Magnet strength={0.14}>
            <Button type="submit" variant="primary" disabled={generating || !prompt.trim()}>
              <SendIcon className="h-3.5 w-3.5" />
              <span>{generating ? 'Generating...' : 'Send'}</span>
            </Button>
          </Magnet>
        </form>
      </MagicBentoCard>
    </div>
  );
}

export function PlaygroundPage() {
  return (
    <div>
      <PageHeader
        eyebrow="Interactive Lab"
        title="Inference Playground"
        description="Execute batch embeddings, Cross-Encoder or ColBERT MaxSim reranking, and causal SSE completions."
      />

      <nav aria-label="Playground modes" className="mb-5 flex flex-wrap gap-2">
        {[
          { to: '/playground/embeddings', label: 'Embeddings & Similarity' },
          { to: '/playground/rerank', label: 'Reranker (Cross / MaxSim)' },
          { to: '/playground/chat', label: 'Causal Chat (SSE)' },
        ].map((tab) => (
          <NavLink
            key={tab.to}
            to={tab.to}
            style={({ isActive }) =>
              isActive
                ? {
                    backgroundColor:
                      'color-mix(in srgb, var(--md-sys-color-primary-container) 78%, transparent)',
                    color: 'var(--md-sys-color-on-primary-container)',
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 55%, transparent)',
                  }
                : {
                    backgroundColor:
                      'color-mix(in srgb, var(--md-sys-color-surface-container-low) 80%, transparent)',
                    color: 'var(--md-sys-color-on-surface-variant)',
                    borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
                  }
            }
            className="m3-interactive chamfer-corner-sm rounded-xl border px-4 py-2 font-mono text-xs font-semibold uppercase transition-colors"
          >
            <md-ripple />
            {tab.label}
          </NavLink>
        ))}
      </nav>

      <Routes>
        <Route index element={<Navigate to="embeddings" replace />} />
        <Route path="embeddings" element={<EmbeddingsWorkspace />} />
        <Route path="rerank" element={<RerankWorkspace />} />
        <Route path="chat" element={<ChatWorkspace />} />
      </Routes>
    </div>
  );
}
