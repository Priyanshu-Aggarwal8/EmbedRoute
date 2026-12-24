import { z } from 'zod';
import {
  BenchmarkReportSchema,
  type BenchmarkReport,
  ChatCompletionsResponseSchema,
  EmbeddingsResponseSchema,
  type EmbeddingsResponse,
  GatewayUpstreamsResponseSchema,
  type GatewayUpstreamsResponse,
  GpuStatusResponseSchema,
  type GpuStatusResponse,
  HaStatusSchema,
  type HaStatus,
  HealthResponseSchema,
  type HealthResponse,
  type HfDownloadJob,
  HfDownloadJobSchema,
  LoadModelResponseSchema,
  type LoadModelResponse,
  LoadVisionResponseSchema,
  MutationOutcomeSchema,
  type MutationOutcome,
  type PrecisionChoice,
  type PrometheusMetrics,
  parsePrometheusMetrics,
  RerankResponseSchema,
  type RerankResponse,
  ReloadRoutesResponseSchema,
  RetrievalBenchmarkReportSchema,
  type RetrievalBenchmarkReport,
  type RetrievalRerankStrategy,
  RouteDecisionSchema,
  type RouteDecision,
  RouteStateSummarySchema,
  type RouteStateSummary,
  SseChunkSchema,
  StartDownloadResponseSchema,
  StudioCatalogResponseSchema,
  type StudioCatalogResponse,
  StudioDownloadsResponseSchema,
  StudioTasksResponseSchema,
  type TaskEvent,
  VerifyParityResponseSchema,
  type VerifyParityResponse,
  VisionModelsResponseSchema,
  type VisionModelInfo,
} from './schemas';

const ErrorResponseSchema = z.object({ error: z.string() });

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(
  url: string,
  schema: z.ZodType<T>,
  options: {
    method?: 'GET' | 'POST' | 'DELETE';
    body?: unknown;
    apiKey?: string;
    signal?: AbortSignal;
  } = {},
): Promise<{ data: T; latencyMs: number }> {
  const headers: Record<string, string> = {};
  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }
  if (options.apiKey) {
    headers['Authorization'] = `Bearer ${options.apiKey}`;
  }

  const t0 = performance.now();
  const res = await fetch(url, {
    method: options.method ?? 'GET',
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    signal: options.signal,
  });
  const text = await res.text();
  const latencyMs = performance.now() - t0;

  let parsedRaw: unknown = text;
  try {
    parsedRaw = JSON.parse(text);
  } catch {
    // plain text fallback
  }

  if (!res.ok) {
    const errParsed = ErrorResponseSchema.safeParse(parsedRaw);
    const msg = errParsed.success
      ? errParsed.data.error
      : `${res.status} ${res.statusText || 'Request failed'}`;
    throw new ApiError(res.status, msg);
  }

  return { data: schema.parse(parsedRaw), latencyMs };
}

export async function fetchHealth(apiKey?: string): Promise<HealthResponse> {
  const { data } = await requestJson('/healthz', HealthResponseSchema, { apiKey });
  return data;
}

export async function fetchStudioCatalog(apiKey?: string): Promise<StudioCatalogResponse> {
  const { data } = await requestJson('/v1/studio/catalog', StudioCatalogResponseSchema, { apiKey });
  return data;
}

export async function fetchDownloads(apiKey?: string): Promise<HfDownloadJob[]> {
  const { data } = await requestJson('/v1/studio/downloads', StudioDownloadsResponseSchema, {
    apiKey,
  });
  return data.downloads;
}

export async function startDownload(
  repo: string,
  apiKey?: string,
): Promise<{ job: HfDownloadJob; already_active: boolean }> {
  const { data } = await requestJson('/v1/studio/downloads', StartDownloadResponseSchema, {
    method: 'POST',
    body: { repo },
    apiKey,
  });
  return data;
}

export async function cancelDownload(jobId: string, apiKey?: string): Promise<HfDownloadJob> {
  const { data } = await requestJson(
    `/v1/studio/downloads/${encodeURIComponent(jobId)}`,
    z.object({ job: HfDownloadJobSchema }),
    { method: 'DELETE', apiKey },
  );
  return data.job;
}

export async function fetchTasks(apiKey?: string): Promise<TaskEvent[]> {
  const { data } = await requestJson('/v1/studio/tasks', StudioTasksResponseSchema, { apiKey });
  return data.tasks;
}

export async function fetchMetrics(): Promise<PrometheusMetrics> {
  const res = await fetch('/metrics');
  const txt = await res.text();
  return parsePrometheusMetrics(txt);
}

export async function loadModel(
  payload: {
    id: string;
    model_path: string;
    precision: PrecisionChoice;
    max_seq_len: number;
  },
  apiKey?: string,
): Promise<{ data: LoadModelResponse; latencyMs: number }> {
  return requestJson('/v1/models/load', LoadModelResponseSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function unloadModel(id: string, apiKey?: string): Promise<void> {
  await requestJson(`/v1/models/${encodeURIComponent(id)}`, z.unknown(), {
    method: 'DELETE',
    apiKey,
  });
}

export async function verifyParity(
  payload: {
    model_path: string;
    precision: PrecisionChoice;
    max_seq_len: number;
    prompt?: string;
  },
  apiKey?: string,
): Promise<{ data: VerifyParityResponse; latencyMs: number }> {
  return requestJson('/v1/studio/verify', VerifyParityResponseSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function createEmbeddings(
  payload: {
    model?: string;
    input: string[];
    dimensions?: number;
    encoding_format?: 'float' | 'base64';
  },
  apiKey?: string,
): Promise<{ data: EmbeddingsResponse; latencyMs: number }> {
  return requestJson('/v1/embeddings', EmbeddingsResponseSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function rerankDocuments(
  payload: {
    model?: string;
    query: string;
    documents: string[];
    top_n?: number;
    return_documents?: boolean;
    strategy?: 'auto' | 'cross_encoder' | 'maxsim';
  },
  apiKey?: string,
): Promise<{ data: RerankResponse; latencyMs: number }> {
  return requestJson('/v1/rerank', RerankResponseSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function routeQuery(
  payload: { input: string; top_k?: number },
  apiKey?: string,
): Promise<{ data: RouteDecision; latencyMs: number }> {
  return requestJson('/v1/route', RouteDecisionSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function fetchRoutesManifest(apiKey?: string): Promise<unknown> {
  const { data } = await requestJson('/v1/studio/routes', z.unknown(), { apiKey });
  return data;
}

export async function reloadRoutesManifest(
  manifest: unknown,
  apiKey?: string,
): Promise<{ status: string; utterances: number; gpu_scorer: boolean }> {
  const { data } = await requestJson('/v1/routes/reload', ReloadRoutesResponseSchema, {
    method: 'POST',
    body: manifest,
    apiKey,
  });
  return data;
}

export type RouteMutationPayload =
  | {
      op: 'upsert';
      generation: number;
      route: { name: string; utterances: string[]; threshold: number };
    }
  | {
      op: 'delete';
      generation: number;
      name: string;
    };

export async function fetchRouteState(apiKey?: string): Promise<RouteStateSummary> {
  const { data } = await requestJson('/v1/routes/state', RouteStateSummarySchema, { apiKey });
  return data;
}

export async function mutateRoute(
  mutation: RouteMutationPayload,
  apiKey?: string,
): Promise<{ data: MutationOutcome; latencyMs: number }> {
  return requestJson('/v1/routes/mutate', MutationOutcomeSchema, {
    method: 'POST',
    body: mutation,
    apiKey,
  });
}

export async function fetchGpuStatus(apiKey?: string): Promise<GpuStatusResponse> {
  const { data } = await requestJson('/v1/studio/gpu-status', GpuStatusResponseSchema, { apiKey });
  return data;
}

export async function fetchGatewayUpstreams(
  apiKey?: string,
): Promise<GatewayUpstreamsResponse> {
  const { data } = await requestJson(
    '/v1/gateway/upstreams',
    GatewayUpstreamsResponseSchema,
    { apiKey },
  );
  return data;
}

export async function fetchHaStatus(apiKey?: string): Promise<HaStatus> {
  const { data } = await requestJson('/v1/ha/status', HaStatusSchema, { apiKey });
  return data;
}

export async function runBenchmarkMatrix(
  payload: {
    model_path: string;
    precisions: PrecisionChoice[];
    batch_sizes: number[];
    iters: number;
    max_seq_len: number;
    include_cpu: boolean;
    adapter?: string;
  },
  apiKey?: string,
): Promise<{ data: BenchmarkReport; latencyMs: number }> {
  return requestJson('/v1/studio/bench', BenchmarkReportSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function runRetrievalBenchmark(
  payload: {
    model_path: string;
    precisions: PrecisionChoice[];
    iters: number;
    max_seq_len: number;
    include_cpu: boolean;
    adapter?: string;
    rerank?: RetrievalRerankStrategy;
    rerank_top_k?: number;
  },
  apiKey?: string,
): Promise<{ data: RetrievalBenchmarkReport; latencyMs: number }> {
  return requestJson('/v1/studio/bench-retrieval', RetrievalBenchmarkReportSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function fetchVisionModels(apiKey?: string): Promise<VisionModelInfo[]> {
  const { data } = await requestJson('/v1/vision/models', VisionModelsResponseSchema, { apiKey });
  return data.data;
}

export async function loadVisionModel(
  payload: { id: string; model_path: string; precision: PrecisionChoice },
  apiKey?: string,
): Promise<z.infer<typeof LoadVisionResponseSchema>> {
  const { data } = await requestJson('/v1/vision/load', LoadVisionResponseSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
  return data;
}

export async function createImageEmbedding(
  payload: { model?: string; pixels: number[] },
  apiKey?: string,
): Promise<{ data: EmbeddingsResponse; latencyMs: number }> {
  return requestJson('/v1/embeddings/image', EmbeddingsResponseSchema, {
    method: 'POST',
    body: payload,
    apiKey,
  });
}

export async function streamChatCompletion(
  payload: {
    model?: string;
    messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>;
    temperature?: number;
    max_tokens?: number;
    stream: boolean;
    response_format?: { type: 'json_object' };
  },
  options: {
    apiKey?: string;
    onToken: (delta: string) => void;
    signal?: AbortSignal;
  },
): Promise<{ content: string; latencyMs: number }> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (options.apiKey) headers['Authorization'] = `Bearer ${options.apiKey}`;

  const t0 = performance.now();
  const res = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers,
    body: JSON.stringify(payload),
    signal: options.signal,
  });

  if (!res.ok) {
    const raw = await res.text();
    let msg = `${res.status} ${res.statusText}`;
    try {
      const parsed = ErrorResponseSchema.safeParse(JSON.parse(raw));
      if (parsed.success) msg = parsed.data.error;
    } catch {
      // ignore
    }
    throw new ApiError(res.status, msg);
  }

  if (!payload.stream) {
    const json = ChatCompletionsResponseSchema.parse(await res.json());
    const content = json.choices[0]?.message.content ?? '';
    options.onToken(content);
    return { content, latencyMs: performance.now() - t0 };
  }

  const reader = res.body?.getReader();
  if (!reader) throw new ApiError(500, 'Streaming body unavailable');

  const decoder = new TextDecoder();
  let buffer = '';
  let full = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      const body = line.slice(6).trim();
      if (!body || body === '[DONE]') continue;
      try {
        const chunk = SseChunkSchema.parse(JSON.parse(body));
        if (chunk.error) throw new ApiError(500, chunk.error);
        const delta = chunk.choices?.[0]?.delta?.content ?? '';
        if (delta) {
          full += delta;
          options.onToken(delta);
        }
      } catch (e) {
        if (e instanceof ApiError) throw e;
      }
    }
  }

  return { content: full, latencyMs: performance.now() - t0 };
}
