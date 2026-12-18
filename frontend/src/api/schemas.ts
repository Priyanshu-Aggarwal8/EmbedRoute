import { z } from 'zod';

export const PrecisionSchema = z.enum(['f32', 'f16', 'f16_hw', 'i8', 'i4']);
export type PrecisionChoice = z.infer<typeof PrecisionSchema>;

export const HealthResponseSchema = z.object({
  status: z.string(),
  backend: z.string(),
  arch: z.string(),
  precision: z.string(),
  adapter: z.string(),
  model: z.string(),
});
export type HealthResponse = z.infer<typeof HealthResponseSchema>;

export const DiscoveredModelSchema = z.object({
  name: z.string(),
  model_path: z.string(),
  format: z.string(),
  kind: z.enum(['text', 'vision']).optional().default('text'),
  arch: z.string().optional().default('bert'),
  size_mb: z.number(),
});
export type DiscoveredModel = z.infer<typeof DiscoveredModelSchema>;

export const PresetKindSchema = z.enum(['embed', 'rerank', 'chat', 'vision']);
export type PresetKind = z.infer<typeof PresetKindSchema>;

export const PresetCatalogEntrySchema = z.object({
  id: z.string(),
  repo_id: z.string(),
  kind: PresetKindSchema,
  arch: z.string(),
  approx_mb: z.number(),
  downloaded: z.boolean(),
  model_path: z.string().nullable().optional(),
});
export type PresetCatalogEntry = z.infer<typeof PresetCatalogEntrySchema>;

export const LoadedModelSchema = z.object({
  id: z.string(),
  arch: z.string(),
  precision: z.string(),
  dim: z.number(),
  is_default: z.boolean(),
  supports_chat: z.boolean().optional().default(false),
});
export type LoadedModel = z.infer<typeof LoadedModelSchema>;

export const StudioCatalogResponseSchema = z.object({
  models_on_disk: z.array(DiscoveredModelSchema),
  presets: z.array(PresetCatalogEntrySchema).optional().default([]),
  loaded_models: z.array(LoadedModelSchema),
  routes_path: z.string().nullable().optional(),
});
export type StudioCatalogResponse = z.infer<typeof StudioCatalogResponseSchema>;

export const DownloadStatusSchema = z.enum([
  'queued',
  'downloading',
  'completed',
  'failed',
  'cancelled',
]);

export const HfDownloadJobSchema = z.object({
  job_id: z.string(),
  repo_id: z.string(),
  preset_id: z.string().nullable().optional(),
  kind: z.string(),
  dest_dir: z.string(),
  model_path: z.string(),
  status: DownloadStatusSchema,
  current_file: z.string(),
  files_done: z.number(),
  files_total: z.number(),
  bytes_downloaded: z.number(),
  total_bytes: z.number().nullable().optional(),
  error: z.string().nullable().optional(),
  started_ms: z.number(),
  updated_ms: z.number(),
});
export type HfDownloadJob = z.infer<typeof HfDownloadJobSchema>;

export const StudioDownloadsResponseSchema = z.object({
  downloads: z.array(HfDownloadJobSchema),
});

export const StartDownloadResponseSchema = z.object({
  job: HfDownloadJobSchema,
  already_active: z.boolean(),
});

export const TaskEventSchema = z.object({
  seq: z.number(),
  timestamp_ms: z.number(),
  kind: z.string(),
  model: z.string(),
  precision: z.string(),
  status: z.number(),
  latency_ms: z.number(),
  summary: z.string(),
});
export type TaskEvent = z.infer<typeof TaskEventSchema>;

export const StudioTasksResponseSchema = z.object({
  tasks: z.array(TaskEventSchema),
});

export const LoadModelResponseSchema = z.object({
  status: z.string(),
  id: z.string(),
  arch: z.string(),
  precision: z.string(),
  dim: z.number(),
  models: z.array(z.string()),
});
export type LoadModelResponse = z.infer<typeof LoadModelResponseSchema>;

export const VerifyParityResponseSchema = z.object({
  passed: z.boolean(),
  arch: z.string(),
  precision: z.string(),
  dim: z.number(),
  backend: z.string(),
  adapter: z.string(),
  cosine_similarity: z.number(),
  max_abs_diff: z.number(),
  min_required_cos: z.number(),
  latency_ms: z.number(),
});
export type VerifyParityResponse = z.infer<typeof VerifyParityResponseSchema>;

export const EmbeddingValueSchema = z.union([z.array(z.number()), z.string()]);

export const EmbeddingsResponseSchema = z.object({
  object: z.string(),
  model: z.string(),
  data: z.array(
    z.object({
      object: z.string(),
      index: z.number(),
      embedding: EmbeddingValueSchema,
    }),
  ),
  usage: z.object({
    prompt_tokens: z.number(),
    total_tokens: z.number(),
  }),
});
export type EmbeddingsResponse = z.infer<typeof EmbeddingsResponseSchema>;

export const RerankResponseSchema = z.object({
  model: z.string(),
  results: z.array(
    z.object({
      index: z.number(),
      relevance_score: z.number(),
      document: z.object({ text: z.string() }).nullable().optional(),
    }),
  ),
  usage: z.object({
    prompt_tokens: z.number(),
    total_tokens: z.number(),
  }),
});
export type RerankResponse = z.infer<typeof RerankResponseSchema>;

export const RouteCandidateSchema = z.object({
  route: z.string(),
  score: z.number(),
});

export const RouteDecisionSchema = z.object({
  matched: z.boolean(),
  route: z.string(),
  score: z.number(),
  cache_hit: z.boolean(),
  latency_ms: z.number(),
  top_k: z.array(RouteCandidateSchema).optional().default([]),
});
export type RouteDecision = z.infer<typeof RouteDecisionSchema>;

export const ReloadRoutesResponseSchema = z.object({
  status: z.string(),
  utterances: z.number(),
  gpu_scorer: z.boolean(),
});

export const BenchmarkRowSchema = z.object({
  model: z.string(),
  adapter: z.string(),
  backend: z.string(),
  precision: z.string(),
  batch_size: z.number(),
  iters: z.number(),
  p50_ms: z.number(),
  p95_ms: z.number(),
  vec_per_sec: z.number(),
  speedup_vs_cpu: z.number().nullable().optional(),
  cosine_similarity: z.number().nullable().optional(),
});
export type BenchmarkRow = z.infer<typeof BenchmarkRowSchema>;

export const BenchmarkReportSchema = z.object({
  model: z.string(),
  dim: z.number(),
  adapter: z.string(),
  rows: z.array(BenchmarkRowSchema),
  markdown: z.string(),
});
export type BenchmarkReport = z.infer<typeof BenchmarkReportSchema>;

export const VisionModelInfoSchema = z.object({
  id: z.string(),
  arch: z.string(),
  precision: z.string(),
  image_size: z.number(),
  patch_size: z.number(),
  num_channels: z.number(),
  output_dim: z.number(),
});
export type VisionModelInfo = z.infer<typeof VisionModelInfoSchema>;

export const VisionModelsResponseSchema = z.object({
  object: z.string(),
  data: z.array(VisionModelInfoSchema),
});

export const LoadVisionResponseSchema = z.object({
  status: z.string(),
  id: z.string(),
  arch: z.string(),
  precision: z.string(),
  image_size: z.number(),
  patch_size: z.number(),
  output_dim: z.number(),
});

export const ChatCompletionsResponseSchema = z.object({
  id: z.string(),
  object: z.string(),
  model: z.string(),
  choices: z.array(
    z.object({
      index: z.number(),
      message: z.object({ role: z.string(), content: z.string() }),
      finish_reason: z.string(),
    }),
  ),
  usage: z.object({
    prompt_tokens: z.number(),
    completion_tokens: z.number(),
    total_tokens: z.number(),
  }),
});

export const RouteManifestEntrySchema = z.object({
  name: z.string(),
  utterances: z.array(z.string()),
  threshold: z.number().optional(),
});

export const RouteManifestSchema = z.object({
  fallback_route: z.string().optional(),
  threshold: z.number().optional(),
  routes: z.array(RouteManifestEntrySchema).optional().default([]),
});
export type RouteManifest = z.infer<typeof RouteManifestSchema>;

export const SseChunkSchema = z.object({
  choices: z
    .array(
      z.object({
        delta: z.object({ content: z.string().optional() }).optional(),
      }),
    )
    .optional(),
  error: z.string().optional(),
});

export interface PrometheusMetrics {
  routerRequestsTotal: number;
  cacheHitRatio: number;
  batchesTotal: number;
  vectorsTotal: number;
  modelsLoaded: number;
  visionModelsLoaded: number;
  raw: string;
}

export function parsePrometheusMetrics(text: string): PrometheusMetrics {
  const readMetric = (name: string): number => {
    const match = text.match(new RegExp(`^${name}\\s+([0-9.eE+-]+)$`, 'm'));
    const val = match?.[1];
    return val ? Number(val) : 0;
  };
  return {
    routerRequestsTotal: readMetric('embedroute_router_requests_total'),
    cacheHitRatio: readMetric('embedroute_router_cache_hit_ratio'),
    batchesTotal: readMetric('embedroute_batches_total'),
    vectorsTotal: readMetric('embedroute_vectors_total'),
    modelsLoaded: readMetric('embedroute_models_loaded'),
    visionModelsLoaded: readMetric('embedroute_vision_models_loaded'),
    raw: text,
  };
}
