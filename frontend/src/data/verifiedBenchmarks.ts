export type VerifiedDeviceId = 'rtx4050' | 'intel_igpu' | 'mx450';
export type BackendKey = 'vulkan' | 'dx12';

export interface MatrixPoint {
  readonly precision: string;
  readonly batchSize: 1 | 8 | 32;
  readonly p50Ms: number;
  readonly p95Ms: number;
  readonly vecPerSec: number;
  readonly speedupVsCpu: number;
  readonly cosine: number;
  readonly note?: string;
}

export interface WarmedSinglePoint {
  readonly precision: string;
  readonly verifyCosine: number;
  readonly maxAbsDiff: string;
  readonly routeAccuracy?: string;
  readonly warmedP50Ms?: number;
  readonly warmedP95Ms?: number;
  readonly vecPerSec?: number;
}

export interface RetrievalPoint {
  readonly backend: 'cpu' | 'gpu';
  readonly precision: string;
  readonly mode: 'dense' | 'ivf(c=4,p=2)' | 'hybrid(a=0.35)';
  readonly recall1: number;
  readonly recall5: number;
  readonly recall10: number;
  readonly ndcg10: number;
  readonly mrr: number;
  readonly p50Ms: number;
  readonly p95Ms: number;
  readonly qps: number;
  readonly weightsMb: number | null;
  readonly indexKb: number;
}

export interface KernelPoint {
  readonly id: string;
  readonly label: string;
  readonly shortLabel: string;
  readonly unit: 'ms' | 'us';
  readonly cpu: number | null;
  readonly gpu: number | null;
  readonly speedup: number | null;
  readonly note?: string;
}

export interface VerifiedDeviceProfile {
  readonly id: VerifiedDeviceId;
  readonly shortName: string;
  readonly fullName: string;
  readonly gpuClass: string;
  readonly vramLabel: string;
  readonly driver: string;
  readonly cpuRef: string;
  readonly colorVar: string;
  readonly supportsBackends: readonly BackendKey[];
  readonly f16SupportNote: string;
  readonly matrix: Partial<Record<BackendKey, readonly MatrixPoint[]>>;
  readonly warmedSingle: readonly WarmedSinglePoint[];
  readonly retrieval: readonly RetrievalPoint[];
  readonly kernels: readonly KernelPoint[];
  readonly takeaways: readonly string[];
}

export const BENCHMARK_META = {
  commit: '71bcbc8',
  t4Commit: '3193d75',
  release: 'v7.0.0',
  model: 'BAAI/bge-small-en-v1.5',
  dim: 384,
  cpu: 'Intel(R) Core(TM) 5 210H (8C / 12T)',
  toolchain: 'cargo 1.100.1 (x86_64-pc-windows-gnu)',
} as const;

export interface HeadToHeadT4Row {
  readonly id: string;
  readonly backend: string;
  readonly runtime: string;
  readonly isEmbedRoute: boolean;
  readonly coldStartS: number;
  readonly coldStartNote?: string;
  readonly reqPerSec: number;
  readonly vecPerSec: number;
  readonly p50Ms: number;
  readonly p95Ms: number;
  readonly p99Ms: number;
}

export const HEAD_TO_HEAD_T4_META = {
  gpu: 'NVIDIA Tesla T4 (15,360 MiB)',
  driver: '580.82.07 · Vulkan 1.4.312',
  workload: 'BAAI/bge-small-en-v1.5 · batch_size=8 · requests=120 · concurrency=8',
  commit: '3193d75',
} as const;

export const HEAD_TO_HEAD_T4: readonly HeadToHeadT4Row[] = [
  { id: 'er-f16_hw', backend: 'EmbedRoute', runtime: 'Vulkan f16_hw (zero CUDA)', isEmbedRoute: true, coldStartS: 1.05, reqPerSec: 149.9, vecPerSec: 1199.2, p50Ms: 46.66, p95Ms: 77.27, p99Ms: 87.19 },
  { id: 'er-i8', backend: 'EmbedRoute', runtime: 'Vulkan i8_packed (zero CUDA)', isEmbedRoute: true, coldStartS: 1.04, reqPerSec: 133.4, vecPerSec: 1067.0, p50Ms: 53.73, p95Ms: 80.07, p99Ms: 115.59 },
  { id: 'er-f32', backend: 'EmbedRoute', runtime: 'Vulkan f32 (zero CUDA)', isEmbedRoute: true, coldStartS: 1.04, reqPerSec: 126.9, vecPerSec: 1015.6, p50Ms: 55.98, p95Ms: 91.61, p99Ms: 105.49 },
  { id: 'er-i4', backend: 'EmbedRoute', runtime: 'Vulkan i4_packed (zero CUDA)', isEmbedRoute: true, coldStartS: 1.04, reqPerSec: 126.5, vecPerSec: 1011.6, p50Ms: 55.99, p95Ms: 102.9, p99Ms: 138.9 },
  { id: 'vllm', backend: 'vLLM', runtime: 'CUDA (--runner pooling fp16)', isEmbedRoute: false, coldStartS: 89.62, reqPerSec: 107.7, vecPerSec: 861.6, p50Ms: 71.63, p95Ms: 99.01, p99Ms: 105.45 },
  { id: 'infinity', backend: 'Infinity', runtime: 'CUDA/PyTorch (v2 --url-prefix /v1)', isEmbedRoute: false, coldStartS: 15.22, coldStartNote: '34.05s uncached', reqPerSec: 57.7, vecPerSec: 461.9, p50Ms: 128.14, p95Ms: 176.31, p99Ms: 193.55 },
];

export interface SciFact500Row {
  readonly precision: string;
  readonly weightsMb: number;
  readonly denseR10: number;
  readonly denseNdcg10: number;
  readonly hybridR10: number;
  readonly hybridNdcg10: number;
}

export const SCIFACT_500X50_PARITY: readonly SciFact500Row[] = [
  { precision: 'f32', weightsMb: 126.46, denseR10: 0.87, denseNdcg10: 0.843, hybridR10: 0.95, hybridNdcg10: 0.852 },
  { precision: 'f16_packed', weightsMb: 85.96, denseR10: 0.87, denseNdcg10: 0.843, hybridR10: 0.95, hybridNdcg10: 0.852 },
  { precision: 'i8_packed', weightsMb: 65.71, denseR10: 0.89, denseNdcg10: 0.85, hybridR10: 0.95, hybridNdcg10: 0.852 },
  { precision: 'i4_packed', weightsMb: 55.59, denseR10: 0.89, denseNdcg10: 0.841, hybridR10: 0.95, hybridNdcg10: 0.859 },
];

export const VERIFIED_DEVICES: readonly VerifiedDeviceProfile[] = [
  {
    id: 'rtx4050',
    shortName: 'RTX 4050',
    fullName: 'NVIDIA GeForce RTX 4050 Laptop GPU',
    gpuClass: 'DiscreteGpu',
    vramLabel: '6141 MiB VRAM',
    driver: '616.64',
    cpuRef: 'Intel Core 5 210H (8C / 12T)',
    colorVar: 'var(--md-sys-color-primary)',
    supportsBackends: ['vulkan', 'dx12'],
    f16SupportNote: 'Vulkan reports supports_shader_f16=true; DX12 falls back from f16_hw to f16_packed.',
    matrix: {
      vulkan: [
        { precision: 'cpu_f32', batchSize: 1, p50Ms: 106.46, p95Ms: 114.85, vecPerSec: 9.5, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 8, p50Ms: 673.11, p95Ms: 698.93, vecPerSec: 11.9, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 32, p50Ms: 2670.98, p95Ms: 2721.53, vecPerSec: 12.1, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'f32', batchSize: 1, p50Ms: 14.25, p95Ms: 15.49, vecPerSec: 71.5, speedupVsCpu: 7.47, cosine: 1.0 },
        { precision: 'f32', batchSize: 8, p50Ms: 13.75, p95Ms: 17.13, vecPerSec: 558.3, speedupVsCpu: 48.95, cosine: 1.0 },
        { precision: 'f32', batchSize: 32, p50Ms: 18.88, p95Ms: 20.2, vecPerSec: 1689.4, speedupVsCpu: 141.48, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 1, p50Ms: 12.23, p95Ms: 13.02, vecPerSec: 82.7, speedupVsCpu: 8.71, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 8, p50Ms: 13.06, p95Ms: 13.93, vecPerSec: 603.9, speedupVsCpu: 51.54, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 32, p50Ms: 19.45, p95Ms: 20.25, vecPerSec: 1658.4, speedupVsCpu: 137.33, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 1, p50Ms: 11.8, p95Ms: 13.8, vecPerSec: 83.6, speedupVsCpu: 9.02, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 8, p50Ms: 13.86, p95Ms: 14.74, vecPerSec: 583.8, speedupVsCpu: 48.57, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 32, p50Ms: 18.47, p95Ms: 19.6, vecPerSec: 1740.8, speedupVsCpu: 144.59, cosine: 1.0 },
        { precision: 'i8_packed', batchSize: 1, p50Ms: 10.92, p95Ms: 12.7, vecPerSec: 90.9, speedupVsCpu: 9.75, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 8, p50Ms: 12.51, p95Ms: 13.3, vecPerSec: 644.0, speedupVsCpu: 53.8, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 32, p50Ms: 18.07, p95Ms: 19.15, vecPerSec: 1779.4, speedupVsCpu: 147.78, cosine: 0.99985 },
        { precision: 'i4_packed', batchSize: 1, p50Ms: 13.06, p95Ms: 14.28, vecPerSec: 78.5, speedupVsCpu: 8.15, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 8, p50Ms: 13.8, p95Ms: 14.44, vecPerSec: 582.0, speedupVsCpu: 48.77, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 32, p50Ms: 22.9, p95Ms: 23.55, vecPerSec: 1421.6, speedupVsCpu: 116.64, cosine: 0.98096 },
      ],
      dx12: [
        { precision: 'cpu_f32', batchSize: 1, p50Ms: 96.49, p95Ms: 118.11, vecPerSec: 10.1, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 8, p50Ms: 637.19, p95Ms: 645.09, vecPerSec: 12.7, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 32, p50Ms: 2599.24, p95Ms: 2786.72, vecPerSec: 12.1, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'f32', batchSize: 1, p50Ms: 15.65, p95Ms: 17.96, vecPerSec: 65.1, speedupVsCpu: 6.17, cosine: 1.0 },
        { precision: 'f32', batchSize: 8, p50Ms: 15.92, p95Ms: 23.95, vecPerSec: 471.4, speedupVsCpu: 40.02, cosine: 1.0 },
        { precision: 'f32', batchSize: 32, p50Ms: 16.31, p95Ms: 21.89, vecPerSec: 1823.7, speedupVsCpu: 159.32, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 1, p50Ms: 16.59, p95Ms: 19.24, vecPerSec: 62.3, speedupVsCpu: 5.82, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 8, p50Ms: 16.07, p95Ms: 16.4, vecPerSec: 515.0, speedupVsCpu: 39.64, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 32, p50Ms: 17.19, p95Ms: 19.46, vecPerSec: 1942.7, speedupVsCpu: 151.17, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 1, p50Ms: 15.72, p95Ms: 19.24, vecPerSec: 64.4, speedupVsCpu: 6.14, cosine: 1.0, note: 'fallback to f16_packed' },
        { precision: 'f16_hw', batchSize: 8, p50Ms: 15.94, p95Ms: 18.48, vecPerSec: 506.9, speedupVsCpu: 39.97, cosine: 1.0, note: 'fallback to f16_packed' },
        { precision: 'f16_hw', batchSize: 32, p50Ms: 15.98, p95Ms: 17.72, vecPerSec: 2066.3, speedupVsCpu: 162.66, cosine: 1.0, note: 'fallback to f16_packed' },
        { precision: 'i8_packed', batchSize: 1, p50Ms: 16.09, p95Ms: 17.26, vecPerSec: 64.6, speedupVsCpu: 6.0, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 8, p50Ms: 15.64, p95Ms: 20.24, vecPerSec: 512.5, speedupVsCpu: 40.73, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 32, p50Ms: 16.12, p95Ms: 19.02, vecPerSec: 1925.3, speedupVsCpu: 161.19, cosine: 0.99985 },
        { precision: 'i4_packed', batchSize: 1, p50Ms: 16.14, p95Ms: 17.86, vecPerSec: 63.6, speedupVsCpu: 5.98, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 8, p50Ms: 15.57, p95Ms: 18.66, vecPerSec: 515.2, speedupVsCpu: 40.94, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 32, p50Ms: 18.9, p95Ms: 20.34, vecPerSec: 1762.2, speedupVsCpu: 137.56, cosine: 0.98096 },
      ],
    },
    warmedSingle: [
      { precision: 'f32', verifyCosine: 1.0, maxAbsDiff: '1.42e-7' },
      { precision: 'f16_hw', verifyCosine: 1.0, maxAbsDiff: '4.91e-5', routeAccuracy: '100% (9/9, 126.86 ms)', warmedP50Ms: 8.0, warmedP95Ms: 9.51, vecPerSec: 121.9 },
      { precision: 'i8_packed', verifyCosine: 0.99985, maxAbsDiff: '2.63e-3', routeAccuracy: '100% (9/9, 105.81 ms)', warmedP50Ms: 6.92, warmedP95Ms: 9.75, vecPerSec: 132.2 },
      { precision: 'i4_packed', verifyCosine: 0.98264, maxAbsDiff: '3.10e-2', routeAccuracy: '100% (9/9, 114.68 ms)', warmedP50Ms: 8.86, warmedP95Ms: 9.98, vecPerSec: 114.9 },
    ],
    retrieval: [
      { backend: 'cpu', precision: 'cpu_f32', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 73.37, p95Ms: 80.68, qps: 14.4, weightsMb: null, indexKb: 24.0 },
      { backend: 'cpu', precision: 'cpu_f32', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 76.72, p95Ms: 92.44, qps: 13.2, weightsMb: null, indexKb: 30.2 },
      { backend: 'cpu', precision: 'cpu_f32', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 74.79, p95Ms: 92.34, qps: 13.7, weightsMb: null, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f32', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 12.98, p95Ms: 14.64, qps: 76.4, weightsMb: 126.46, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f32', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 11.75, p95Ms: 13.58, qps: 84.9, weightsMb: 126.46, indexKb: 30.2 },
      { backend: 'gpu', precision: 'f32', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 12.1, p95Ms: 13.97, qps: 81.4, weightsMb: 126.46, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_packed', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 10.94, p95Ms: 12.36, qps: 89.9, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_packed', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 11.2, p95Ms: 12.73, qps: 90.6, weightsMb: 85.96, indexKb: 30.2 },
      { backend: 'gpu', precision: 'f16_packed', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 11.17, p95Ms: 12.85, qps: 89.7, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_hw', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 11.14, p95Ms: 12.27, qps: 90.9, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_hw', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 11.74, p95Ms: 13.51, qps: 86.4, weightsMb: 85.96, indexKb: 30.2 },
      { backend: 'gpu', precision: 'f16_hw', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 11.02, p95Ms: 12.52, qps: 91.3, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i8_packed', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 10.53, p95Ms: 12.23, qps: 96.0, weightsMb: 65.71, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i8_packed', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 10.87, p95Ms: 11.97, qps: 94.1, weightsMb: 65.71, indexKb: 30.2 },
      { backend: 'gpu', precision: 'i8_packed', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 10.76, p95Ms: 12.26, qps: 91.8, weightsMb: 65.71, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i4_packed', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.886, mrr: 0.854, p50Ms: 11.08, p95Ms: 12.85, qps: 89.8, weightsMb: 55.59, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i4_packed', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.84, mrr: 0.813, p50Ms: 10.82, p95Ms: 12.56, qps: 92.1, weightsMb: 55.59, indexKb: 30.2 },
      { backend: 'gpu', precision: 'i4_packed', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 10.92, p95Ms: 12.83, qps: 90.5, weightsMb: 55.59, indexKb: 24.0 },
    ],
    kernels: [
      { id: 'matmul_256', label: 'matmul 256x256', shortLabel: 'MM 256', unit: 'ms', cpu: 2.29, gpu: 1.15, speedup: 2.0 },
      { id: 'b384_f32', label: '384d 6L seq64 (F32)', shortLabel: '384d F32', unit: 'ms', cpu: 83.65, gpu: 5.12, speedup: 16.3 },
      { id: 'b384_f16p', label: '384d 6L seq64 (F16Packed)', shortLabel: '384d F16p', unit: 'ms', cpu: 83.65, gpu: 4.85, speedup: 17.3 },
      { id: 'b384_f16a', label: '384d 6L seq64 (F16Auto)', shortLabel: '384d F16a', unit: 'ms', cpu: 83.65, gpu: 4.64, speedup: 18.0 },
      { id: 'b384_batch8', label: '384d 6L batch=8 seq64 (F16Packed)', shortLabel: '384d b8', unit: 'ms', cpu: 673.88, gpu: 10.91, speedup: 61.8 },
      { id: 'b384_varlen', label: '384d 6L skewed varlen (1x128+7x8)', shortLabel: '384d var', unit: 'ms', cpu: null, gpu: 6.56, speedup: null },
      { id: 'b768_f32', label: '768d 6L seq64 (F32)', shortLabel: '768d F32', unit: 'ms', cpu: 494.26, gpu: 8.49, speedup: 58.2 },
      { id: 'b768_f16p', label: '768d 6L seq64 (F16Packed)', shortLabel: '768d F16p', unit: 'ms', cpu: 494.26, gpu: 8.49, speedup: 58.2 },
      { id: 'b768_f16a', label: '768d 6L seq64 (F16Auto)', shortLabel: '768d F16a', unit: 'ms', cpu: 494.26, gpu: 8.25, speedup: 59.9 },
      { id: 'b768_i8', label: '768d 6L seq64 (I8Packed 4x)', shortLabel: '768d I8', unit: 'ms', cpu: 494.26, gpu: 7.87, speedup: 62.8 },
      { id: 'flash_kv', label: 'Shared-KV FlashAttention (seq512, 768d)', shortLabel: 'FlashKV', unit: 'ms', cpu: 126.15, gpu: 12.15, speedup: 10.38 },
      { id: 'cosine_4k', label: 'Utterance Cosine (4096 x 384)', shortLabel: 'Cos 4k', unit: 'us', cpu: 776.71, gpu: 186.35, speedup: 4.17 },
      { id: 'ivf_router', label: 'Router IVF vs flat (4096, k=64, p=4)', shortLabel: 'IVF 4k', unit: 'us', cpu: 765.46, gpu: 112.38, speedup: 6.81, note: 'CPU flat vs CPU IVF' },
    ],
    takeaways: [
      '4.5x–5.3x faster than the MX450 baseline, reaching 1779.4 vec/s (Vulkan i8_packed) and 2066.3 vec/s (DX12 f16_packed) at batch=32.',
      'Vulkan delivers lower single-request latency (6.92 ms warmed bench 50, 10.92 ms batch=1) and native SHADER_F16; DX12 leads batch=32 throughput.',
      'i8_packed cuts bge-small-en-v1.5 GPU weights from 126.46 MB to 65.71 MB while keeping cos=0.99985, 100% route accuracy, and 96.0 q/s retrieval.',
    ],
  },
  {
    id: 'intel_igpu',
    shortName: 'Intel iGPU',
    fullName: 'Intel(R) Graphics',
    gpuClass: 'IntegratedGpu',
    vramLabel: 'Shared System RAM',
    driver: '32.0.101.7076',
    cpuRef: 'Intel Core 5 210H (8C / 12T)',
    colorVar: 'var(--md-ext-success)',
    supportsBackends: ['vulkan', 'dx12'],
    f16SupportNote: 'Pinned via EMBEDROUTE_ADAPTER="intel(r) graphics vulkan|dx12". Vulkan supports SHADER_F16; DX12 falls back to f16_packed.',
    matrix: {
      vulkan: [
        { precision: 'cpu_f32', batchSize: 1, p50Ms: 104.39, p95Ms: 107.07, vecPerSec: 9.7, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 8, p50Ms: 694.27, p95Ms: 721.74, vecPerSec: 11.5, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 32, p50Ms: 1614.08, p95Ms: 2369.93, vecPerSec: 18.1, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'f32', batchSize: 1, p50Ms: 47.08, p95Ms: 52.2, vecPerSec: 21.8, speedupVsCpu: 2.22, cosine: 1.0 },
        { precision: 'f32', batchSize: 8, p50Ms: 101.88, p95Ms: 104.6, vecPerSec: 79.2, speedupVsCpu: 6.81, cosine: 1.0 },
        { precision: 'f32', batchSize: 32, p50Ms: 294.25, p95Ms: 299.75, vecPerSec: 108.6, speedupVsCpu: 5.49, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 1, p50Ms: 46.86, p95Ms: 54.3, vecPerSec: 21.7, speedupVsCpu: 2.23, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 8, p50Ms: 102.97, p95Ms: 110.81, vecPerSec: 78.7, speedupVsCpu: 6.74, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 32, p50Ms: 289.38, p95Ms: 290.29, vecPerSec: 110.7, speedupVsCpu: 5.58, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 1, p50Ms: 43.77, p95Ms: 46.66, vecPerSec: 23.2, speedupVsCpu: 2.39, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 8, p50Ms: 91.0, p95Ms: 99.06, vecPerSec: 88.6, speedupVsCpu: 7.63, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 32, p50Ms: 251.26, p95Ms: 252.43, vecPerSec: 127.5, speedupVsCpu: 6.42, cosine: 1.0 },
        { precision: 'i8_packed', batchSize: 1, p50Ms: 43.14, p95Ms: 49.73, vecPerSec: 23.1, speedupVsCpu: 2.42, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 8, p50Ms: 92.81, p95Ms: 97.97, vecPerSec: 86.6, speedupVsCpu: 7.48, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 32, p50Ms: 276.73, p95Ms: 277.69, vecPerSec: 115.6, speedupVsCpu: 5.83, cosine: 0.99985 },
        { precision: 'i4_packed', batchSize: 1, p50Ms: 48.59, p95Ms: 54.03, vecPerSec: 20.8, speedupVsCpu: 2.15, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 8, p50Ms: 102.92, p95Ms: 112.77, vecPerSec: 77.8, speedupVsCpu: 6.75, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 32, p50Ms: 301.63, p95Ms: 303.53, vecPerSec: 106.3, speedupVsCpu: 5.35, cosine: 0.98096 },
      ],
      dx12: [
        { precision: 'cpu_f32', batchSize: 1, p50Ms: 58.96, p95Ms: 59.92, vecPerSec: 17.3, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 8, p50Ms: 384.31, p95Ms: 415.45, vecPerSec: 20.6, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'cpu_f32', batchSize: 32, p50Ms: 1445.44, p95Ms: 1488.17, vecPerSec: 22.0, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'f32', batchSize: 1, p50Ms: 36.12, p95Ms: 48.01, vecPerSec: 27.9, speedupVsCpu: 1.63, cosine: 1.0 },
        { precision: 'f32', batchSize: 8, p50Ms: 64.35, p95Ms: 72.05, vecPerSec: 123.8, speedupVsCpu: 5.97, cosine: 1.0 },
        { precision: 'f32', batchSize: 32, p50Ms: 195.37, p95Ms: 197.53, vecPerSec: 163.9, speedupVsCpu: 7.4, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 1, p50Ms: 27.89, p95Ms: 42.23, vecPerSec: 33.4, speedupVsCpu: 2.11, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 8, p50Ms: 62.94, p95Ms: 71.12, vecPerSec: 126.3, speedupVsCpu: 6.11, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 32, p50Ms: 187.43, p95Ms: 188.25, vecPerSec: 170.8, speedupVsCpu: 7.71, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 1, p50Ms: 28.76, p95Ms: 40.6, vecPerSec: 33.3, speedupVsCpu: 2.05, cosine: 1.0, note: 'fallback to f16_packed' },
        { precision: 'f16_hw', batchSize: 8, p50Ms: 62.61, p95Ms: 71.26, vecPerSec: 124.7, speedupVsCpu: 6.14, cosine: 1.0, note: 'fallback to f16_packed' },
        { precision: 'f16_hw', batchSize: 32, p50Ms: 189.26, p95Ms: 189.99, vecPerSec: 169.3, speedupVsCpu: 7.64, cosine: 1.0, note: 'fallback to f16_packed' },
        { precision: 'i8_packed', batchSize: 1, p50Ms: 31.98, p95Ms: 33.1, vecPerSec: 31.3, speedupVsCpu: 1.84, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 8, p50Ms: 62.78, p95Ms: 71.27, vecPerSec: 125.2, speedupVsCpu: 6.12, cosine: 0.99985 },
        { precision: 'i8_packed', batchSize: 32, p50Ms: 188.5, p95Ms: 190.04, vecPerSec: 169.7, speedupVsCpu: 7.67, cosine: 0.99985 },
        { precision: 'i4_packed', batchSize: 1, p50Ms: 35.04, p95Ms: 43.22, vecPerSec: 29.0, speedupVsCpu: 1.68, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 8, p50Ms: 66.37, p95Ms: 74.95, vecPerSec: 120.0, speedupVsCpu: 5.79, cosine: 0.98096 },
        { precision: 'i4_packed', batchSize: 32, p50Ms: 197.07, p95Ms: 198.28, vecPerSec: 162.3, speedupVsCpu: 7.33, cosine: 0.98096 },
      ],
    },
    warmedSingle: [
      { precision: 'f32', verifyCosine: 1.0, maxAbsDiff: '1.49e-7' },
      { precision: 'f16_hw', verifyCosine: 1.0, maxAbsDiff: '5.26e-5', routeAccuracy: '100% (9/9, 384.92 ms)', warmedP50Ms: 37.17, warmedP95Ms: 38.91, vecPerSec: 26.9 },
      { precision: 'i8_packed', verifyCosine: 0.99985, maxAbsDiff: '2.63e-3', routeAccuracy: '100% (9/9, 356.52 ms)', warmedP50Ms: 33.77, warmedP95Ms: 35.0, vecPerSec: 29.6 },
      { precision: 'i4_packed', verifyCosine: 0.98264, maxAbsDiff: '3.10e-2', routeAccuracy: '100% (9/9, 430.86 ms)', warmedP50Ms: 38.69, warmedP95Ms: 40.43, vecPerSec: 25.9 },
    ],
    retrieval: [
      { backend: 'cpu', precision: 'cpu_f32', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 70.44, p95Ms: 88.52, qps: 14.2, weightsMb: null, indexKb: 24.0 },
      { backend: 'cpu', precision: 'cpu_f32', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 71.79, p95Ms: 86.96, qps: 13.7, weightsMb: null, indexKb: 30.2 },
      { backend: 'cpu', precision: 'cpu_f32', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 64.08, p95Ms: 73.04, qps: 16.3, weightsMb: null, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f32', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 45.43, p95Ms: 54.46, qps: 21.9, weightsMb: 126.46, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f32', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 45.7, p95Ms: 55.32, qps: 21.9, weightsMb: 126.46, indexKb: 30.2 },
      { backend: 'gpu', precision: 'f32', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 43.73, p95Ms: 53.88, qps: 22.2, weightsMb: 126.46, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_packed', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 46.55, p95Ms: 49.52, qps: 21.9, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_packed', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 42.42, p95Ms: 53.71, qps: 22.1, weightsMb: 85.96, indexKb: 30.2 },
      { backend: 'gpu', precision: 'f16_packed', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 40.76, p95Ms: 52.44, qps: 23.2, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_hw', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 45.2, p95Ms: 51.98, qps: 22.3, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'f16_hw', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 46.63, p95Ms: 50.78, qps: 21.4, weightsMb: 85.96, indexKb: 30.2 },
      { backend: 'gpu', precision: 'f16_hw', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 43.04, p95Ms: 50.35, qps: 22.8, weightsMb: 85.96, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i8_packed', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.893, mrr: 0.875, p50Ms: 40.94, p95Ms: 51.23, qps: 24.1, weightsMb: 65.71, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i8_packed', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.846, mrr: 0.833, p50Ms: 45.49, p95Ms: 49.58, qps: 22.9, weightsMb: 65.71, indexKb: 30.2 },
      { backend: 'gpu', precision: 'i8_packed', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 42.98, p95Ms: 50.01, qps: 23.3, weightsMb: 65.71, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i4_packed', mode: 'dense', recall1: 0.5, recall5: 0.938, recall10: 1.0, ndcg10: 0.886, mrr: 0.854, p50Ms: 44.39, p95Ms: 50.28, qps: 22.4, weightsMb: 55.59, indexKb: 24.0 },
      { backend: 'gpu', precision: 'i4_packed', mode: 'ivf(c=4,p=2)', recall1: 0.5, recall5: 0.875, recall10: 0.938, ndcg10: 0.84, mrr: 0.813, p50Ms: 44.61, p95Ms: 51.04, qps: 22.1, weightsMb: 55.59, indexKb: 30.2 },
      { backend: 'gpu', precision: 'i4_packed', mode: 'hybrid(a=0.35)', recall1: 0.688, recall5: 1.0, recall10: 1.0, ndcg10: 0.966, mrr: 1.0, p50Ms: 43.23, p95Ms: 50.3, qps: 22.5, weightsMb: 55.59, indexKb: 24.0 },
    ],
    kernels: [
      { id: 'matmul_256', label: 'matmul 256x256', shortLabel: 'MM 256', unit: 'ms', cpu: 1.28, gpu: 4.34, speedup: 0.3, note: 'CPU faster' },
      { id: 'b384_f32', label: '384d 6L seq64 (F32)', shortLabel: '384d F32', unit: 'ms', cpu: 85.2, gpu: 28.71, speedup: 2.97 },
      { id: 'b384_f16p', label: '384d 6L seq64 (F16Packed)', shortLabel: '384d F16p', unit: 'ms', cpu: 85.2, gpu: 28.6, speedup: 2.98 },
      { id: 'b384_f16a', label: '384d 6L seq64 (F16Auto)', shortLabel: '384d F16a', unit: 'ms', cpu: 85.2, gpu: 23.84, speedup: 3.57 },
      { id: 'b384_batch8', label: '384d 6L batch=8 seq64 (F16Packed)', shortLabel: '384d b8', unit: 'ms', cpu: 705.97, gpu: 166.82, speedup: 4.23 },
      { id: 'b384_varlen', label: '384d 6L skewed varlen (1x128+7x8)', shortLabel: '384d var', unit: 'ms', cpu: null, gpu: 78.99, speedup: null },
      { id: 'b768_f32', label: '768d 6L seq64 (F32)', shortLabel: '768d F32', unit: 'ms', cpu: 539.28, gpu: 70.21, speedup: 7.68 },
      { id: 'b768_f16p', label: '768d 6L seq64 (F16Packed)', shortLabel: '768d F16p', unit: 'ms', cpu: 539.28, gpu: 65.85, speedup: 8.19 },
      { id: 'b768_f16a', label: '768d 6L seq64 (F16Auto)', shortLabel: '768d F16a', unit: 'ms', cpu: 539.28, gpu: 59.38, speedup: 9.08 },
      { id: 'b768_i8', label: '768d 6L seq64 (I8Packed 4x)', shortLabel: '768d I8', unit: 'ms', cpu: 539.28, gpu: 60.71, speedup: 8.88 },
      { id: 'flash_kv', label: 'Shared-KV FlashAttention (seq512, 768d)', shortLabel: 'FlashKV', unit: 'ms', cpu: 109.71, gpu: 164.97, speedup: 0.67, note: 'CPU faster' },
      { id: 'cosine_4k', label: 'Utterance Cosine (4096 x 384)', shortLabel: 'Cos 4k', unit: 'us', cpu: 774.53, gpu: 1300.0, speedup: 0.6, note: 'CPU faster' },
      { id: 'ivf_router', label: 'Router IVF vs flat (4096, k=64, p=4)', shortLabel: 'IVF 4k', unit: 'us', cpu: 773.69, gpu: 110.2, speedup: 7.02, note: 'CPU flat vs CPU IVF' },
    ],
    takeaways: [
      'DX12 beats Vulkan by ~34% on Intel(R) Graphics: 170.8 vec/s (187.43 ms p50, 7.71x vs CPU) at batch=32 f16_packed vs 127.5 vec/s on Vulkan.',
      'Consistent 5.35x–7.71x speedup on bge-small batch=32 and 9.08x on 768d 6L transformer layers despite shared system RAM.',
      'Small single-dispatch kernels (matmul 256x256, 4096x384 cosine, seq512 FlashKV) favor CPU due to shared-memory dispatch overhead.',
    ],
  },
  {
    id: 'mx450',
    shortName: 'MX450',
    fullName: 'NVIDIA GeForce MX450 (Baseline)',
    gpuClass: 'DiscreteGpu (Historical)',
    vramLabel: 'Historical v4.2/v5.0 Ref',
    driver: 'Vulkan Reference',
    cpuRef: 'Historical baseline CPU',
    colorVar: 'var(--md-ext-warn)',
    supportsBackends: ['vulkan'],
    f16SupportNote: 'Historical Vulkan reference baseline (batch=32 end-to-end matrix + criterion kernels).',
    matrix: {
      vulkan: [
        { precision: 'cpu_f32', batchSize: 32, p50Ms: 1841.52, p95Ms: 1861.54, vecPerSec: 17.4, speedupVsCpu: 1.0, cosine: 1.0 },
        { precision: 'f32', batchSize: 32, p50Ms: 96.13, p95Ms: 96.38, vecPerSec: 333.5, speedupVsCpu: 19.16, cosine: 1.0 },
        { precision: 'f16_packed', batchSize: 32, p50Ms: 95.23, p95Ms: 96.68, vecPerSec: 335.6, speedupVsCpu: 19.34, cosine: 1.0 },
        { precision: 'f16_hw', batchSize: 32, p50Ms: 81.86, p95Ms: 82.65, vecPerSec: 390.5, speedupVsCpu: 22.5, cosine: 1.0 },
        { precision: 'i8_packed', batchSize: 32, p50Ms: 93.8, p95Ms: 94.41, vecPerSec: 341.6, speedupVsCpu: 19.63, cosine: 0.99985 },
        { precision: 'i4_packed', batchSize: 32, p50Ms: 97.67, p95Ms: 98.33, vecPerSec: 328.0, speedupVsCpu: 18.86, cosine: 0.98096 },
      ],
    },
    warmedSingle: [
      { precision: 'i4_packed', verifyCosine: 0.9826, maxAbsDiff: 'n/a', routeAccuracy: '100%', warmedP50Ms: 17.95, vecPerSec: 65.6 },
    ],
    retrieval: [],
    kernels: [
      { id: 'b384_f32', label: '384d 6L seq64 (F32)', shortLabel: '384d F32', unit: 'ms', cpu: 89.52, gpu: 8.46, speedup: 10.6 },
      { id: 'b384_f16p', label: '384d 6L seq64 (F16Packed)', shortLabel: '384d F16p', unit: 'ms', cpu: 89.52, gpu: 8.65, speedup: 10.3 },
      { id: 'b384_f16a', label: '384d 6L seq64 (F16Auto)', shortLabel: '384d F16a', unit: 'ms', cpu: 89.52, gpu: 8.71, speedup: 10.3 },
      { id: 'b384_batch8', label: '384d 6L batch=8 seq64 (F16Packed)', shortLabel: '384d b8', unit: 'ms', cpu: 714.1, gpu: 33.55, speedup: 21.3 },
      { id: 'b768_f32', label: '768d 6L seq64 (F32)', shortLabel: '768d F32', unit: 'ms', cpu: 556.57, gpu: 18.38, speedup: 30.3 },
      { id: 'b768_f16p', label: '768d 6L seq64 (F16Packed)', shortLabel: '768d F16p', unit: 'ms', cpu: 556.57, gpu: 18.2, speedup: 30.6 },
      { id: 'b768_f16a', label: '768d 6L seq64 (F16Auto)', shortLabel: '768d F16a', unit: 'ms', cpu: 556.57, gpu: 17.96, speedup: 31.0 },
      { id: 'b768_i8', label: '768d 6L seq64 (I8Packed 4x)', shortLabel: '768d I8', unit: 'ms', cpu: 556.57, gpu: 17.53, speedup: 31.8 },
      { id: 'flash_kv', label: 'Shared-KV FlashAttention (seq512, 768d)', shortLabel: 'FlashKV', unit: 'ms', cpu: 159.12, gpu: 36.86, speedup: 4.32 },
      { id: 'cosine_4k', label: 'Utterance Cosine (4096 x 384)', shortLabel: 'Cos 4k', unit: 'us', cpu: 1160.0, gpu: 1020.0, speedup: 1.14 },
      { id: 'ivf_router', label: 'Router IVF vs flat (4096, k=64, p=4)', shortLabel: 'IVF 4k', unit: 'us', cpu: 1150.0, gpu: 169.04, speedup: 6.82, note: 'CPU flat vs CPU IVF' },
    ],
    takeaways: [
      'Entry discrete GPU baseline delivering 22.50x speedup over CPU at batch=32 (390.5 vec/s f16_hw Vulkan).',
      'Strong scaling on 768d 6L workloads (31.8x with I8Packed 4x compression).',
    ],
  },
];

export const WEIGHT_FOOTPRINT_POINTS = [
  { precision: 'f32', weightsMb: 126.46, compression: '1.0x', cosine: 1.0 },
  { precision: 'f16_packed', weightsMb: 85.96, compression: '1.47x', cosine: 1.0 },
  { precision: 'f16_hw', weightsMb: 85.96, compression: '1.47x', cosine: 1.0 },
  { precision: 'i8_packed', weightsMb: 65.71, compression: '1.92x', cosine: 0.99985 },
  { precision: 'i4_packed', weightsMb: 55.59, compression: '2.27x', cosine: 0.98096 },
] as const;

export const PRECISION_ORDER = ['cpu_f32', 'f32', 'f16_packed', 'f16_hw', 'i8_packed', 'i4_packed'] as const;

export type PendingVendorId = 'amd_rdna_radv' | 'amd_rdna_dx12' | 'apple_m_metal';
export type PendingBackendKey = 'vulkan' | 'dx12' | 'metal';

export interface PendingVendorCapture {
  readonly id: PendingVendorId;
  readonly shortName: string;
  readonly vendorFamily: string;
  readonly platform: string;
  readonly backend: PendingBackendKey;
  readonly driverStack: string;
  readonly status: 'pending_capture';
  readonly reason: string;
  readonly requiredHostMetadata: readonly string[];
  readonly captureCommands: {
    readonly matrix: string;
    readonly convertCorpus: string;
    readonly retrieval: string;
    readonly kernels: string;
  };
}

const REQUIRED_HOST_METADATA = [
  'GPU adapter name, device class, and VRAM / unified memory',
  'Driver / runtime stack version',
  'wgpu backend and supports_shader_f16 flag',
  'OS name, release/build, and CPU architecture',
  'Total system RAM',
  'Git commit SHA and Rust/Cargo toolchain version',
] as const;

export const PENDING_VENDOR_CAPTURES: readonly PendingVendorCapture[] = [
  {
    id: 'amd_rdna_radv',
    shortName: 'AMD RDNA (RADV)',
    vendorFamily: 'AMD RDNA',
    platform: 'Linux',
    backend: 'vulkan',
    driverStack: 'Mesa RADV (Vulkan)',
    status: 'pending_capture',
    reason: 'Bare-metal Linux AMD RDNA hardware is unavailable on the current Windows RTX 4050 capture host; no metrics are estimated or interpolated.',
    requiredHostMetadata: REQUIRED_HOST_METADATA,
    captureCommands: {
      matrix: 'WGPU_BACKEND=vulkan EMBEDROUTE_MODEL=<model.safetensors> EMBEDROUTE_VOCAB=<tokenizer.json> embedroute-server bench-matrix 30',
      convertCorpus: 'python examples/convert_beir_corpus.py --format beir --input <beir_dataset_dir> --output corpus.json --seed 0',
      retrieval: 'WGPU_BACKEND=vulkan EMBEDROUTE_MODEL=<model.safetensors> EMBEDROUTE_VOCAB=<tokenizer.json> embedroute-server bench-retrieval corpus.json 5 --rerank maxsim --rerank-top-k 20',
      kernels: 'WGPU_BACKEND=vulkan cargo bench -p embedroute-benches --bench kernels',
    },
  },
  {
    id: 'amd_rdna_dx12',
    shortName: 'AMD RDNA (DX12)',
    vendorFamily: 'AMD RDNA',
    platform: 'Windows',
    backend: 'dx12',
    driverStack: 'AMD Adrenalin (DirectX 12)',
    status: 'pending_capture',
    reason: 'Bare-metal Windows AMD RDNA hardware is unavailable on the current Windows RTX 4050 capture host; no metrics are estimated or interpolated.',
    requiredHostMetadata: REQUIRED_HOST_METADATA,
    captureCommands: {
      matrix: '$env:WGPU_BACKEND="dx12"; $env:EMBEDROUTE_MODEL="<model.safetensors>"; $env:EMBEDROUTE_VOCAB="<tokenizer.json>"; embedroute-server bench-matrix 30',
      convertCorpus: 'python examples/convert_beir_corpus.py --format beir --input <beir_dataset_dir> --output corpus.json --seed 0',
      retrieval: '$env:WGPU_BACKEND="dx12"; $env:EMBEDROUTE_MODEL="<model.safetensors>"; $env:EMBEDROUTE_VOCAB="<tokenizer.json>"; embedroute-server bench-retrieval corpus.json 5 --rerank maxsim --rerank-top-k 20',
      kernels: '$env:WGPU_BACKEND="dx12"; cargo bench -p embedroute-benches --bench kernels',
    },
  },
  {
    id: 'apple_m_metal',
    shortName: 'Apple M1–M4 (Metal)',
    vendorFamily: 'Apple Silicon (M1–M4)',
    platform: 'macOS (arm64)',
    backend: 'metal',
    driverStack: 'Apple Metal',
    status: 'pending_capture',
    reason: 'Bare-metal Apple Silicon M1–M4 hardware is unavailable on the current Windows RTX 4050 capture host; no metrics are estimated or interpolated.',
    requiredHostMetadata: REQUIRED_HOST_METADATA,
    captureCommands: {
      matrix: 'WGPU_BACKEND=metal EMBEDROUTE_MODEL=<model.safetensors> EMBEDROUTE_VOCAB=<tokenizer.json> embedroute-server bench-matrix 30',
      convertCorpus: 'python examples/convert_beir_corpus.py --format beir --input <beir_dataset_dir> --output corpus.json --seed 0',
      retrieval: 'WGPU_BACKEND=metal EMBEDROUTE_MODEL=<model.safetensors> EMBEDROUTE_VOCAB=<tokenizer.json> embedroute-server bench-retrieval corpus.json 5 --rerank maxsim --rerank-top-k 20',
      kernels: 'WGPU_BACKEND=metal cargo bench -p embedroute-benches --bench kernels',
    },
  },
];
