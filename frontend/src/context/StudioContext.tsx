import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import {
  cancelDownload,
  fetchDownloads,
  fetchHealth,
  fetchMetrics,
  fetchStudioCatalog,
  fetchTasks,
  fetchVisionModels,
  startDownload,
} from '@/api/client';
import type {
  DiscoveredModel,
  HealthResponse,
  HfDownloadJob,
  LoadedModel,
  PrecisionChoice,
  PresetCatalogEntry,
  PrometheusMetrics,
  TaskEvent,
  VisionModelInfo,
} from '@/api/schemas';
import { applyM3Theme, type ThemeMode } from '@/theme/m3Theme';

export interface ToastItem {
  readonly id: string;
  readonly tone: 'info' | 'ok' | 'err';
  readonly message: string;
}

interface StudioContextValue {
  health: HealthResponse | null;
  online: boolean;
  offlineReason: string | null;
  modelsOnDisk: DiscoveredModel[];
  presets: PresetCatalogEntry[];
  loadedModels: LoadedModel[];
  visionModels: VisionModelInfo[];
  routesPath: string | null;
  downloads: HfDownloadJob[];
  tasks: TaskEvent[];
  metrics: PrometheusMetrics;
  activeModel: string;
  setActiveModel: (id: string) => void;
  selectedModelPath: string;
  setSelectedModelPath: (path: string) => void;
  modelAlias: string;
  setModelAlias: (alias: string) => void;
  quant: PrecisionChoice;
  setQuant: (q: PrecisionChoice) => void;
  maxSeqLen: number;
  setMaxSeqLen: (seq: number) => void;
  visionModelPath: string;
  setVisionModelPath: (path: string) => void;
  visionModelId: string;
  setVisionModelId: (id: string) => void;
  apiKey: string;
  setApiKey: (key: string) => void;
  polling: boolean;
  setPolling: (v: boolean) => void;
  themeMode: ThemeMode;
  setThemeMode: (m: ThemeMode) => void;
  toasts: ToastItem[];
  notify: (tone: ToastItem['tone'], message: string) => void;
  dismissToast: (id: string) => void;
  refreshAll: () => Promise<void>;
  refreshDownloadsAndCatalog: () => Promise<void>;
  triggerDownload: (repo: string) => Promise<void>;
  abortDownload: (jobId: string) => Promise<void>;
}

const EMPTY_METRICS: PrometheusMetrics = {
  routerRequestsTotal: 0,
  cacheHitRatio: 0,
  batchesTotal: 0,
  vectorsTotal: 0,
  modelsLoaded: 0,
  visionModelsLoaded: 0,
  kvPagesUsed: 0,
  kvPagesTotal: 0,
  kvCachedPrefixes: 0,
  kvPreemptionsTotal: 0,
  replicationLagGenerations: 0,
  tenantRateLimitedTotal: 0,
  raw: '',
};

const StudioContext = createContext<StudioContextValue | null>(null);

export function StudioProvider({ children }: { readonly children: ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offlineReason, setOfflineReason] = useState<string | null>(null);
  const [modelsOnDisk, setModelsOnDisk] = useState<DiscoveredModel[]>([]);
  const [presets, setPresets] = useState<PresetCatalogEntry[]>([]);
  const [loadedModels, setLoadedModels] = useState<LoadedModel[]>([]);
  const [visionModels, setVisionModels] = useState<VisionModelInfo[]>([]);
  const [routesPath, setRoutesPath] = useState<string | null>(null);
  const [downloads, setDownloads] = useState<HfDownloadJob[]>([]);
  const [tasks, setTasks] = useState<TaskEvent[]>([]);
  const [metrics, setMetrics] = useState<PrometheusMetrics>(EMPTY_METRICS);

  const [activeModel, setActiveModel] = useState('');
  const [selectedModelPath, setSelectedModelPath] = useState('');
  const [modelAlias, setModelAlias] = useState('bge-small-f16');
  const [quant, setQuantState] = useState<PrecisionChoice>('f16');
  const [maxSeqLen, setMaxSeqLen] = useState(128);
  const [visionModelPath, setVisionModelPath] = useState('');
  const [visionModelId, setVisionModelId] = useState('vision-vit');
  const [apiKey, setApiKey] = useState('');
  const [polling, setPolling] = useState(true);
  const [themeMode, setThemeMode] = useState<ThemeMode>(() => {
    try {
      const saved = window.localStorage.getItem('er-theme-mode');
      return saved === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  useEffect(() => {
    applyM3Theme(themeMode);
    try {
      window.localStorage.setItem('er-theme-mode', themeMode);
    } catch {
      // ignore storage quota errors
    }
  }, [themeMode]);

  const completedJobsRef = useRef<Set<string>>(new Set());

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback(
    (tone: ToastItem['tone'], message: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, tone, message }]);
      window.setTimeout(() => {
        dismissToast(id);
      }, 4500);
    },
    [dismissToast],
  );

  const setQuant = useCallback(
    (q: PrecisionChoice) => {
      setQuantState(q);
      setModelAlias((prev) => {
        const stripped = prev.replace(/-(f32|f16_hw|f16|i8|i4|q4_k)$/, '');
        return `${stripped || 'model'}-${q}`;
      });
    },
    [],
  );

  const refreshCatalogAndHealth = useCallback(async () => {
    try {
      const [h, cat, vis] = await Promise.all([
        fetchHealth(apiKey || undefined),
        fetchStudioCatalog(apiKey || undefined),
        fetchVisionModels(apiKey || undefined).catch(() => []),
      ]);
      setHealth(h);
      setOfflineReason(null);
      setModelsOnDisk(cat.models_on_disk);
      setPresets(cat.presets);
      setLoadedModels(cat.loaded_models);
      setRoutesPath(cat.routes_path ?? null);
      setVisionModels(vis);

      setActiveModel((current) => {
        if (current && cat.loaded_models.some((m) => m.id === current)) {
          return current;
        }
        const def = cat.loaded_models.find((m) => m.is_default) ?? cat.loaded_models[0];
        return def?.id ?? '';
      });

      setSelectedModelPath((current) => {
        if (current) {
          const matched = cat.models_on_disk.find((m) => m.model_path === current);
          if (!matched || matched.kind !== 'vision') return current;
        }
        const first =
          cat.models_on_disk.find((m) => m.kind !== 'vision') ?? cat.models_on_disk[0];
        if (first) {
          setModelAlias(`${first.name}-${quant}`);
          return first.model_path;
        }
        return '';
      });

      setVisionModelPath((current) => {
        if (current) return current;
        const firstVision = cat.models_on_disk.find((m) => m.kind === 'vision');
        if (firstVision) {
          setVisionModelId(firstVision.name);
          return firstVision.model_path;
        }
        return '';
      });
    } catch (err) {
      setOfflineReason(err instanceof Error ? err.message : 'Unable to reach server');
    }
  }, [apiKey, quant]);

  const refreshLiveTelemetry = useCallback(async () => {
    try {
      const [dl, tk, met] = await Promise.all([
        fetchDownloads(apiKey || undefined),
        fetchTasks(apiKey || undefined),
        fetchMetrics(),
      ]);
      setDownloads(dl);
      setTasks(tk);
      setMetrics(met);

      let newlyCompleted: HfDownloadJob | null = null;
      for (const job of dl) {
        if (job.status === 'completed' && !completedJobsRef.current.has(job.job_id)) {
          completedJobsRef.current.add(job.job_id);
          newlyCompleted = job;
        }
      }
      if (newlyCompleted) {
        await refreshCatalogAndHealth();
        if (newlyCompleted.kind === 'vision') {
          setVisionModelPath(newlyCompleted.model_path);
          setVisionModelId(newlyCompleted.preset_id ?? 'vision-vit');
        } else {
          setSelectedModelPath(newlyCompleted.model_path);
          const baseName =
            newlyCompleted.preset_id ?? newlyCompleted.repo_id.split('/').pop() ?? 'model';
          setModelAlias(`${baseName}-${quant}`);
        }
        notify('ok', `Downloaded ${newlyCompleted.repo_id} to local checkpoints`);
      }
    } catch {
      // background polling failure surfaced by health check
    }
  }, [apiKey, notify, quant, refreshCatalogAndHealth]);

  const refreshAll = useCallback(async () => {
    await Promise.all([refreshCatalogAndHealth(), refreshLiveTelemetry()]);
  }, [refreshCatalogAndHealth, refreshLiveTelemetry]);

  const refreshDownloadsAndCatalog = useCallback(async () => {
    await Promise.all([refreshCatalogAndHealth(), refreshLiveTelemetry()]);
  }, [refreshCatalogAndHealth, refreshLiveTelemetry]);

  const triggerDownload = useCallback(
    async (repo: string) => {
      try {
        const res = await startDownload(repo, apiKey || undefined);
        notify(
          'info',
          res.already_active
            ? `${res.job.repo_id} is already downloading`
            : `Started download for ${res.job.repo_id}`,
        );
        await refreshLiveTelemetry();
      } catch (err) {
        notify('err', err instanceof Error ? err.message : 'Download failed');
        throw err;
      }
    },
    [apiKey, notify, refreshLiveTelemetry],
  );

  const abortDownload = useCallback(
    async (jobId: string) => {
      try {
        await cancelDownload(jobId, apiKey || undefined);
        notify('info', 'Download cancelled');
        await refreshLiveTelemetry();
      } catch (err) {
        notify('err', err instanceof Error ? err.message : 'Failed to cancel');
      }
    },
    [apiKey, notify, refreshLiveTelemetry],
  );

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    if (!polling) return;
    const id = window.setInterval(() => {
      if (health === null || offlineReason !== null) {
        void refreshCatalogAndHealth();
      }
      void refreshLiveTelemetry();
    }, 1200);
    return () => window.clearInterval(id);
  }, [health, offlineReason, polling, refreshCatalogAndHealth, refreshLiveTelemetry]);

  const value = useMemo<StudioContextValue>(
    () => ({
      health,
      online: health !== null && offlineReason === null,
      offlineReason,
      modelsOnDisk,
      presets,
      loadedModels,
      visionModels,
      routesPath,
      downloads,
      tasks,
      metrics,
      activeModel,
      setActiveModel,
      selectedModelPath,
      setSelectedModelPath,
      modelAlias,
      setModelAlias,
      quant,
      setQuant,
      maxSeqLen,
      setMaxSeqLen,
      visionModelPath,
      setVisionModelPath,
      visionModelId,
      setVisionModelId,
      apiKey,
      setApiKey,
      polling,
      setPolling,
      themeMode,
      setThemeMode,
      toasts,
      notify,
      dismissToast,
      refreshAll,
      refreshDownloadsAndCatalog,
      triggerDownload,
      abortDownload,
    }),
    [
      health,
      offlineReason,
      modelsOnDisk,
      presets,
      loadedModels,
      visionModels,
      routesPath,
      downloads,
      tasks,
      metrics,
      activeModel,
      selectedModelPath,
      modelAlias,
      quant,
      setQuant,
      maxSeqLen,
      visionModelPath,
      visionModelId,
      apiKey,
      polling,
      themeMode,
      toasts,
      notify,
      dismissToast,
      refreshAll,
      refreshDownloadsAndCatalog,
      triggerDownload,
      abortDownload,
    ],
  );

  return <StudioContext.Provider value={value}>{children}</StudioContext.Provider>;
}

export function useStudio(): StudioContextValue {
  const ctx = useContext(StudioContext);
  if (!ctx) throw new Error('useStudio must be used inside StudioProvider');
  return ctx;
}
