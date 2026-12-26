import { useState } from 'react';
import { Link } from 'react-router';
import { loadModel, unloadModel, verifyParity } from '@/api/client';
import type { VerifyParityResponse } from '@/api/schemas';
import { CountUp, MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import {
  BoltIcon,
  CheckCircleIcon,
  DeleteIcon,
  ModelsIcon,
  VerifyIcon,
} from '@/components/ui/Icons';
import {
  Badge,
  Button,
  ConfirmDialog,
  M3CircularProgress,
  M3LinearProgress,
  PageHeader,
  PrecisionPicker,
  precisionVramRatio,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { formatMs } from '@/lib/utils';

export function ModelsPage() {
  const {
    modelsOnDisk,
    loadedModels,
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
    apiKey,
    refreshAll,
    notify,
  } = useStudio();

  const [loadingModel, setLoadingModel] = useState(false);
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<VerifyParityResponse | null>(null);
  const [pendingUnloadId, setPendingUnloadId] = useState<string | null>(null);

  const textModelsOnDisk = modelsOnDisk.filter((m) => m.kind !== 'vision');
  const visionModelsOnDisk = modelsOnDisk.filter((m) => m.kind === 'vision');
  const selectedDiskItem = textModelsOnDisk.find((m) => m.model_path === selectedModelPath);
  const baseMb = selectedDiskItem?.size_mb ?? 127.3;
  const estVramMb = baseMb * precisionVramRatio(quant);

  const handleSelectDisk = (path: string) => {
    setSelectedModelPath(path);
    const match = textModelsOnDisk.find((m) => m.model_path === path);
    if (match) {
      setModelAlias(`${match.name}-${quant}`);
    }
  };

  const handleLoadAndQuantize = async () => {
    if (!selectedModelPath.trim()) {
      notify('err', 'Select a checkpoint from models/ or enter a file path.');
      return;
    }
    setLoadingModel(true);
    try {
      const id = modelAlias.trim() || `model-${quant}`;
      const res = await loadModel(
        {
          id,
          model_path: selectedModelPath.trim(),
          precision: quant,
          max_seq_len: maxSeqLen,
        },
        apiKey || undefined,
      );
      await refreshAll();
      setActiveModel(res.data.id);
      notify(
        'ok',
        `Loaded ${res.data.id} (${res.data.precision}, ${res.data.dim}d) in ${formatMs(res.latencyMs)}`,
      );
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Failed to load model');
    } finally {
      setLoadingModel(false);
    }
  };

  const handleVerify = async () => {
    if (!selectedModelPath.trim()) {
      notify('err', 'Select a checkpoint first to run parity verification.');
      return;
    }
    setVerifying(true);
    try {
      const res = await verifyParity(
        {
          model_path: selectedModelPath.trim(),
          precision: quant,
          max_seq_len: maxSeqLen,
        },
        apiKey || undefined,
      );
      setVerifyResult(res.data);
      await refreshAll();
      notify(
        res.data.passed ? 'ok' : 'err',
        `Parity cos=${res.data.cosine_similarity.toFixed(5)} (${res.data.passed ? 'PASS' : 'FAIL'})`,
      );
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Verification failed');
    } finally {
      setVerifying(false);
    }
  };

  const handleConfirmUnload = async () => {
    if (!pendingUnloadId) return;
    try {
      await unloadModel(pendingUnloadId, apiKey || undefined);
      await refreshAll();
      notify('info', `Unloaded ${pendingUnloadId}`);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Unload failed');
    }
  };

  return (
    <div>
      <PageHeader
        eyebrow="Quantization & Registry"
        title="Models & Quantization"
        description="Pack weights onto GPU buffers, verify numerical parity against CPU golden reference, and manage VRAM registry."
        actions={
          <Link to="/hub">
            <Button variant="tonal">Browse HuggingFace Hub</Button>
          </Link>
        }
      />

      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)]">
        <MagicBentoCard className="min-w-0 p-6">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">Configure &amp; Quantize Checkpoint</h2>
            <Button size="sm" variant="outlined" onClick={() => void refreshAll()}>
              Scan Disk
            </Button>
          </div>

          <div className="space-y-5">
            <div>
              <label
                htmlFor="disk-checkpoint-select"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Discovered Local Checkpoints (models/)
              </label>
              <select
                id="disk-checkpoint-select"
                value={selectedModelPath}
                onChange={(e) => handleSelectDisk(e.target.value)}
                className="m3-input w-full px-3.5 py-2.5 font-mono text-xs"
              >
                {textModelsOnDisk.length === 0 ? (
                  <option value="">No local text checkpoints found</option>
                ) : (
                  textModelsOnDisk.map((m) => (
                    <option key={m.model_path} value={m.model_path}>
                      {m.name} ({m.arch} · {m.format.toUpperCase()}, {m.size_mb.toFixed(1)} MB)
                    </option>
                  ))
                )}
              </select>
              {visionModelsOnDisk.length > 0 && (
                <p className="mt-1.5 text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                  Vision checkpoints ({visionModelsOnDisk.map((m) => m.name).join(', ')}) load in{' '}
                  <Link to="/vision" className="underline" style={{ color: 'var(--md-sys-color-primary)' }}>
                    Vision Lab
                  </Link>
                  .
                </p>
              )}
            </div>

            <div>
              <label
                htmlFor="custom-model-path"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Checkpoint File Path (.safetensors or .gguf)
              </label>
              <input
                id="custom-model-path"
                value={selectedModelPath}
                onChange={(e) => setSelectedModelPath(e.target.value)}
                placeholder="D:\EmbedRoute\models\...\model.safetensors"
                className="m3-input w-full px-3.5 py-2.5 font-mono text-xs"
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_8rem]">
              <div>
                <label
                  htmlFor="model-alias-input"
                  className="mb-1.5 block text-xs font-medium"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  Registry Model Alias
                </label>
                <input
                  id="model-alias-input"
                  value={modelAlias}
                  onChange={(e) => setModelAlias(e.target.value)}
                  placeholder="bge-small-f16"
                  className="m3-input w-full px-3.5 py-2.5 font-mono text-xs"
                />
              </div>
              <div>
                <label
                  htmlFor="max-seq-input"
                  className="mb-1.5 block text-xs font-medium"
                  style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
                >
                  Max Seq Len
                </label>
                <input
                  id="max-seq-input"
                  type="number"
                  min={16}
                  max={4096}
                  value={maxSeqLen}
                  onChange={(e) => setMaxSeqLen(Number(e.target.value) || 128)}
                  className="m3-input px-3 py-2 font-mono text-xs tabular-nums"
                />
              </div>
            </div>

            <div>
              <div
                className="mb-1.5 text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Target Quantization / Storage Precision
              </div>
              <PrecisionPicker value={quant} onChange={setQuant} compact />
              <div
                className="mt-3 rounded-xl p-3"
                style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
              >
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1 font-mono text-[11px]">
                  <span style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Estimated GPU Weight Buffer ({quant})
                  </span>
                  <span className="tabular-nums">
                    ~<CountUp to={estVramMb} decimals={1} /> MB / {baseMb.toFixed(1)} MB base
                  </span>
                </div>
                <M3LinearProgress value={precisionVramRatio(quant)} />
              </div>
            </div>

            <div className="flex flex-wrap gap-3 pt-1">
              <Magnet strength={0.12} className="min-w-[11rem] flex-1">
                <Button
                  variant="primary"
                  onClick={handleLoadAndQuantize}
                  disabled={loadingModel}
                  className="w-full"
                >
                  {loadingModel ? <M3CircularProgress /> : <BoltIcon className="h-4 w-4" />}
                  <span>{loadingModel ? 'Quantizing & Loading...' : 'Quantize & Load'}</span>
                </Button>
              </Magnet>
              <Button variant="tonal" onClick={handleVerify} disabled={verifying} className="min-w-[11rem] flex-1">
                {verifying ? <M3CircularProgress /> : <VerifyIcon className="h-4 w-4" />}
                <span>{verifying ? 'Verifying Parity...' : 'Verify GPU Parity'}</span>
              </Button>
            </div>
          </div>

          {verifyResult && (
            <div
              className="mt-5 rounded-2xl border p-4"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-highest)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-primary) 40%, transparent)',
              }}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <CheckCircleIcon
                    className="h-4 w-4"
                    style={{
                      color: verifyResult.passed
                        ? 'var(--md-ext-success)'
                        : 'var(--md-sys-color-error)',
                    }}
                  />
                  <span>Differential Parity Result</span>
                </div>
                <Badge tone={verifyResult.passed ? 'ok' : 'err'} className="chamfer-corner-sm">
                  {verifyResult.passed ? 'PASSED' : 'FAILED'}
                </Badge>
              </div>
              <div className="mt-3">
                <M3LinearProgress value={Math.max(0, Math.min(1, verifyResult.cosine_similarity))} />
              </div>
              <dl className="mt-3 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
                <div>
                  <dt className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Cosine Sim
                  </dt>
                  <dd className="tabular-nums">{verifyResult.cosine_similarity.toFixed(6)}</dd>
                </div>
                <div>
                  <dt className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Max Abs Diff
                  </dt>
                  <dd className="tabular-nums">{verifyResult.max_abs_diff.toExponential(2)}</dd>
                </div>
                <div>
                  <dt className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Required Min
                  </dt>
                  <dd className="tabular-nums">{verifyResult.min_required_cos}</dd>
                </div>
                <div>
                  <dt className="text-[11px]" style={{ color: 'var(--md-sys-color-on-surface-variant)' }}>
                    Latency
                  </dt>
                  <dd className="tabular-nums">{formatMs(verifyResult.latency_ms)}</dd>
                </div>
              </dl>
            </div>
          )}
        </MagicBentoCard>

        <MagicBentoCard className="min-w-0 p-6">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ModelsIcon className="h-4 w-4" style={{ color: 'var(--md-sys-color-primary)' }} />
              <h2 className="text-sm font-semibold">Loaded GPU Registry</h2>
            </div>
            <Badge className="chamfer-corner-sm">{loadedModels.length} loaded</Badge>
          </div>

          <div
            className="overflow-x-auto rounded-xl border"
            style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}
            tabIndex={0}
          >
            <table className="w-full border-collapse text-left text-xs">
              <caption className="visually-hidden">Models currently resident in memory</caption>
              <thead style={{ backgroundColor: 'var(--md-sys-color-surface-container-high)' }}>
                <tr>
                  <th scope="col" className="px-3 py-2.5 font-medium">Model ID</th>
                  <th scope="col" className="px-3 py-2.5 font-medium">Spec</th>
                  <th scope="col" className="px-3 py-2.5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: 'var(--md-sys-color-outline-variant)' }}>
                {loadedModels.map((m) => {
                  const isActive = m.id === activeModel;
                  return (
                    <tr
                      key={m.id}
                      style={
                        isActive
                          ? { backgroundColor: 'color-mix(in srgb, var(--md-sys-color-primary) 8%, transparent)' }
                          : undefined
                      }
                    >
                      <td className="px-3 py-2.5">
                        <div className="flex flex-wrap items-center gap-1.5 font-mono font-semibold">
                          <span>{m.id}</span>
                          {m.is_default && <Badge tone="ok">default</Badge>}
                          {m.supports_chat && <Badge tone="tertiary">chat</Badge>}
                        </div>
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex flex-wrap gap-1">
                          <Badge>{m.arch}</Badge>
                          <Badge tone="warn">{m.precision}</Badge>
                          <Badge>{m.dim}d</Badge>
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <Button
                            size="sm"
                            variant={isActive ? 'primary' : 'tonal'}
                            onClick={() => setActiveModel(m.id)}
                          >
                            {isActive ? 'Active' : 'Use'}
                          </Button>
                          {!m.is_default && (
                            <Button
                              size="sm"
                              variant="danger"
                              aria-label={`Unload ${m.id}`}
                              onClick={() => setPendingUnloadId(m.id)}
                            >
                              <DeleteIcon className="h-3.5 w-3.5" />
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </MagicBentoCard>
      </div>

      <ConfirmDialog
        open={pendingUnloadId !== null}
        title="Unload Model from GPU Registry?"
        message={`This evicts "${pendingUnloadId ?? ''}" and frees its VRAM buffers. You can reload it anytime from disk.`}
        confirmLabel="Unload Model"
        onConfirm={() => void handleConfirmUnload()}
        onClose={() => setPendingUnloadId(null)}
      />
    </div>
  );
}
