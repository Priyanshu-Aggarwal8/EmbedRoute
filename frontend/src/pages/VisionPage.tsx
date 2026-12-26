import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { createImageEmbedding, loadVisionModel } from '@/api/client';
import { MagicBentoCard, Magnet } from '@/components/motion/ReactBits';
import { EmptyState } from '@/components/ui/EmptyState';
import { CloseIcon, ImageUploadIcon, VisionIcon } from '@/components/ui/Icons';
import {
  Badge,
  Button,
  M3CircularProgress,
  PageHeader,
  PrecisionPicker,
} from '@/components/ui/Primitives';
import { useStudio } from '@/context/StudioContext';
import { cn, formatMs } from '@/lib/utils';

export function VisionPage() {
  const {
    modelsOnDisk,
    visionModels,
    visionModelPath,
    setVisionModelPath,
    visionModelId,
    setVisionModelId,
    quant,
    setQuant,
    apiKey,
    refreshAll,
    notify,
  } = useStudio();

  const visionCheckpoints = modelsOnDisk.filter((m) => m.kind === 'vision');

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [embedding, setEmbedding] = useState(false);
  const [output, setOutput] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const handleLoadVision = async () => {
    if (!visionModelPath.trim()) {
      notify('err', 'Enter a Vision SafeTensors checkpoint path first.');
      return;
    }
    setLoadingModel(true);
    try {
      const res = await loadVisionModel(
        {
          id: visionModelId.trim() || 'vision-vit',
          model_path: visionModelPath.trim(),
          precision: quant,
        },
        apiKey || undefined,
      );
      await refreshAll();
      setOutput(JSON.stringify(res, null, 2));
      notify('ok', `Loaded vision model ${res.id} (${res.image_size}x${res.image_size})`);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Vision load failed');
    } finally {
      setLoadingModel(false);
    }
  };

  const handleEmbedImage = async () => {
    const active = visionModels[0];
    if (!active) {
      notify('err', 'Load a ViT / CLIP / SigLIP checkpoint first.');
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    setEmbedding(true);
    try {
      const sz = active.image_size;
      const ch = active.num_channels;
      canvas.width = sz;
      canvas.height = sz;
      const ctx2d = canvas.getContext('2d');
      if (!ctx2d) throw new Error('2D canvas unavailable');

      if (selectedFile) {
        const bmp = await createImageBitmap(selectedFile);
        ctx2d.drawImage(bmp, 0, 0, sz, sz);
        bmp.close();
      } else {
        const grad = ctx2d.createLinearGradient(0, 0, sz, sz);
        grad.addColorStop(0, '#4F74FF');
        grad.addColorStop(1, '#00897B');
        ctx2d.fillStyle = grad;
        ctx2d.fillRect(0, 0, sz, sz);
      }

      const rgba = ctx2d.getImageData(0, 0, sz, sz).data;
      const plane = sz * sz;
      const pixels = new Array<number>(ch * plane);
      for (let y = 0; y < sz; y++) {
        for (let x = 0; x < sz; x++) {
          const p = (y * sz + x) * 4;
          for (let c = 0; c < ch; c++) {
            const norm = ((rgba[p + c] ?? 0) / 255) * 2 - 1;
            pixels[c * plane + y * sz + x] = Math.round(norm * 100000) / 100000;
          }
        }
      }

      const res = await createImageEmbedding({ model: active.id, pixels }, apiKey || undefined);
      const vec = res.data.data[0]?.embedding;
      const preview = Array.isArray(vec)
        ? `[${vec
            .slice(0, 8)
            .map((v) => v.toFixed(4))
            .join(', ')}, ...]`
        : String(vec ?? '');
      setOutput(
        `model=${res.data.model} · image=${sz}x${sz} · patches=${res.data.usage.total_tokens} · dim=${Array.isArray(vec) ? vec.length : '?'} · ${formatMs(res.latencyMs)}\nvector=${preview}`,
      );
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Vision embedding failed');
    } finally {
      setEmbedding(false);
    }
  };

  return (
    <div className="min-w-0">
      <PageHeader
        eyebrow="Multimodal Encoders"
        title="Vision Lab"
        description="Load ViT, CLIP, or SigLIP SafeTensors checkpoints, inspect RGB tensor normalization, and compute image embeddings."
        actions={
          <Link to="/hub">
            <Button variant="tonal">Browse Vision Presets</Button>
          </Link>
        }
      />

      <div className="grid items-start gap-6 lg:grid-cols-2">
        <MagicBentoCard className="min-w-0 space-y-5 p-6">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">1. Load Vision Checkpoint</h2>
            <Badge tone={visionModels.length > 0 ? 'ok' : 'neutral'}>
              {visionModels.length} loaded
            </Badge>
          </div>

          {visionCheckpoints.length > 0 && (
            <div>
              <label
                htmlFor="vision-disk-select"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Discovered Checkpoints (models/)
              </label>
              <select
                id="vision-disk-select"
                value={visionModelPath}
                onChange={(e) => {
                  const path = e.target.value;
                  setVisionModelPath(path);
                  const found = visionCheckpoints.find((m) => m.model_path === path);
                  if (found) setVisionModelId(found.name);
                }}
                className="m3-input w-full px-3.5 py-2.5 font-mono text-xs"
              >
                {visionCheckpoints.map((m) => (
                  <option key={m.model_path} value={m.model_path}>
                    {m.name} ({m.arch} · {m.size_mb.toFixed(1)} MB)
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-[minmax(0,1fr)_12rem]">
            <div>
              <label
                htmlFor="vision-path-input"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Model File (.safetensors)
              </label>
              <input
                id="vision-path-input"
                value={visionModelPath}
                onChange={(e) => setVisionModelPath(e.target.value)}
                placeholder="models/vit-base-patch16-224/model.safetensors"
                className="m3-input w-full px-3.5 py-2.5 font-mono text-xs"
              />
            </div>

            <div>
              <label
                htmlFor="vision-id-input"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Registry ID
              </label>
              <input
                id="vision-id-input"
                value={visionModelId}
                onChange={(e) => setVisionModelId(e.target.value)}
                className="m3-input w-full px-3.5 py-2.5 font-mono text-xs"
              />
            </div>
          </div>

          <div>
            <div
              className="mb-2 text-xs font-medium"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Target Precision
            </div>
            <PrecisionPicker value={quant} onChange={setQuant} compact />
          </div>

          <div className="pt-1">
            <Button
              variant="primary"
              className="w-full"
              onClick={handleLoadVision}
              disabled={loadingModel}
            >
              {loadingModel ? <M3CircularProgress /> : <VisionIcon className="h-4 w-4" />}
              <span>{loadingModel ? 'Loading Vision Model...' : 'Load Vision Model'}</span>
            </Button>
          </div>

          {visionModels.length > 0 && (
            <div
              className="space-y-2.5 border-t pt-4"
              style={{ borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 50%, transparent)' }}
            >
              <div
                className="font-mono text-[10.5px] font-semibold tracking-wider uppercase"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Active Vision Registry
              </div>
              {visionModels.map((vm) => (
                <div
                  key={vm.id}
                  style={{ backgroundColor: 'var(--md-sys-color-surface-container-lowest)' }}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3 text-xs"
                >
                  <span className="font-mono font-semibold">{vm.id}</span>
                  <div className="flex flex-wrap gap-1.5">
                    <Badge>{vm.arch}</Badge>
                    <Badge tone="warn">{vm.precision}</Badge>
                    <Badge>
                      {vm.image_size}×{vm.image_size} · {vm.output_dim}d
                    </Badge>
                  </div>
                </div>
              ))}
            </div>
          )}
        </MagicBentoCard>

        <MagicBentoCard className="min-w-0 space-y-5 p-6">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">2. Compute Image Embedding</h2>
            {selectedFile && (
              <Button
                size="sm"
                variant="text"
                onClick={() => setSelectedFile(null)}
              >
                <CloseIcon className="h-3.5 w-3.5" />
                Clear
              </Button>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const f = e.dataTransfer.files[0];
              if (f) setSelectedFile(f);
            }}
            style={{
              backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
              borderColor: dragOver
                ? 'var(--md-sys-color-primary)'
                : 'color-mix(in srgb, var(--md-sys-color-outline-variant) 70%, transparent)',
            }}
            className={cn(
              'flex flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition-colors',
              dragOver && 'opacity-90',
            )}
          >
            <input
              ref={fileInputRef}
              id="vision-file-input"
              type="file"
              accept="image/*"
              className="visually-hidden"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
            />
            {previewUrl ? (
              <img
                src={previewUrl}
                alt={selectedFile?.name ?? 'Selected image preview'}
                className="mb-3 h-28 w-28 rounded-2xl object-cover shadow-sm"
              />
            ) : (
              <ImageUploadIcon
                className="mb-2.5 h-7 w-7"
                style={{ color: 'var(--md-sys-color-primary)' }}
              />
            )}
            <div className="text-xs font-semibold">
              {selectedFile ? selectedFile.name : 'Drop PNG, JPG, or WebP image here'}
            </div>
            <p
              className="mt-1 text-[11px]"
              style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
            >
              Leave empty to run with a synthetic test gradient.
            </p>
            <div className="mt-4">
              <Button
                size="sm"
                variant="outlined"
                onClick={() => fileInputRef.current?.click()}
              >
                Choose Image File
              </Button>
            </div>
          </div>

          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex min-w-0 items-center gap-3.5">
              <canvas
                ref={canvasRef}
                width={224}
                height={224}
                style={{
                  backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                  borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 55%, transparent)',
                }}
                className="h-16 w-16 shrink-0 rounded-xl border object-contain"
              />
              <p
                className="text-xs leading-relaxed"
                style={{ color: 'var(--md-sys-color-on-surface-variant)' }}
              >
                Normalized client-side to <code className="font-mono">CHW [-1, 1]</code> and sent to{' '}
                <code className="font-mono">POST /v1/embeddings/image</code>.
              </p>
            </div>

            <Magnet strength={0.14} className="shrink-0">
              <Button variant="primary" onClick={handleEmbedImage} disabled={embedding}>
                {embedding ? <M3CircularProgress /> : <ImageUploadIcon className="h-4 w-4" />}
                <span>{embedding ? 'Embedding...' : 'Embed Image'}</span>
              </Button>
            </Magnet>
          </div>

          {output ? (
            <pre
              className="overflow-x-auto rounded-xl border p-4 font-mono text-xs leading-relaxed"
              style={{
                backgroundColor: 'var(--md-sys-color-surface-container-lowest)',
                borderColor: 'color-mix(in srgb, var(--md-sys-color-outline-variant) 45%, transparent)',
              }}
            >
              {output}
            </pre>
          ) : (
            <EmptyState
              icon={VisionIcon}
              title="Awaiting Vision Inference"
              description="Load a vision checkpoint on the left, then embed an image or test gradient."
            />
          )}
        </MagicBentoCard>
      </div>
    </div>
  );
}
