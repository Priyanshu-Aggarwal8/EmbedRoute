use std::sync::Arc;

use embedroute_core::VitWeights;
use embedroute_gpu::{GpuContext, GpuVitModel, WeightPrecision};
use embedroute_router::RouterError;

enum VisionEngine {
    Gpu(Box<(Arc<GpuContext>, GpuVitModel)>),
    Cpu(Box<VitWeights>),
}

pub struct VisionEmbedder {
    engine: VisionEngine,
    model_name: String,
    precision_kind: &'static str,
    adapter_name: String,
    image_size: usize,
    patch_size: usize,
    num_channels: usize,
    seq_len: usize,
    dim: usize,
}

impl VisionEmbedder {
    pub fn from_vit_weights(
        weights: VitWeights,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
    ) -> Result<Self, RouterError> {
        Self::from_vit_weights_with_adapter(weights, model_name, precision, force_cpu, None)
    }

    pub fn from_vit_weights_with_adapter(
        weights: VitWeights,
        model_name: impl Into<String>,
        precision: WeightPrecision,
        force_cpu: bool,
        adapter_selector: Option<&str>,
    ) -> Result<Self, RouterError> {
        let image_size = weights.config.image_size;
        let patch_size = weights.config.patch_size;
        let num_channels = weights.config.num_channels;
        let seq_len = weights.config.seq_len();
        let dim = weights.output_dim();
        let model_name = model_name.into();
        if force_cpu {
            return Ok(Self {
                engine: VisionEngine::Cpu(Box::new(weights)),
                model_name,
                precision_kind: "cpu_f32",
                adapter_name: "cpu_reference".to_string(),
                image_size,
                patch_size,
                num_channels,
                seq_len,
                dim,
            });
        }
        let env_selector = std::env::var("EMBEDROUTE_ADAPTER").ok();
        let effective_selector = adapter_selector
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_selector.as_deref());
        let ctx = Arc::new(
            GpuContext::from_adapter_selector(effective_selector)
                .map_err(|e| RouterError::EmbedFailed(e.to_string()))?,
        );
        let gpu = GpuVitModel::from_weights_with_precision(&ctx, &weights, precision)
            .map_err(|e| RouterError::EmbedFailed(e.to_string()))?;
        let precision_kind = match gpu.precision {
            WeightPrecision::F32 => "f32",
            WeightPrecision::F16Packed => "f16_packed",
            WeightPrecision::F16Auto => "f16_hw",
            WeightPrecision::I8Packed => "i8_packed",
            WeightPrecision::I4Packed => "i4_packed",
            WeightPrecision::Q4K => "q4_k",
        };
        let adapter_name = format!("{} ({:?})", ctx.adapter_info.name, ctx.adapter_info.backend);
        Ok(Self {
            engine: VisionEngine::Gpu(Box::new((ctx, gpu))),
            model_name,
            precision_kind,
            adapter_name,
            image_size,
            patch_size,
            num_channels,
            seq_len,
            dim,
        })
    }

    pub fn embed_image(&self, pixels_chw: &[f32]) -> Result<Vec<f32>, RouterError> {
        match &self.engine {
            VisionEngine::Gpu(inner) => {
                let (ctx, model) = &**inner;
                model
                    .forward_image(ctx, pixels_chw)
                    .map_err(|e| RouterError::EmbedFailed(e.to_string()))
            }
            VisionEngine::Cpu(weights) => weights
                .forward_image_cpu(pixels_chw)
                .map_err(|e| RouterError::EmbedFailed(e.to_string())),
        }
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn arch_kind(&self) -> &'static str {
        "vit"
    }

    pub fn precision_kind(&self) -> &'static str {
        self.precision_kind
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn image_size(&self) -> usize {
        self.image_size
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn num_channels(&self) -> usize {
        self.num_channels
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn output_dim(&self) -> usize {
        self.dim
    }
}
