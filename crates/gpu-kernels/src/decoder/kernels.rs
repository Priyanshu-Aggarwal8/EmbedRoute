use embedroute_core::KvCachePrecision;

use super::types::RowSampleMode;
use crate::bert::{WeightPrecision, select_matmul_shader, select_varlen_attention_shader_for};
use crate::{GpuContext, dispatch::CompiledKernel};

pub(super) struct DecoderKernels {
    pub(super) embed_lookup: CompiledKernel,
    pub(super) rms_norm: CompiledKernel,
    pub(super) residual_rms_norm_fused: CompiledKernel,
    pub(super) matmul_bias: CompiledKernel,
    pub(super) split_qkv_rope: CompiledKernel,
    pub(super) attention_varlen: CompiledKernel,
    pub(super) use_fa2_d64: bool,
    pub(super) reshape_and_cache: CompiledKernel,
    pub(super) attention_paged: CompiledKernel,
    pub(super) attention_paged_splitk: Option<CompiledKernel>,
    pub(super) attention_paged_splitk_reduce: Option<CompiledKernel>,
    pub(super) swiglu: CompiledKernel,
    pub(super) argmax_vocab: CompiledKernel,
    pub(super) sample_gumbel: CompiledKernel,
    pub(super) sample_masked: CompiledKernel,
}

impl DecoderKernels {
    pub(super) fn new(
        ctx: &GpuContext,
        precision: WeightPrecision,
        kv_precision: KvCachePrecision,
        head_dim: usize,
    ) -> Self {
        let (reshape_shader, paged_shader) = match kv_precision {
            KvCachePrecision::F32 => (
                wgpu::include_wgsl!("../shaders/reshape_and_cache.wgsl"),
                wgpu::include_wgsl!("../shaders/attention_paged.wgsl"),
            ),
            KvCachePrecision::F16 => (
                wgpu::include_wgsl!("../shaders/reshape_and_cache_f16.wgsl"),
                wgpu::include_wgsl!("../shaders/attention_paged_f16.wgsl"),
            ),
        };
        Self {
            embed_lookup: CompiledKernel::new(
                ctx,
                "dec-embed-lookup",
                wgpu::include_wgsl!("../shaders/nomic_embed_lookup_varlen.wgsl"),
            ),
            rms_norm: CompiledKernel::new(
                ctx,
                "dec-rms-norm",
                wgpu::include_wgsl!("../shaders/rms_norm.wgsl"),
            ),
            residual_rms_norm_fused: CompiledKernel::new(
                ctx,
                "dec-res-rms-fused",
                wgpu::include_wgsl!("../shaders/residual_rms_norm_fused.wgsl"),
            ),
            matmul_bias: CompiledKernel::new(
                ctx,
                "dec-matmul-bias",
                select_matmul_shader(ctx, precision),
            ),
            split_qkv_rope: CompiledKernel::new(
                ctx,
                "dec-split-qkv-rope",
                wgpu::include_wgsl!("../shaders/split_qkv_rope_varlen.wgsl"),
            ),
            attention_varlen: {
                let (attn_shader, _) = select_varlen_attention_shader_for(ctx, precision, head_dim);
                CompiledKernel::new(ctx, "dec-attn-varlen", attn_shader)
            },
            use_fa2_d64: select_varlen_attention_shader_for(ctx, precision, head_dim).1,
            reshape_and_cache: CompiledKernel::new(ctx, "dec-reshape-and-cache", reshape_shader),
            attention_paged: CompiledKernel::new(ctx, "dec-attn-paged", paged_shader),
            attention_paged_splitk: (kv_precision == KvCachePrecision::F32).then(|| {
                CompiledKernel::new(
                    ctx,
                    "dec-attn-paged-splitk",
                    wgpu::include_wgsl!("../shaders/attention_paged_splitk.wgsl"),
                )
            }),
            attention_paged_splitk_reduce: (kv_precision == KvCachePrecision::F32).then(|| {
                CompiledKernel::new(
                    ctx,
                    "dec-attn-paged-splitk-reduce",
                    wgpu::include_wgsl!("../shaders/attention_paged_splitk_reduce.wgsl"),
                )
            }),
            swiglu: CompiledKernel::new(
                ctx,
                "dec-swiglu",
                wgpu::include_wgsl!("../shaders/swiglu.wgsl"),
            ),
            argmax_vocab: CompiledKernel::new(
                ctx,
                "dec-argmax-vocab",
                wgpu::include_wgsl!("../shaders/argmax_vocab.wgsl"),
            ),
            sample_gumbel: CompiledKernel::new(
                ctx,
                "dec-sample-gumbel",
                wgpu::include_wgsl!("../shaders/sample_gumbel.wgsl"),
            ),
            sample_masked: CompiledKernel::new(
                ctx,
                "dec-sample-masked",
                wgpu::include_wgsl!("../shaders/sample_masked.wgsl"),
            ),
        }
    }
}

pub(super) struct LayerKvBuffers {
    pub(super) k_cache: wgpu::Buffer,
    pub(super) v_cache: wgpu::Buffer,
}

pub(super) struct DecoderLayerBindGroups {
    pub(super) qkv: wgpu::BindGroup,
    pub(super) split_qkv_rope: wgpu::BindGroup,
    pub(super) reshape_and_cache: wgpu::BindGroup,
    pub(super) attn_varlen: wgpu::BindGroup,
    pub(super) attn_paged: wgpu::BindGroup,
    pub(super) attn_splitk: Option<wgpu::BindGroup>,
    pub(super) attn_splitk_reduce: Option<wgpu::BindGroup>,
    pub(super) attn_o: wgpu::BindGroup,
    pub(super) attn_res_ffn_norm: wgpu::BindGroup,
    pub(super) ffn_gate: wgpu::BindGroup,
    pub(super) ffn_up: wgpu::BindGroup,
    pub(super) ffn_swiglu: wgpu::BindGroup,
    pub(super) ffn_down: wgpu::BindGroup,
    pub(super) ffn_res_next_norm: wgpu::BindGroup,
}

pub(super) struct PrefillStepRequest<'a> {
    pub(super) tokens: &'a [u32],
    pub(super) block_table: &'a [usize],
    pub(super) trailing_rows: usize,
    pub(super) emit_lm_head: bool,
    pub(super) sample_modes: &'a [RowSampleMode],
}

pub(super) struct PagedSubchunkRequest<'a> {
    pub(super) tokens: &'a [u32],
    pub(super) start_pos: usize,
    pub(super) block_table: &'a [usize],
    pub(super) emit_lm_head: bool,
    pub(super) sample_mode: RowSampleMode,
}

pub(super) fn buffer_dummy_bg(ctx: &GpuContext) -> wgpu::BindGroup {
    let layout = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dec-dummy-layout"),
            entries: &[],
        });
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dec-dummy-bg"),
        layout: &layout,
        entries: &[],
    })
}
