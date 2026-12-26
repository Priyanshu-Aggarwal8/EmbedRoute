use std::ops::Range;
use std::sync::Arc;

use embedroute_core::{
    CoreError, ModernBertConfig, ModernBertWeights, SamplingParams, Tensor, TensorShape,
    sample_next_token_with_history,
};

use crate::bert::{
    LayerNormParams, MAX_WG_1D, MatmulParams, U32PairParams, WeightPrecision, concat_qkv_weights,
    select_matmul_shader, select_varlen_attention_shader_for, upload_linear_and_bias,
    varlen_attention_workgroups,
};
use crate::kernels::attention::AttentionParams;
use crate::modernbert::{GpuModernLayerWeights, RopeParams};
use crate::{GpuContext, GpuError, buffer, dispatch::CompiledKernel};

const WG_64: u32 = 64;

struct ShardKernels {
    embed_lookup: CompiledKernel,
    rms_norm: CompiledKernel,
    residual_rms_norm_fused: CompiledKernel,
    matmul_bias: CompiledKernel,
    split_qkv_rope: CompiledKernel,
    attention_varlen: CompiledKernel,
    use_fa2_d64: bool,
    swiglu: CompiledKernel,
}

impl ShardKernels {
    fn new(ctx: &GpuContext, precision: WeightPrecision, head_dim: usize) -> Self {
        let (attn_shader, use_fa2_d64) =
            select_varlen_attention_shader_for(ctx, precision, head_dim);
        Self {
            embed_lookup: CompiledKernel::new(
                ctx,
                "pipe-embed",
                wgpu::include_wgsl!("shaders/nomic_embed_lookup_varlen.wgsl"),
            ),
            rms_norm: CompiledKernel::new(
                ctx,
                "pipe-rms-norm",
                wgpu::include_wgsl!("shaders/rms_norm.wgsl"),
            ),
            residual_rms_norm_fused: CompiledKernel::new(
                ctx,
                "pipe-res-rms-fused",
                wgpu::include_wgsl!("shaders/residual_rms_norm_fused.wgsl"),
            ),
            matmul_bias: CompiledKernel::new(ctx, "pipe-mm", select_matmul_shader(ctx, precision)),
            split_qkv_rope: CompiledKernel::new(
                ctx,
                "pipe-split-rope",
                wgpu::include_wgsl!("shaders/split_qkv_rope_varlen.wgsl"),
            ),
            attention_varlen: CompiledKernel::new(ctx, "pipe-attn", attn_shader),
            use_fa2_d64,
            swiglu: CompiledKernel::new(
                ctx,
                "pipe-swiglu",
                wgpu::include_wgsl!("shaders/swiglu.wgsl"),
            ),
        }
    }
}

pub struct PipelineShard {
    ctx: Arc<GpuContext>,
    layer_range: Range<usize>,
    is_first: bool,
    is_last: bool,
    kernels: ShardKernels,
    word_embeddings: Option<wgpu::Buffer>,
    zero_type_embeddings: Option<wgpu::Buffer>,
    final_norm_w: wgpu::Buffer,
    lm_head: Option<(wgpu::Buffer, wgpu::Buffer)>,
    layers: Vec<GpuModernLayerWeights>,
}

impl PipelineShard {
    pub fn layer_range(&self) -> &Range<usize> {
        &self.layer_range
    }

    pub fn adapter_name(&self) -> &str {
        &self.ctx.adapter_info.name
    }
}

pub struct PipelineCausalDecoder {
    config: ModernBertConfig,
    precision: WeightPrecision,
    shards: Vec<PipelineShard>,
}

impl PipelineCausalDecoder {
    pub fn from_weights(
        ctxs: &[Arc<GpuContext>],
        weights: &ModernBertWeights,
        precision: WeightPrecision,
    ) -> Result<Self, GpuError> {
        weights.config.validate()?;
        if !weights.config.is_causal {
            return Err(CoreError::InvalidConfig(
                "PipelineCausalDecoder requires is_causal=true config".to_string(),
            )
            .into());
        }
        if ctxs.is_empty() {
            return Err(CoreError::InvalidConfig(
                "PipelineCausalDecoder requires at least one GPU context".to_string(),
            )
            .into());
        }

        let total_layers = weights.layers.len();
        let active_shards = ctxs.len().min(total_layers.max(1));
        let base_count = total_layers / active_shards;
        let rem = total_layers % active_shards;

        let mut shards = Vec::with_capacity(active_shards);
        let mut cursor = 0_usize;
        for (idx, ctx) in ctxs.iter().take(active_shards).enumerate() {
            let count = base_count + usize::from(idx < rem);
            let range = cursor..(cursor + count);
            cursor += count;
            let is_first = idx == 0;
            let is_last = idx + 1 == active_shards;

            let head_dim = weights.config.hidden_size / weights.config.num_attention_heads;
            let kernels = ShardKernels::new(ctx, precision, head_dim);
            let h = weights.config.hidden_size;
            let (word_embeddings, zero_type_embeddings) = if is_first {
                (
                    Some(buffer::storage_read_f32(
                        ctx,
                        "pipe-word-emb",
                        weights.word_embeddings.as_slice(),
                    )),
                    Some(buffer::storage_read_f32(
                        ctx,
                        "pipe-type-zero",
                        &vec![0.0_f32; h],
                    )),
                )
            } else {
                (None, None)
            };

            let final_norm_w =
                buffer::storage_read_f32(ctx, "pipe-final-nw", weights.final_norm_w.as_slice());
            let lm_head = if is_last {
                let lm_tensor = weights.effective_lm_head()?;
                let lm_bias = Tensor::new(
                    vec![0.0_f32; weights.config.vocab_size],
                    TensorShape::new(vec![weights.config.vocab_size])?,
                )?;
                let (w, b, _) = upload_linear_and_bias(
                    ctx,
                    "pipe-lm-w",
                    "pipe-lm-b",
                    &lm_tensor,
                    &lm_bias,
                    precision,
                )?;
                Some((w, b))
            } else {
                None
            };

            let mut layers = Vec::with_capacity(range.len());
            for (local_i, layer) in weights.layers[range.clone()].iter().enumerate() {
                let (wqkv_t, bqkv_t) = concat_qkv_weights(
                    &layer.w_q, &layer.w_k, &layer.w_v, &layer.b_q, &layer.b_k, &layer.b_v,
                )?;
                let (w_qkv, b_qkv, _) = upload_linear_and_bias(
                    ctx,
                    &format!("pipe-s{idx}-l{local_i}-wqkv"),
                    &format!("pipe-s{idx}-l{local_i}-bqkv"),
                    &wqkv_t,
                    &bqkv_t,
                    precision,
                )?;
                let (w_o, b_o, _) = upload_linear_and_bias(
                    ctx,
                    &format!("pipe-s{idx}-l{local_i}-wo"),
                    &format!("pipe-s{idx}-l{local_i}-bo"),
                    &layer.w_o,
                    &layer.b_o,
                    precision,
                )?;
                let (w_gate, b_gate, _) = upload_linear_and_bias(
                    ctx,
                    &format!("pipe-s{idx}-l{local_i}-wg"),
                    &format!("pipe-s{idx}-l{local_i}-bg"),
                    &layer.w_gate,
                    &layer.b_gate,
                    precision,
                )?;
                let (w_up, b_up, _) = upload_linear_and_bias(
                    ctx,
                    &format!("pipe-s{idx}-l{local_i}-wu"),
                    &format!("pipe-s{idx}-l{local_i}-bu"),
                    &layer.w_up,
                    &layer.b_up,
                    precision,
                )?;
                let (w_down, b_down, _) = upload_linear_and_bias(
                    ctx,
                    &format!("pipe-s{idx}-l{local_i}-wd"),
                    &format!("pipe-s{idx}-l{local_i}-bd"),
                    &layer.w_down,
                    &layer.b_down,
                    precision,
                )?;
                layers.push(GpuModernLayerWeights {
                    attn_norm_w: buffer::storage_read_f32(
                        ctx,
                        &format!("pipe-s{idx}-l{local_i}-anw"),
                        layer.attn_norm_w.as_slice(),
                    ),
                    w_qkv,
                    b_qkv,
                    w_o,
                    b_o,
                    ffn_norm_w: buffer::storage_read_f32(
                        ctx,
                        &format!("pipe-s{idx}-l{local_i}-fnw"),
                        layer.ffn_norm_w.as_slice(),
                    ),
                    w_gate,
                    b_gate,
                    w_up,
                    b_up,
                    w_down,
                    b_down,
                });
            }

            shards.push(PipelineShard {
                ctx: ctx.clone(),
                layer_range: range,
                is_first,
                is_last,
                kernels,
                word_embeddings,
                zero_type_embeddings,
                final_norm_w,
                lm_head,
                layers,
            });
        }

        Ok(Self {
            config: weights.config.clone(),
            precision,
            shards,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn shards(&self) -> &[PipelineShard] {
        &self.shards
    }

    pub fn next_token_logits_gpu(&self, tokens: &[u32]) -> Result<Vec<f32>, GpuError> {
        if tokens.is_empty() || tokens.len() > self.config.max_seq_len {
            return Err(CoreError::InvalidConfig("invalid pipeline prompt length".into()).into());
        }
        let mut hidden_stream = Vec::new();
        for shard in &self.shards {
            hidden_stream = self.run_shard(shard, tokens, &hidden_stream)?;
            if shard.is_last {
                return Ok(hidden_stream);
            }
        }
        Err(CoreError::InvalidConfig("pipeline had no terminal shard".into()).into())
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        eos_token_id: Option<u32>,
    ) -> Result<Vec<u32>, GpuError> {
        let mut seq = prompt_ids.to_vec();
        let mut generated = Vec::new();
        for step in 0..sampling.max_tokens {
            if seq.len() >= self.config.max_seq_len {
                break;
            }
            let logits = self.next_token_logits_gpu(&seq)?;
            let next_id = sample_next_token_with_history(&logits, sampling, &seq, step);
            if Some(next_id) == eos_token_id {
                break;
            }
            generated.push(next_id);
            seq.push(next_id);
        }
        Ok(generated)
    }

    fn run_shard(
        &self,
        shard: &PipelineShard,
        tokens: &[u32],
        hidden_in: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let ctx = &shard.ctx;
        let seq_len_usize = tokens.len();
        let seq_len = seq_len_usize as u32;
        let hidden = self.config.hidden_size as u32;
        let inter = self.config.intermediate_size as u32;
        let vocab = self.config.vocab_size as u32;
        let heads = self.config.num_attention_heads as u32;
        let kv_heads = self.config.effective_kv_heads() as u32;
        let head_dim = hidden / heads;
        let kv_hidden = kv_heads * head_dim;
        let qkv_hidden = hidden + 2 * kv_hidden;

        let hidden_bytes = (seq_len_usize * self.config.hidden_size * 4) as u64;
        let kv_bytes = (seq_len_usize * kv_hidden as usize * 4) as u64;
        let qkv_bytes = (seq_len_usize * qkv_hidden as usize * 4) as u64;
        let inter_bytes = (seq_len_usize * self.config.intermediate_size * 4) as u64;

        let hidden_a = if shard.is_first {
            buffer::storage_rw_buffer(ctx, "pipe-ha", hidden_bytes)
        } else {
            buffer::storage_rw_buffer_init(ctx, "pipe-ha-in", hidden_in)
        };
        let hidden_b = buffer::storage_rw_buffer(ctx, "pipe-hb", hidden_bytes);
        let norm_buf = buffer::storage_rw_buffer(ctx, "pipe-norm", hidden_bytes);
        let qkv_buf = buffer::storage_rw_buffer(ctx, "pipe-qkv", qkv_bytes);
        let q_rot = buffer::storage_rw_buffer(ctx, "pipe-q-rot", hidden_bytes);
        let k_rot = buffer::storage_rw_buffer(ctx, "pipe-k-rot", kv_bytes);
        let v_buf = buffer::storage_rw_buffer(ctx, "pipe-v", kv_bytes);
        let attn_buf = buffer::storage_rw_buffer(ctx, "pipe-attn", hidden_bytes);
        let proj_buf = buffer::storage_rw_buffer(ctx, "pipe-proj", hidden_bytes);
        let gate_buf = buffer::storage_rw_buffer(ctx, "pipe-gate", inter_bytes);
        let up_buf = buffer::storage_rw_buffer(ctx, "pipe-up", inter_bytes);
        let ffn_mid = buffer::storage_rw_buffer(ctx, "pipe-mid", inter_bytes);

        let positions: Vec<u32> = (0..seq_len).collect();
        let seq_idx = vec![0_u32; seq_len_usize];
        let cu_seqlens = [0_u32, seq_len];
        let pos_buf = buffer::storage_read_u32(ctx, "pipe-pos", &positions);
        let seq_idx_buf = buffer::storage_read_u32(ctx, "pipe-seqidx", &seq_idx);
        let cu_buf = buffer::storage_read_u32(ctx, "pipe-cu", &cu_seqlens);

        let emb_params = buffer::uniform_buffer(
            ctx,
            "pipe-emb-p",
            &U32PairParams {
                a: seq_len,
                b: hidden,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let ln_params = buffer::uniform_buffer(
            ctx,
            "pipe-ln-p",
            &LayerNormParams {
                rows: seq_len,
                cols: hidden,
                eps: self.config.norm_eps,
                _pad: 0,
            },
        );
        let mm_qkv_p = buffer::uniform_buffer(
            ctx,
            "pipe-mm-qkv",
            &MatmulParams {
                m: seq_len,
                n: qkv_hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(qkv_hidden, hidden),
            },
        );
        let mm_hh_p = buffer::uniform_buffer(
            ctx,
            "pipe-mm-hh",
            &MatmulParams {
                m: seq_len,
                n: hidden,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(hidden, hidden),
            },
        );
        let mm_hi_p = buffer::uniform_buffer(
            ctx,
            "pipe-mm-hi",
            &MatmulParams {
                m: seq_len,
                n: inter,
                k: hidden,
                n_pairs: self.precision.matmul_n_pairs(inter, hidden),
            },
        );
        let mm_ih_p = buffer::uniform_buffer(
            ctx,
            "pipe-mm-ih",
            &MatmulParams {
                m: seq_len,
                n: hidden,
                k: inter,
                n_pairs: self.precision.matmul_n_pairs(hidden, inter),
            },
        );
        let rope_p = buffer::uniform_buffer(
            ctx,
            "pipe-rope-p",
            &RopeParams {
                seq_len,
                hidden_size: hidden,
                head_dim,
                base_theta: self.config.rope_theta,
                kv_hidden,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let attn_p = buffer::uniform_buffer(
            ctx,
            "pipe-attn-p",
            &AttentionParams {
                seq_len,
                hidden_size: hidden,
                num_heads: heads,
                head_dim,
                is_causal: 1,
                num_kv_heads: kv_heads,
                kv_hidden,
                _pad2: 0,
            },
        );
        let swiglu_p = buffer::uniform_buffer(
            ctx,
            "pipe-swiglu-p",
            &U32PairParams {
                a: seq_len * inter,
                b: 0,
                _pad0: 0,
                _pad1: 0,
            },
        );

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pipe-shard-run"),
            });

        if shard.is_first {
            let ids_buf = buffer::storage_read_u32(ctx, "pipe-ids", tokens);
            shard.kernels.embed_lookup.encode(
                ctx,
                &mut encoder,
                "pipe-embed",
                &[
                    &emb_params,
                    &ids_buf,
                    shard.word_embeddings.as_ref().unwrap(),
                    shard.zero_type_embeddings.as_ref().unwrap(),
                    &hidden_a,
                ],
                [hidden.div_ceil(WG_64), seq_len, 1],
            );
        }

        let init_norm_w = shard
            .layers
            .first()
            .map_or(&shard.final_norm_w, |l| &l.attn_norm_w);
        shard.kernels.rms_norm.encode(
            ctx,
            &mut encoder,
            "pipe-init-norm",
            &[&ln_params, &hidden_a, init_norm_w, &norm_buf],
            [seq_len, 1, 1],
        );

        let wg_split = [(hidden / 2).div_ceil(WG_64), seq_len, 1];
        let wg_mm_qkv = self.precision.matmul_workgroups(qkv_hidden, seq_len);
        let wg_mm_hh = self.precision.matmul_workgroups(hidden, seq_len);
        let wg_mm_hi = self.precision.matmul_workgroups(inter, seq_len);
        let wg_mm_ih = self.precision.matmul_workgroups(hidden, seq_len);
        let wg_i = [(seq_len * inter).div_ceil(WG_64).min(MAX_WG_1D), 1, 1];

        for (i, layer) in shard.layers.iter().enumerate() {
            let next_nw = shard
                .layers
                .get(i + 1)
                .map_or(&shard.final_norm_w, |l| &l.attn_norm_w);
            shard.kernels.matmul_bias.encode(
                ctx,
                &mut encoder,
                "pipe-qkv",
                &[&mm_qkv_p, &norm_buf, &layer.w_qkv, &layer.b_qkv, &qkv_buf],
                wg_mm_qkv,
            );
            shard.kernels.split_qkv_rope.encode(
                ctx,
                &mut encoder,
                "pipe-split-rope",
                &[&rope_p, &pos_buf, &qkv_buf, &q_rot, &k_rot, &v_buf],
                wg_split,
            );
            shard.kernels.attention_varlen.encode(
                ctx,
                &mut encoder,
                "pipe-attn",
                &[
                    &attn_p,
                    &q_rot,
                    &k_rot,
                    &v_buf,
                    &cu_buf,
                    &seq_idx_buf,
                    &attn_buf,
                ],
                varlen_attention_workgroups(shard.kernels.use_fa2_d64, seq_len, heads),
            );
            shard.kernels.matmul_bias.encode(
                ctx,
                &mut encoder,
                "pipe-attn-o",
                &[&mm_hh_p, &attn_buf, &layer.w_o, &layer.b_o, &proj_buf],
                wg_mm_hh,
            );
            shard.kernels.residual_rms_norm_fused.encode(
                ctx,
                &mut encoder,
                "pipe-res-attn",
                &[
                    &ln_params,
                    &hidden_a,
                    &proj_buf,
                    &layer.ffn_norm_w,
                    &hidden_b,
                    &norm_buf,
                ],
                [seq_len, 1, 1],
            );
            shard.kernels.matmul_bias.encode(
                ctx,
                &mut encoder,
                "pipe-gate",
                &[&mm_hi_p, &norm_buf, &layer.w_gate, &layer.b_gate, &gate_buf],
                wg_mm_hi,
            );
            shard.kernels.matmul_bias.encode(
                ctx,
                &mut encoder,
                "pipe-up",
                &[&mm_hi_p, &norm_buf, &layer.w_up, &layer.b_up, &up_buf],
                wg_mm_hi,
            );
            shard.kernels.swiglu.encode(
                ctx,
                &mut encoder,
                "pipe-swiglu",
                &[&swiglu_p, &gate_buf, &up_buf, &ffn_mid],
                wg_i,
            );
            shard.kernels.matmul_bias.encode(
                ctx,
                &mut encoder,
                "pipe-down",
                &[&mm_ih_p, &ffn_mid, &layer.w_down, &layer.b_down, &proj_buf],
                wg_mm_ih,
            );
            shard.kernels.residual_rms_norm_fused.encode(
                ctx,
                &mut encoder,
                "pipe-res-ffn",
                &[
                    &ln_params, &hidden_b, &proj_buf, next_nw, &hidden_a, &norm_buf,
                ],
                [seq_len, 1, 1],
            );
        }

        if let Some((lm_w, lm_b)) = &shard.lm_head {
            let row_bytes = (self.config.hidden_size * 4) as u64;
            let last_norm = buffer::storage_dst_buffer(ctx, "pipe-last-norm", row_bytes);
            let start_off = ((seq_len_usize - 1) * self.config.hidden_size * 4) as u64;
            encoder.copy_buffer_to_buffer(&norm_buf, start_off, &last_norm, 0, row_bytes);

            let mm_hv_p = buffer::uniform_buffer(
                ctx,
                "pipe-mm-hv",
                &MatmulParams {
                    m: 1,
                    n: vocab,
                    k: hidden,
                    n_pairs: self.precision.matmul_n_pairs(vocab, hidden),
                },
            );
            let logits_buf = buffer::storage_rw_buffer(ctx, "pipe-logits", (vocab * 4) as u64);
            shard.kernels.matmul_bias.encode(
                ctx,
                &mut encoder,
                "pipe-lm-head",
                &[&mm_hv_p, &last_norm, lm_w, lm_b, &logits_buf],
                self.precision.matmul_workgroups(vocab, 1),
            );
            ctx.queue.submit(Some(encoder.finish()));
            buffer::readback_f32(ctx, &logits_buf, self.config.vocab_size)
        } else {
            ctx.queue.submit(Some(encoder.finish()));
            buffer::readback_f32(ctx, &hidden_a, seq_len_usize * self.config.hidden_size)
        }
    }
}
