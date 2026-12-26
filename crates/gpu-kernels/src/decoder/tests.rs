use super::*;
use embedroute_core::{ModernBertLayerWeights, PoolingStrategy};

fn zeros(dims: &[usize]) -> Tensor {
    Tensor::zeros(TensorShape::new(dims.to_vec()).unwrap())
}

fn sample_causal_weights(max_seq_len: usize) -> ModernBertWeights {
    let h = 16;
    let kv_heads = 2;
    let heads = 4;
    let head_dim = h / heads;
    let kv_h = kv_heads * head_dim;
    let inter = 32;
    let det = |dims: &[usize], seed: f32| -> Tensor {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.173 + seed).sin()) * 0.15)
            .collect();
        Tensor::new(data, TensorShape::new(dims.to_vec()).unwrap()).unwrap()
    };
    ModernBertWeights {
        config: ModernBertConfig {
            vocab_size: 32,
            hidden_size: h,
            num_hidden_layers: 2,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            intermediate_size: inter,
            max_seq_len,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::LastToken,
            is_causal: true,
        },
        word_embeddings: det(&[32, h], 0.1),
        final_norm_w: Tensor::new(vec![1.0; h], TensorShape::new(vec![h]).unwrap()).unwrap(),
        lm_head_w: None,
        layers: (0..2)
            .map(|li| {
                let s = (li + 1) as f32;
                ModernBertLayerWeights {
                    attn_norm_w: Tensor::new(vec![1.0; h], TensorShape::new(vec![h]).unwrap())
                        .unwrap(),
                    w_q: det(&[h, h], s + 0.2),
                    b_q: zeros(&[h]),
                    w_k: det(&[h, kv_h], s + 0.3),
                    b_k: zeros(&[kv_h]),
                    w_v: det(&[h, kv_h], s + 0.4),
                    b_v: zeros(&[kv_h]),
                    w_o: det(&[h, h], s + 0.5),
                    b_o: zeros(&[h]),
                    ffn_norm_w: Tensor::new(vec![1.0; h], TensorShape::new(vec![h]).unwrap())
                        .unwrap(),
                    w_gate: det(&[h, inter], s + 0.6),
                    b_gate: zeros(&[inter]),
                    w_up: det(&[h, inter], s + 0.7),
                    b_up: zeros(&[inter]),
                    w_down: det(&[inter, h], s + 0.8),
                    b_down: zeros(&[h]),
                }
            })
            .collect(),
    }
}

#[test]
fn chunked_prefill_matches_single_shot_logits() {
    let weights = sample_causal_weights(32);
    let ctx = GpuContext::new().expect("GPU context required");
    let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");
    let prompt = vec![1_u32, 4, 7, 11, 15, 2, 9, 13, 18, 5, 8];

    let expected = decoder.next_token_logits_gpu(&ctx, &prompt).unwrap();
    let mut state = decoder.begin_prefill_chunk_for_scheduler(&prompt).unwrap();
    let mut got = None;
    while got.is_none() {
        got = decoder
            .step_prefill_chunk_for_scheduler(&ctx, &mut state, 4, RowSampleMode::HostLogits)
            .unwrap();
    }
    let Some(RowOutput::Logits(actual)) = got else {
        panic!("expected logits from final chunk");
    };
    assert_eq!(actual.len(), expected.len());
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff <= 1e-4, "chunked prefill max_diff={max_diff}");
    decoder
        .finish_slot_for_scheduler(state.slot, false)
        .unwrap();
}

#[test]
fn mixed_argmax_and_isolated_slot_failure_preserve_healthy_slots() {
    let weights = sample_causal_weights(32);
    let ctx = GpuContext::new().expect("GPU context required");
    let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");

    let mut s0 = decoder
        .begin_prefill_chunk_for_scheduler(&[1, 2, 3])
        .unwrap();
    let mut s1 = decoder
        .begin_prefill_chunk_for_scheduler(&[4, 5, 6])
        .unwrap();
    let mut s2 = decoder
        .begin_prefill_chunk_for_scheduler(&[7, 8, 9])
        .unwrap();
    let _ = decoder
        .step_prefill_chunk_for_scheduler(&ctx, &mut s0, 16, RowSampleMode::Argmax)
        .unwrap()
        .unwrap();
    let _ = decoder
        .step_prefill_chunk_for_scheduler(&ctx, &mut s1, 16, RowSampleMode::HostLogits)
        .unwrap()
        .unwrap();
    let _ = decoder
        .step_prefill_chunk_for_scheduler(&ctx, &mut s2, 16, RowSampleMode::Argmax)
        .unwrap()
        .unwrap();

    s0.slot.next_token_pending = Some(10);
    s1.slot.next_token_pending = Some(11);
    s2.slot.next_token_pending = None;

    let mut slots = vec![s0.slot, s1.slot, s2.slot];
    let outcome = decoder
        .step_batch_isolated_for_scheduler(
            &ctx,
            &mut slots,
            &[
                RowSampleMode::Argmax,
                RowSampleMode::HostLogits,
                RowSampleMode::Argmax,
            ],
        )
        .unwrap();

    assert_eq!(outcome.failed.len(), 1);
    assert_eq!(outcome.failed[0].0, 2);
    assert_eq!(outcome.outputs.len(), 2);
    assert!(matches!(outcome.outputs[0], (0, RowOutput::Argmax(_))));
    match &outcome.outputs[1] {
        (1, RowOutput::Logits(v)) => assert_eq!(v.len(), weights.config.vocab_size),
        other => panic!("expected logits for slot 1, got {other:?}"),
    }
    decoder
        .finish_slot_for_scheduler(slots[0].clone(), false)
        .unwrap();
    decoder
        .finish_slot_for_scheduler(slots[1].clone(), false)
        .unwrap();
}

#[test]
fn splitk_paged_decode_and_gumbel_sampling_match_expected() {
    let weights = sample_causal_weights(32);
    let ctx = GpuContext::new().expect("GPU context required");
    let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");

    let prompt: Vec<u32> = (0..18).map(|i| (i % 30) as u32).collect();
    let mut s_std = decoder.begin_prefill_chunk_for_scheduler(&prompt).unwrap();
    let _ = decoder
        .step_prefill_chunk_for_scheduler(&ctx, &mut s_std, 32, RowSampleMode::HostLogits)
        .unwrap()
        .unwrap();
    s_std.slot.next_token_pending = Some(5);

    let mut s_sk = decoder.begin_prefill_chunk_for_scheduler(&prompt).unwrap();
    let _ = decoder
        .step_prefill_chunk_for_scheduler(&ctx, &mut s_sk, 32, RowSampleMode::HostLogits)
        .unwrap()
        .unwrap();
    s_sk.slot.next_token_pending = Some(5);

    let mut std_slots = vec![s_std.slot];
    let std_out = decoder
        .step_batch_isolated_for_scheduler(&ctx, &mut std_slots, &[RowSampleMode::HostLogits])
        .unwrap();
    let RowOutput::Logits(std_logits) = &std_out.outputs[0].1 else {
        panic!("expected logits");
    };

    {
        let mut session = decoder.session.lock().unwrap();
        session.splitk_min_ctx = 1;
        session.splitk_splits = 4;
    }
    let mut sk_slots = vec![s_sk.slot];
    let sk_out = decoder
        .step_batch_isolated_for_scheduler(&ctx, &mut sk_slots, &[RowSampleMode::HostLogits])
        .unwrap();
    let RowOutput::Logits(sk_logits) = &sk_out.outputs[0].1 else {
        panic!("expected splitk logits");
    };
    let max_diff = std_logits
        .iter()
        .zip(sk_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff <= 1e-4, "splitk vs paged max_diff={max_diff}");

    let gumbel_mode = RowSampleMode::GumbelTemp {
        inv_temp: 1.0 / 0.8,
        seed: 42,
        step: 3,
    };
    sk_slots[0].next_token_pending = Some(7);
    let gumbel_out = decoder
        .step_batch_isolated_for_scheduler(&ctx, &mut sk_slots, &[gumbel_mode])
        .unwrap();
    match &gumbel_out.outputs[0].1 {
        RowOutput::Argmax(tok) => assert!((*tok as usize) < weights.config.vocab_size),
        other => panic!("expected u32 token from GPU gumbel sampling, got {other:?}"),
    }

    let masked_mode = RowSampleMode::Masked {
        allow_bits: Some(vec![0b0000_0100_u32]),
        seen_bits: Some(vec![0b0000_0001_u32]),
        inv_temp: None,
        rep_penalty: 1.5,
        seed: 9,
        step: 0,
    };
    sk_slots[0].next_token_pending = Some(7);
    let masked_out = decoder
        .step_batch_isolated_for_scheduler(&ctx, &mut sk_slots, &[masked_mode])
        .unwrap();
    assert!(matches!(&masked_out.outputs[0].1, RowOutput::Argmax(2)));

    let stats = decoder.kv_pool_stats().unwrap();
    assert!(stats.total_pages >= 16);
    assert!(stats.used_pages >= 2);
    decoder
        .finish_slot_for_scheduler(std_slots.pop().unwrap(), false)
        .unwrap();
    decoder
        .finish_slot_for_scheduler(sk_slots.pop().unwrap(), false)
        .unwrap();
}

#[test]
fn memory_breakdown_reports_weights_kv_and_scratch() {
    let h = 16;
    let kv_heads = 2;
    let heads = 4;
    let head_dim = h / heads;
    let kv_h = kv_heads * head_dim;
    let inter = 32;
    let max_seq_len = 16;
    let weights = ModernBertWeights {
        config: ModernBertConfig {
            vocab_size: 32,
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            intermediate_size: inter,
            max_seq_len,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            pooling: PoolingStrategy::LastToken,
            is_causal: true,
        },
        word_embeddings: zeros(&[32, h]),
        final_norm_w: zeros(&[h]),
        lm_head_w: None,
        layers: vec![ModernBertLayerWeights {
            attn_norm_w: zeros(&[h]),
            w_q: zeros(&[h, h]),
            b_q: zeros(&[h]),
            w_k: zeros(&[h, kv_h]),
            b_k: zeros(&[kv_h]),
            w_v: zeros(&[h, kv_h]),
            b_v: zeros(&[kv_h]),
            w_o: zeros(&[h, h]),
            b_o: zeros(&[h]),
            ffn_norm_w: zeros(&[h]),
            w_gate: zeros(&[h, inter]),
            b_gate: zeros(&[inter]),
            w_up: zeros(&[h, inter]),
            b_up: zeros(&[inter]),
            w_down: zeros(&[inter, h]),
            b_down: zeros(&[h]),
        }],
    };

    let ctx = GpuContext::new().expect("GPU context required");
    let decoder = GpuCausalDecoder::from_weights(&ctx, &weights).expect("decoder init");
    let bd = decoder.memory_breakdown();

    let num_pages = (max_seq_len.div_ceil(KV_PAGE_SIZE).max(1) * 4).max(16);
    let expected_cache_bytes = (num_pages * kv_heads * KV_PAGE_SIZE * head_dim * 4) as u64;
    let expected_kv_bytes = 2 * weights.layers.len() as u64 * expected_cache_bytes;

    assert!(bd.weight_bytes > 0);
    assert_eq!(bd.weight_bytes, decoder.weight_bytes());
    assert_eq!(bd.kv_cache_bytes, expected_kv_bytes);
    assert!(bd.kv_cache_bytes > 0);
    assert!(bd.scratch_bytes > 0);
    assert_eq!(
        bd.peak_vram_estimate_bytes(),
        (bd.weight_bytes as u64)
            .saturating_add(bd.scratch_bytes)
            .saturating_add(bd.kv_cache_bytes)
    );
}
