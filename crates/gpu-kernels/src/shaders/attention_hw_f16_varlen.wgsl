enable f16;

const WG_SIZE: u32 = 64u;
const TILE_D: u32 = 32u;
const STRIDE_D: u32 = 33u;

struct Params {
    total_tokens: u32,
    hidden_size: u32,
    num_heads: u32,
    head_dim: u32,
    is_causal: u32,
    num_kv_heads: u32,
    kv_hidden: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> cu_seqlens: array<u32>;
@group(0) @binding(5) var<storage, read> token_seq_idx: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

var<workgroup> wg_q: array<f16, 256>;
var<workgroup> wg_scores: array<f32, 64>;
var<workgroup> wg_red: array<f32, 64>;
var<workgroup> wg_out: array<f32, 256>;
var<workgroup> wg_kv: array<f16, 2112>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let qi = wid.x;
    let h = wid.y;
    let tid = lid.x;
    let head_offset = h * params.head_dim;
    let kv_heads = select(params.num_heads, params.num_kv_heads, params.num_kv_heads > 0u);
    let kv_stride = select(params.hidden_size, params.kv_hidden, params.kv_hidden > 0u);
    let kv_h = h / (params.num_heads / kv_heads);
    let kv_head_offset = kv_h * params.head_dim;
    let seq_id = token_seq_idx[qi];
    let k_start = cu_seqlens[seq_id];
    let k_end = cu_seqlens[seq_id + 1u];
    let eff_end = select(k_end, min(k_end, qi + 1u), params.is_causal != 0u);
    let q_base = qi * params.hidden_size + head_offset;
    let scale = inverseSqrt(f32(params.head_dim));

    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        wg_q[d] = f16(q[q_base + d]);
        wg_out[d] = 0.0;
    }
    var running_m: f32 = -1e30;
    var running_l: f32 = 0.0;
    workgroupBarrier();

    for (var tile_start: u32 = k_start; tile_start < eff_end; tile_start = tile_start + WG_SIZE) {
        let tile_count = min(WG_SIZE, eff_end - tile_start);
        let ki = tile_start + tid;
        let key_valid = ki < eff_end;
        var dot: f32 = 0.0;

        for (var d_start: u32 = 0u; d_start < params.head_dim; d_start = d_start + TILE_D) {
            let chunk_d = min(TILE_D, params.head_dim - d_start);
            let total_elems = tile_count * chunk_d;
            for (var idx: u32 = tid; idx < total_elems; idx = idx + WG_SIZE) {
                let tok = idx / chunk_d;
                let dl = idx % chunk_d;
                let k_tok = tile_start + tok;
                wg_kv[tok * STRIDE_D + dl] = f16(k[k_tok * kv_stride + kv_head_offset + d_start + dl]);
            }
            workgroupBarrier();

            if (key_valid) {
                let row_off = tid * STRIDE_D;
                for (var dl: u32 = 0u; dl < chunk_d; dl = dl + 1u) {
                    dot = dot + f32(wg_q[d_start + dl]) * f32(wg_kv[row_off + dl]);
                }
            }
            workgroupBarrier();
        }

        let score = select(-1e30, dot * scale, key_valid);
        wg_scores[tid] = score;
        wg_red[tid] = score;
        workgroupBarrier();

        for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
            if (tid < stride) {
                wg_red[tid] = max(wg_red[tid], wg_red[tid + stride]);
            }
            workgroupBarrier();
        }
        let tile_max = wg_red[0];
        let m_new = max(running_m, tile_max);
        workgroupBarrier();

        var p: f32 = 0.0;
        if (key_valid) {
            p = exp(score - m_new);
        }
        wg_scores[tid] = p;
        wg_red[tid] = p;
        workgroupBarrier();

        for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
            if (tid < stride) {
                wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
            }
            workgroupBarrier();
        }
        let tile_l = wg_red[0];
        let alpha = select(exp(running_m - m_new), 0.0, running_m < -1e20);

        for (var d_start: u32 = 0u; d_start < params.head_dim; d_start = d_start + TILE_D) {
            let chunk_d = min(TILE_D, params.head_dim - d_start);
            let total_elems = tile_count * chunk_d;
            for (var idx: u32 = tid; idx < total_elems; idx = idx + WG_SIZE) {
                let tok = idx / chunk_d;
                let dl = idx % chunk_d;
                let v_tok = tile_start + tok;
                wg_kv[tok * STRIDE_D + dl] = f16(v[v_tok * kv_stride + kv_head_offset + d_start + dl]);
            }
            workgroupBarrier();

            if (tid < chunk_d) {
                let d = d_start + tid;
                var acc = wg_out[d] * alpha;
                for (var j: u32 = 0u; j < tile_count; j = j + 1u) {
                    let w = wg_scores[j];
                    if (w > 0.0) {
                        acc = acc + w * f32(wg_kv[j * STRIDE_D + tid]);
                    }
                }
                wg_out[d] = acc;
            }
            workgroupBarrier();
        }

        running_m = m_new;
        running_l = running_l * alpha + tile_l;
        workgroupBarrier();
    }

    let inv_l = select(1.0 / running_l, 0.0, running_l <= 0.0);
    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        out[q_base + d] = wg_out[d] * inv_l;
    }
}
