enable f16;

// FlashAttention-2 bidirectional/causal varlen kernel specialized for head_dim == 128
// (Llama-3, Mistral, E5-large/Qwen2-7B variants).
// Workgroup: (16, 16, 1) = 256 threads, BQ = 16 queries x BK = 16 keys.
// Dispatch: [ceil(total_tokens / 16), num_heads, 1].
// Shared memory: 4096 + 4096 + 1024 + 1024 = 10240 bytes (fits WebGPU 16 KiB limit).
// - Zero d_start chunking (full head_dim=128 loaded once for K and once for V)
// - 16x K/V global-memory reuse across 16 queries
// - Pure register vec4<f32> output accumulators (acc0, acc1 = 8 dims/thread)
// - 100% active lanes in Q@K^T (1 key/thread) and P@V (2 vec4s/thread)

const BQ: u32 = 16u;
const BK: u32 = 16u;
const D: u32 = 128u;
const D4: u32 = 32u;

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

var<workgroup> wg_q4: array<vec4<f16>, 512>;   // 16 * 32 vec4<f16> = 4096B
var<workgroup> wg_kv4: array<vec4<f16>, 512>;  // 16 * 32 vec4<f16> = 4096B
var<workgroup> wg_p: array<f32, 256>;          // 16 * 16 f32 = 1024B
var<workgroup> wg_red: array<f32, 256>;        // 16 * 16 f32 = 1024B

fn load_kv4_k(tile_start: u32, tile_count: u32, kv_stride: u32, kv_head_offset: u32, tid: u32) {
    // 256 threads load 512 vec4<f16> (2 each): tok = idx >> 5, d4 = idx & 31
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let idx = tid + i * 256u;
        let tok = idx >> 5u;
        let d4 = idx & 31u;
        if (tok < tile_count) {
            let base = (tile_start + tok) * kv_stride + kv_head_offset + d4 * 4u;
            wg_kv4[idx] = vec4<f16>(
                f16(k[base]),
                f16(k[base + 1u]),
                f16(k[base + 2u]),
                f16(k[base + 3u]),
            );
        }
    }
}

fn load_kv4_v(tile_start: u32, tile_count: u32, kv_stride: u32, kv_head_offset: u32, tid: u32) {
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let idx = tid + i * 256u;
        let tok = idx >> 5u;
        let d4 = idx & 31u;
        if (tok < tile_count) {
            let base = (tile_start + tok) * kv_stride + kv_head_offset + d4 * 4u;
            wg_kv4[idx] = vec4<f16>(
                f16(v[base]),
                f16(v[base + 1u]),
                f16(v[base + 2u]),
                f16(v[base + 3u]),
            );
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..15 (key col / d4 pair)
    let ty = lid.y; // 0..15 (query row in block)
    let tid = ty * 16u + tx;

    let qi_base = wid.x * BQ;
    let qi = qi_base + ty;
    let q_valid = qi < params.total_tokens;

    let h = wid.y;
    let head_offset = h * D;
    let kv_heads = select(params.num_heads, params.num_kv_heads, params.num_kv_heads > 0u);
    let kv_stride = select(params.hidden_size, params.kv_hidden, params.kv_hidden > 0u);
    let kv_h = h / (params.num_heads / kv_heads);
    let kv_head_offset = kv_h * D;
    let scale = 0.08838834764831843; // inverseSqrt(128.0)

    // Load Q[qi_base + qr, d4*4..+3] into wg_q4 (2 vec4<f16> per thread).
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let idx = tid + i * 256u;
        let qr = idx >> 5u;
        let d4 = idx & 31u;
        let gq = qi_base + qr;
        if (gq < params.total_tokens) {
            let qb = gq * params.hidden_size + head_offset + d4 * 4u;
            wg_q4[idx] = vec4<f16>(
                f16(q[qb]),
                f16(q[qb + 1u]),
                f16(q[qb + 2u]),
                f16(q[qb + 3u]),
            );
        } else {
            wg_q4[idx] = vec4<f16>(0.0h);
        }
    }

    let s0 = select(0u, token_seq_idx[qi_base], qi_base < params.total_tokens);
    let q_last = min(qi_base + BQ - 1u, params.total_tokens - 1u);
    let seq_last = token_seq_idx[q_last];
    let uniform_seq = (qi_base < params.total_tokens) && (s0 == seq_last);

    let k_start = cu_seqlens[s0];
    let k_end_raw = cu_seqlens[seq_last + 1u];
    let blk_end = select(k_end_raw, min(k_end_raw, q_last + 1u), params.is_causal != 0u);

    let my_seq = select(s0, token_seq_idx[qi], q_valid);
    let my_k_start = cu_seqlens[my_seq];
    let my_k_end_raw = cu_seqlens[my_seq + 1u];
    let my_eff_end = select(my_k_end_raw, min(my_k_end_raw, qi + 1u), params.is_causal != 0u);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var running_m: f32 = -1e30;
    var running_l: f32 = 0.0;
    workgroupBarrier();

    for (var tile_start: u32 = k_start; tile_start < blk_end; tile_start = tile_start + BK) {
        let tile_count = min(BK, blk_end - tile_start);
        load_kv4_k(tile_start, tile_count, kv_stride, kv_head_offset, tid);
        workgroupBarrier();

        let gk = tile_start + tx;
        let kv_valid = q_valid && (tx < tile_count) && (uniform_seq || gk >= my_k_start) && (gk < my_eff_end);

        var dot_val: f32 = 0.0;
        let q_row = ty * D4;
        let k_row = tx * D4;
        for (var d4: u32 = 0u; d4 < D4; d4 = d4 + 1u) {
            dot_val = dot_val + dot(vec4<f32>(wg_q4[q_row + d4]), vec4<f32>(wg_kv4[k_row + d4]));
        }

        let s = select(-1e30, dot_val * scale, kv_valid);
        wg_red[tid] = s;
        workgroupBarrier();

        // Row-wise max reduction over 16 lanes (4 barriers).
        if (tx < 8u) { wg_red[tid] = max(wg_red[tid], wg_red[tid + 8u]); }
        workgroupBarrier();
        if (tx < 4u) { wg_red[tid] = max(wg_red[tid], wg_red[tid + 4u]); }
        workgroupBarrier();
        if (tx < 2u) { wg_red[tid] = max(wg_red[tid], wg_red[tid + 2u]); }
        workgroupBarrier();
        let tile_max = max(wg_red[ty * 16u], wg_red[ty * 16u + 1u]);
        let m_new = max(running_m, tile_max);
        workgroupBarrier();

        let p = select(0.0, exp(s - m_new), kv_valid);
        let p_row = ty * BK;
        wg_p[p_row + tx] = p;
        wg_red[tid] = p;
        workgroupBarrier();

        // Row-wise sum reduction over 16 lanes (4 barriers).
        if (tx < 8u) { wg_red[tid] = wg_red[tid] + wg_red[tid + 8u]; }
        workgroupBarrier();
        if (tx < 4u) { wg_red[tid] = wg_red[tid] + wg_red[tid + 4u]; }
        workgroupBarrier();
        if (tx < 2u) { wg_red[tid] = wg_red[tid] + wg_red[tid + 2u]; }
        workgroupBarrier();
        let tile_l = wg_red[ty * 16u] + wg_red[ty * 16u + 1u];
        let alpha = select(exp(running_m - m_new), 0.0, running_m < -1e20);

        load_kv4_v(tile_start, tile_count, kv_stride, kv_head_offset, tid);
        workgroupBarrier();

        acc0 = acc0 * alpha;
        acc1 = acc1 * alpha;
        for (var j: u32 = 0u; j < tile_count; j = j + 1u) {
            let w = wg_p[p_row + j];
            let v_row = j * D4;
            acc0 = acc0 + w * vec4<f32>(wg_kv4[v_row + tx]);
            acc1 = acc1 + w * vec4<f32>(wg_kv4[v_row + tx + 16u]);
        }

        running_m = m_new;
        running_l = running_l * alpha + tile_l;
        workgroupBarrier();
    }

    if (q_valid) {
        let inv_l = select(1.0 / running_l, 0.0, running_l <= 0.0);
        let res0 = acc0 * inv_l;
        let res1 = acc1 * inv_l;
        let ob0 = qi * params.hidden_size + head_offset + tx * 4u;
        out[ob0] = res0.x;
        out[ob0 + 1u] = res0.y;
        out[ob0 + 2u] = res0.z;
        out[ob0 + 3u] = res0.w;
        let ob1 = ob0 + 64u;
        out[ob1] = res1.x;
        out[ob1 + 1u] = res1.y;
        out[ob1 + 2u] = res1.z;
        out[ob1 + 3u] = res1.w;
    }
}
