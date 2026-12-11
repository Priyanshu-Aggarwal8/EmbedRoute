const WG_SIZE: u32 = 64u;

struct Params {
    seq_len: u32,
    hidden_size: u32,
    num_heads: u32,
    head_dim: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> mask: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> wg_scores: array<f32, 64>;
var<workgroup> wg_red: array<f32, 64>;
var<workgroup> wg_out: array<f32, 256>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let qi = wid.x;
    let h = wid.y;
    let tid = lid.x;
    let head_offset = h * params.head_dim;
    let token_base = wid.z * params.seq_len;
    let q_base = (token_base + qi) * params.hidden_size + head_offset;
    let scale = inverseSqrt(f32(params.head_dim));

    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        wg_out[d] = 0.0;
    }
    var running_m: f32 = -1e30;
    var running_l: f32 = 0.0;
    workgroupBarrier();

    for (var tile_start: u32 = 0u; tile_start < params.seq_len; tile_start = tile_start + WG_SIZE) {
        let ki = tile_start + tid;
        var score: f32 = -1e30;
        if (ki < params.seq_len && mask[token_base + ki] != 0u) {
            let k_base = (token_base + ki) * params.hidden_size + head_offset;
            var dot: f32 = 0.0;
            var d: u32 = 0u;
            for (; d + 4u <= params.head_dim; d = d + 4u) {
                dot = dot
                    + q[q_base + d] * k[k_base + d]
                    + q[q_base + d + 1u] * k[k_base + d + 1u]
                    + q[q_base + d + 2u] * k[k_base + d + 2u]
                    + q[q_base + d + 3u] * k[k_base + d + 3u];
            }
            for (; d < params.head_dim; d = d + 1u) {
                dot = dot + q[q_base + d] * k[k_base + d];
            }
            score = dot * scale;
        }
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
        if (ki < params.seq_len && mask[token_base + ki] != 0u) {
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
        let tile_count = min(WG_SIZE, params.seq_len - tile_start);

        for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
            var acc = wg_out[d] * alpha;
            for (var j: u32 = 0u; j < tile_count; j = j + 1u) {
                let w = wg_scores[j];
                if (w > 0.0) {
                    let v_idx = (token_base + tile_start + j) * params.hidden_size + head_offset + d;
                    acc = acc + w * v[v_idx];
                }
            }
            wg_out[d] = acc;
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
