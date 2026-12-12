const WG_SIZE: u32 = 256u;

struct Params {
    seq_len: u32,
    hidden_size: u32,
    pooling_mode: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> hidden: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> wg_buf: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let hidden_base = wid.x * params.seq_len * params.hidden_size;
    let mask_base = wid.x * params.seq_len;
    let out_base = wid.x * params.hidden_size;

    var active_count: u32 = 0u;
    var last_idx: u32 = 0u;
    for (var t: u32 = 0u; t < params.seq_len; t = t + 1u) {
        if (mask[mask_base + t] != 0u) {
            active_count = active_count + 1u;
            last_idx = t;
        }
    }
    let inv_count = 1.0 / f32(max(active_count, 1u));

    var local_sq: f32 = 0.0;
    for (var d: u32 = tid; d < params.hidden_size; d = d + WG_SIZE) {
        var val: f32 = 0.0;
        if (params.pooling_mode == 0u) {
            val = hidden[hidden_base + d];
        } else if (params.pooling_mode == 2u) {
            val = hidden[hidden_base + last_idx * params.hidden_size + d];
        } else {
            var sum: f32 = 0.0;
            for (var t: u32 = 0u; t < params.seq_len; t = t + 1u) {
                if (mask[mask_base + t] != 0u) {
                    sum = sum + hidden[hidden_base + t * params.hidden_size + d];
                }
            }
            val = sum * inv_count;
        }
        out[out_base + d] = val;
        local_sq = local_sq + val * val;
    }

    wg_buf[tid] = local_sq;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            wg_buf[tid] = wg_buf[tid] + wg_buf[tid + stride];
        }
        workgroupBarrier();
    }

    let inv_norm = inverseSqrt(max(wg_buf[0], 1e-24));
    workgroupBarrier();

    for (var d: u32 = tid; d < params.hidden_size; d = d + WG_SIZE) {
        out[out_base + d] = out[out_base + d] * inv_norm;
    }
}
