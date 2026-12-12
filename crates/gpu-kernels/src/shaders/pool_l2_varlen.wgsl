const WG_SIZE: u32 = 256u;

struct Params {
    batch_size: u32,
    hidden_size: u32,
    pooling_mode: u32,
    skip_l2_norm: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> hidden: array<f32>;
@group(0) @binding(2) var<storage, read> cu_seqlens: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> wg_buf: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let b = wid.x;
    let start = cu_seqlens[b];
    let end = cu_seqlens[b + 1u];
    let count = end - start;
    let inv_count = 1.0 / f32(max(count, 1u));
    let out_base = b * params.hidden_size;

    var local_sq: f32 = 0.0;
    for (var d: u32 = tid; d < params.hidden_size; d = d + WG_SIZE) {
        var val: f32 = 0.0;
        if (count > 0u) {
            if (params.pooling_mode == 0u) {
                val = hidden[start * params.hidden_size + d];
            } else if (params.pooling_mode == 2u) {
                val = hidden[(end - 1u) * params.hidden_size + d];
            } else {
                var sum: f32 = 0.0;
                for (var t: u32 = start; t < end; t = t + 1u) {
                    sum = sum + hidden[t * params.hidden_size + d];
                }
                val = sum * inv_count;
            }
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
    let scale = select(inv_norm, 1.0, params.skip_l2_norm != 0u);
    workgroupBarrier();

    for (var d: u32 = tid; d < params.hidden_size; d = d + WG_SIZE) {
        out[out_base + d] = out[out_base + d] * scale;
    }
}
