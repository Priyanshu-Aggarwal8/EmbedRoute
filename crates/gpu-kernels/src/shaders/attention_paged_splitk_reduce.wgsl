const WG_SIZE: u32 = 64u;

struct Params {
    num_heads: u32,
    head_dim: u32,
    max_blocks_per_seq: u32,
    page_size: u32,
    num_kv_heads: u32,
    num_splits: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> partial_out: array<f32>;
@group(0) @binding(2) var<storage, read> split_m: array<f32>;
@group(0) @binding(3) var<storage, read> split_l: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.x;
    let h = wid.y;
    let tid = lid.x;
    let hidden = params.num_heads * params.head_dim;
    let out_base = b * hidden + h * params.head_dim;
    let slot_base = (b * params.num_heads + h) * params.num_splits;

    var global_m: f32 = -1e30;
    for (var s: u32 = 0u; s < params.num_splits; s = s + 1u) {
        if (split_l[slot_base + s] > 0.0) {
            global_m = max(global_m, split_m[slot_base + s]);
        }
    }

    var total_l: f32 = 0.0;
    for (var s: u32 = 0u; s < params.num_splits; s = s + 1u) {
        let l_s = split_l[slot_base + s];
        if (l_s > 0.0) {
            total_l = total_l + l_s * exp(split_m[slot_base + s] - global_m);
        }
    }
    let inv_l = select(1.0 / total_l, 0.0, total_l <= 0.0);

    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        var acc: f32 = 0.0;
        for (var s: u32 = 0u; s < params.num_splits; s = s + 1u) {
            let l_s = split_l[slot_base + s];
            if (l_s > 0.0) {
                let scale = exp(split_m[slot_base + s] - global_m);
                let p_idx = (slot_base + s) * params.head_dim + d;
                acc = acc + partial_out[p_idx] * scale;
            }
        }
        out[out_base + d] = acc * inv_l;
    }
}
