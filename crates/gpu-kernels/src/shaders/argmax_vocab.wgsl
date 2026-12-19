const WG_SIZE: u32 = 256u;

struct Params {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_ids: array<u32>;

var<workgroup> wg_val: array<f32, 256>;
var<workgroup> wg_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let valid_row = row < params.rows;
    let tid = lid.x;
    let base = row * params.cols;
    let col_iters = (params.cols + WG_SIZE - 1u) / WG_SIZE;

    var best_val: f32 = -1e38;
    var best_idx: u32 = 0u;
    if (valid_row) {
        for (var it: u32 = 0u; it < col_iters; it = it + 1u) {
            let c = it * WG_SIZE + tid;
            if (c < params.cols) {
                let v = logits[base + c];
                if (v > best_val) {
                    best_val = v;
                    best_idx = c;
                }
            }
        }
    }
    wg_val[tid] = best_val;
    wg_idx[tid] = best_idx;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            let rv = wg_val[tid + stride];
            let ri = wg_idx[tid + stride];
            let lv = wg_val[tid];
            let li = wg_idx[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                wg_val[tid] = rv;
                wg_idx[tid] = ri;
            }
        }
        workgroupBarrier();
    }

    if (valid_row && tid == 0u) {
        out_ids[row] = wg_idx[0];
    }
}
