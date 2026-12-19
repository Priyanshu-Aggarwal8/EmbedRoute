const WG_SIZE: u32 = 256u;

struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> sum_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> norm_out: array<f32>;

var<workgroup> wg_buf: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let valid_row = row < params.rows;
    let tid = lid.x;
    let base = row * params.cols;
    let inv_cols = 1.0 / f32(params.cols);
    let col_iters = (params.cols + WG_SIZE - 1u) / WG_SIZE;

    var local_sq: f32 = 0.0;
    if (valid_row) {
        for (var it: u32 = 0u; it < col_iters; it = it + 1u) {
            let c = it * WG_SIZE + tid;
            if (c < params.cols) {
                let v = a[base + c] + b[base + c];
                sum_out[base + c] = v;
                local_sq = local_sq + v * v;
            }
        }
    }
    wg_buf[tid] = local_sq;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            wg_buf[tid] = wg_buf[tid] + wg_buf[tid + stride];
        }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(wg_buf[0] * inv_cols + params.eps);

    if (valid_row) {
        for (var it: u32 = 0u; it < col_iters; it = it + 1u) {
            let c = it * WG_SIZE + tid;
            if (c < params.cols) {
                norm_out[base + c] = sum_out[base + c] * inv_rms * weight[c];
            }
        }
    }
}
