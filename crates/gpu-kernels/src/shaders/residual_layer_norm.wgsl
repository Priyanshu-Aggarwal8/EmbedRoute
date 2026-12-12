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
@group(0) @binding(3) var<storage, read> gamma: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> wg_buf: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    let base = row * params.cols;
    let inv_cols = 1.0 / f32(params.cols);

    var local_sum: f32 = 0.0;
    for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
        local_sum = local_sum + (a[base + c] + b[base + c]);
    }
    wg_buf[tid] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            wg_buf[tid] = wg_buf[tid] + wg_buf[tid + stride];
        }
        workgroupBarrier();
    }
    let mean = wg_buf[0] * inv_cols;
    workgroupBarrier();

    var local_sq: f32 = 0.0;
    for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
        let diff = (a[base + c] + b[base + c]) - mean;
        local_sq = local_sq + diff * diff;
    }
    wg_buf[tid] = local_sq;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            wg_buf[tid] = wg_buf[tid] + wg_buf[tid + stride];
        }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(wg_buf[0] * inv_cols + params.eps);

    for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
        let val = a[base + c] + b[base + c];
        out[base + c] = (val - mean) * inv_std * gamma[c] + beta[c];
    }
}
