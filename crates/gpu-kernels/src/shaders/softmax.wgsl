const WG_SIZE: u32 = 256u;

struct Params {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

var<workgroup> wg_buf: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    let base = row * params.cols;

    var local_max: f32 = -3.4e38;
    for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
        local_max = max(local_max, x[base + c]);
    }
    wg_buf[tid] = local_max;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            wg_buf[tid] = max(wg_buf[tid], wg_buf[tid + stride]);
        }
        workgroupBarrier();
    }
    let row_max = wg_buf[0];
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
        local_sum = local_sum + exp(x[base + c] - row_max);
    }
    wg_buf[tid] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            wg_buf[tid] = wg_buf[tid] + wg_buf[tid + stride];
        }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / wg_buf[0];

    for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
        out[base + c] = exp(x[base + c] - row_max) * inv_sum;
    }
}
