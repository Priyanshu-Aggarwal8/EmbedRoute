const SQRT_2_OVER_PI: f32 = 0.7978846;
const GELU_COEFF: f32 = 0.044715;

struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let stride = num_wg.x * 64u;
    for (var idx: u32 = gid.x; idx < params.len; idx = idx + stride) {
        let v = x[idx];
        let inner = clamp(SQRT_2_OVER_PI * (v + GELU_COEFF * v * v * v), -10.0, 10.0);
        out[idx] = 0.5 * v * (1.0 + tanh(inner));
    }
}
