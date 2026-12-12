struct Params {
    total_tokens: u32,
    hidden_size: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let tok = gid.y;
    if (d >= params.hidden_size || tok >= params.total_tokens) {
        return;
    }
    let dst = tok * params.hidden_size + d;
    let src = tok * (params.hidden_size * 3u) + d;
    q[dst] = qkv[src];
    k[dst] = qkv[src + params.hidden_size];
    v[dst] = qkv[src + params.hidden_size * 2u];
}
