struct Params {
    seq_len: u32,
    hidden_size: u32,
    head_dim: u32,
    base_theta: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair_idx = gid.x;
    let half_hidden = params.hidden_size / 2u;
    let total_pairs = params.seq_len * half_hidden;
    if (pair_idx >= total_pairs) {
        return;
    }

    let pos = pair_idx / half_hidden;
    let local_pair = pair_idx % half_hidden;
    let half_head = params.head_dim / 2u;
    let h = local_pair / half_head;
    let d = local_pair % half_head;
    let base = (gid.y * params.seq_len + pos) * params.hidden_size + h * params.head_dim;

    let exponent = f32(2u * d) / f32(params.head_dim);
    let theta = f32(pos) * pow(params.base_theta, -exponent);
    let c = cos(theta);
    let s = sin(theta);

    let x0 = x[base + d];
    let x1 = x[base + d + half_head];
    out[base + d] = x0 * c - x1 * s;
    out[base + d + half_head] = x1 * c + x0 * s;
}
