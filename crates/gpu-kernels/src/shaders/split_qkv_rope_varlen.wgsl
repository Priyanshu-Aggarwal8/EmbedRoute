struct Params {
    total_tokens: u32,
    hidden_size: u32,
    head_dim: u32,
    base_theta: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> token_pos: array<u32>;
@group(0) @binding(2) var<storage, read> qkv: array<f32>;
@group(0) @binding(3) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_pair = gid.x;
    let tok = gid.y;
    let half_hidden = params.hidden_size / 2u;
    if (local_pair >= half_hidden || tok >= params.total_tokens) {
        return;
    }

    let pos = token_pos[tok];
    let half_head = params.head_dim / 2u;
    let h = local_pair / half_head;
    let d = local_pair % half_head;
    let qkv_base = tok * (params.hidden_size * 3u) + h * params.head_dim;
    let out_base = tok * params.hidden_size + h * params.head_dim;

    let exponent = f32(2u * d) / f32(params.head_dim);
    let theta = f32(pos) * pow(params.base_theta, -exponent);
    let c = cos(theta);
    let s = sin(theta);

    let q0 = qkv[qkv_base + d];
    let q1 = qkv[qkv_base + d + half_head];
    q_out[out_base + d] = q0 * c - q1 * s;
    q_out[out_base + d + half_head] = q1 * c + q0 * s;

    let k_base = qkv_base + params.hidden_size;
    let k0 = qkv[k_base + d];
    let k1 = qkv[k_base + d + half_head];
    k_out[out_base + d] = k0 * c - k1 * s;
    k_out[out_base + d + half_head] = k1 * c + k0 * s;

    let v_base = qkv_base + params.hidden_size * 2u;
    v_out[out_base + d] = qkv[v_base + d];
    v_out[out_base + d + half_head] = qkv[v_base + d + half_head];
}
