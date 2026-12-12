struct Params {
    total_tokens: u32,
    q_hidden: u32,
    head_dim: u32,
    base_theta: f32,
    kv_hidden: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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
    let half_q_hidden = params.q_hidden / 2u;
    if (local_pair >= half_q_hidden || tok >= params.total_tokens) {
        return;
    }

    let kv_hidden = select(params.q_hidden, params.kv_hidden, params.kv_hidden > 0u);
    let qkv_stride = params.q_hidden + 2u * kv_hidden;
    let pos = token_pos[tok];
    let half_head = params.head_dim / 2u;
    let h = local_pair / half_head;
    let d = local_pair % half_head;
    let qkv_base = tok * qkv_stride + h * params.head_dim;
    let q_out_base = tok * params.q_hidden + h * params.head_dim;

    let exponent = f32(2u * d) / f32(params.head_dim);
    let theta = f32(pos) * pow(params.base_theta, -exponent);
    let c = cos(theta);
    let s = sin(theta);

    let q0 = qkv[qkv_base + d];
    let q1 = qkv[qkv_base + d + half_head];
    q_out[q_out_base + d] = q0 * c - q1 * s;
    q_out[q_out_base + d + half_head] = q1 * c + q0 * s;

    let num_kv_heads = kv_hidden / params.head_dim;
    if (h < num_kv_heads) {
        let kv_out_base = tok * kv_hidden + h * params.head_dim;
        let k_base = tok * qkv_stride + params.q_hidden + h * params.head_dim;
        let k0 = qkv[k_base + d];
        let k1 = qkv[k_base + d + half_head];
        k_out[kv_out_base + d] = k0 * c - k1 * s;
        k_out[kv_out_base + d + half_head] = k1 * c + k0 * s;

        let v_base = k_base + kv_hidden;
        v_out[kv_out_base + d] = qkv[v_base + d];
        v_out[kv_out_base + d + half_head] = qkv[v_base + d + half_head];
    }
}
