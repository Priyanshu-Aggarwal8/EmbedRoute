struct Params {
    num_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    page_size: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> k_src: array<f32>;
@group(0) @binding(2) var<storage, read> v_src: array<f32>;
@group(0) @binding(3) var<storage, read> slot_mapping: array<u32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let half_dim = params.head_dim / 2u;
    let kv_half_hidden = params.num_kv_heads * half_dim;
    let total = params.num_tokens * kv_half_hidden;
    if (idx >= total) {
        return;
    }

    let tok = idx / kv_half_hidden;
    let rem = idx % kv_half_hidden;
    let kv_h = rem / half_dim;
    let d_pair = rem % half_dim;

    let slot = slot_mapping[tok];
    let phys_blk = slot / params.page_size;
    let page_off = slot % params.page_size;
    let page_stride = params.num_kv_heads * params.page_size * half_dim;
    let dst =
        phys_blk * page_stride + kv_h * params.page_size * half_dim + page_off * half_dim + d_pair;

    let src_base = (tok * params.num_kv_heads + kv_h) * params.head_dim + d_pair * 2u;
    k_cache[dst] = pack2x16float(vec2<f32>(k_src[src_base], k_src[src_base + 1u]));
    v_cache[dst] = pack2x16float(vec2<f32>(v_src[src_base], v_src[src_base + 1u]));
}
