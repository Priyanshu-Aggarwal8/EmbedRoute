struct Params {
    num_queries: u32,
    num_utterances: u32,
    dim: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read> utterances: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.x;
    let q = gid.y;
    if (q >= params.num_queries || u >= params.num_utterances) {
        return;
    }
    let q_base = q * params.dim;
    let u_base = u * params.dim;
    var acc: f32 = 0.0;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        acc = acc + queries[q_base + d] * utterances[u_base + d];
    }
    scores[q * params.num_utterances + u] = acc;
}
