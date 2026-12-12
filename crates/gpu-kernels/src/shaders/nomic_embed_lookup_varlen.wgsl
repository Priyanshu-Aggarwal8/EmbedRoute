struct Params {
    total_tokens: u32,
    hidden_size: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_ids: array<u32>;
@group(0) @binding(2) var<storage, read> word_emb: array<f32>;
@group(0) @binding(3) var<storage, read> type_emb: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let t = gid.y;
    if (d >= params.hidden_size || t >= params.total_tokens) {
        return;
    }
    let tok = input_ids[t];
    out[t * params.hidden_size + d] = word_emb[tok * params.hidden_size + d] + type_emb[d];
}
