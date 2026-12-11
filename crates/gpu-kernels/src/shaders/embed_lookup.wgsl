struct Params {
    seq_len: u32,
    hidden_size: u32,
    pos_offset: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_ids: array<u32>;
@group(0) @binding(2) var<storage, read> word_emb: array<f32>;
@group(0) @binding(3) var<storage, read> pos_emb: array<f32>;
@group(0) @binding(4) var<storage, read> type_emb: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.seq_len * params.hidden_size;
    if (idx >= total) {
        return;
    }
    let t = idx / params.hidden_size;
    let d = idx % params.hidden_size;
    let global_t = gid.y * params.seq_len + t;
    let pos_idx = t + params.pos_offset;
    let tok = input_ids[global_t];
    out[global_t * params.hidden_size + d] = word_emb[tok * params.hidden_size + d]
        + pos_emb[pos_idx * params.hidden_size + d]
        + type_emb[d];
}
