const WG_SIZE: u32 = 64u;

struct Params {
    q_len: u32,
    num_docs: u32,
    max_doc_len: u32,
    dim: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> docs: array<f32>;
@group(0) @binding(3) var<storage, read> doc_lens: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_scores: array<f32>;

var<workgroup> wg_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let doc_id = wid.x;
    let valid_doc = doc_id < params.num_docs;
    let tid = lid.x;
    var d_len: u32 = 0u;
    if (valid_doc) {
        d_len = doc_lens[doc_id];
    }
    let doc_base = doc_id * params.max_doc_len * params.dim;
    let q_iters = (params.q_len + WG_SIZE - 1u) / WG_SIZE;

    var local_sum: f32 = 0.0;
    if (valid_doc && d_len > 0u && params.q_len > 0u) {
        for (var it: u32 = 0u; it < q_iters; it = it + 1u) {
            let qt = it * WG_SIZE + tid;
            if (qt < params.q_len) {
                let q_base = qt * params.dim;
                var best: f32 = -1e30;
                for (var dt: u32 = 0u; dt < d_len; dt = dt + 1u) {
                    let d_off = doc_base + dt * params.dim;
                    var dot: f32 = 0.0;
                    for (var k: u32 = 0u; k < params.dim; k = k + 1u) {
                        dot = dot + q[q_base + k] * docs[d_off + k];
                    }
                    best = max(best, dot);
                }
                local_sum = local_sum + best;
            }
        }
    }
    wg_sum[tid] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
    }

    if (valid_doc && tid == 0u) {
        let denom = select(1.0, f32(params.q_len), params.q_len > 0u);
        out_scores[doc_id] = wg_sum[0] / denom;
    }
}
