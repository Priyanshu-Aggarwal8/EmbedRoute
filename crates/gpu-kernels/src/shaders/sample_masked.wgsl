const WG_SIZE: u32 = 256u;

struct Params {
    rows: u32,
    cols: u32,
    bitset_words: u32,
    _pad0: u32,
}

struct RowMaskedConfig {
    seed: u32,
    step: u32,
    inv_temp: f32,
    rep_penalty: f32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> allow_bits: array<u32>;
@group(0) @binding(3) var<storage, read> seen_bits: array<u32>;
@group(0) @binding(4) var<storage, read> row_configs: array<RowMaskedConfig>;
@group(0) @binding(5) var<storage, read_write> out_ids: array<u32>;

var<workgroup> wg_val: array<f32, 256>;
var<workgroup> wg_idx: array<u32, 256>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn uniform_open(row: u32, col: u32, seed: u32, step: u32) -> f32 {
    var h = pcg_hash(seed ^ (step * 2246822519u));
    h = pcg_hash(h ^ (row * 3266489917u));
    h = pcg_hash(h ^ (col * 668265263u));
    let u = (f32(h >> 8u) + 0.5) / 16777216.0;
    return clamp(u, 1e-6, 1.0 - 1e-6);
}

fn bit_set(word: u32, bit: u32) -> bool {
    return ((word >> bit) & 1u) != 0u;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let valid_row = row < params.rows;
    let tid = lid.x;
    let base = row * params.cols;
    let bit_base = row * params.bitset_words;
    let col_iters = (params.cols + WG_SIZE - 1u) / WG_SIZE;

    var is_enabled = false;
    var use_allow = false;
    var use_rep = false;
    var use_gumbel = false;
    var seed: u32 = 0u;
    var step: u32 = 0u;
    var inv_temp: f32 = 1.0;
    var rep_penalty: f32 = 1.0;
    if (valid_row) {
        let cfg = row_configs[row];
        is_enabled = (cfg.flags & 8u) != 0u;
        use_allow = (cfg.flags & 1u) != 0u;
        use_rep = (cfg.flags & 2u) != 0u;
        use_gumbel = (cfg.flags & 4u) != 0u;
        seed = cfg.seed;
        step = cfg.step;
        inv_temp = cfg.inv_temp;
        rep_penalty = cfg.rep_penalty;
    }

    var best_val: f32 = -1e38;
    var best_idx: u32 = 0u;
    if (is_enabled) {
        for (var it: u32 = 0u; it < col_iters; it = it + 1u) {
            let c = it * WG_SIZE + tid;
            if (c < params.cols) {
                let w_idx = c >> 5u;
                let b_idx = c & 31u;
                let allowed = !use_allow || bit_set(allow_bits[bit_base + w_idx], b_idx);
                if (allowed) {
                    var score = logits[base + c];
                    if (use_rep && bit_set(seen_bits[bit_base + w_idx], b_idx)) {
                        score = select(score / rep_penalty, score * rep_penalty, score < 0.0);
                    }
                    if (use_gumbel) {
                        let u = uniform_open(row, c, seed, step);
                        score = score * inv_temp - log(-log(u));
                    }
                    if (score > best_val) {
                        best_val = score;
                        best_idx = c;
                    }
                }
            }
        }
    }
    wg_val[tid] = best_val;
    wg_idx[tid] = best_idx;
    workgroupBarrier();

    for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        if (tid < stride) {
            let rv = wg_val[tid + stride];
            let ri = wg_idx[tid + stride];
            let lv = wg_val[tid];
            let li = wg_idx[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                wg_val[tid] = rv;
                wg_idx[tid] = ri;
            }
        }
        workgroupBarrier();
    }

    if (is_enabled && tid == 0u) {
        out_ids[row] = wg_idx[0];
    }
}
