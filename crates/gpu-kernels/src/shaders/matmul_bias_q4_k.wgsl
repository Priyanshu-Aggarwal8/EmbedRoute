struct Params {
    m: u32,
    n: u32,
    k: u32,
    blocks_per_row: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> w_q4k: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

fn read_scale_byte(block_word_base: u32, idx: u32) -> u32 {
    let w = w_q4k[block_word_base + 1u + (idx >> 2u)];
    return (w >> ((idx & 3u) * 8u)) & 0xffu;
}

fn scale_min_k4(block_word_base: u32, dd: vec2<f32>, j: u32) -> vec2<f32> {
    var sc: u32;
    var mn: u32;
    let b_j4 = read_scale_byte(block_word_base, j + 4u);
    if (j < 4u) {
        sc = read_scale_byte(block_word_base, j) & 63u;
        mn = b_j4 & 63u;
    } else {
        let b_jm4 = read_scale_byte(block_word_base, j - 4u);
        let b_j = read_scale_byte(block_word_base, j);
        sc = (b_j4 & 0x0fu) | ((b_jm4 >> 6u) << 4u);
        mn = (b_j4 >> 4u) | ((b_j >> 6u) << 4u);
    }
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wid.x * 64u + lid.x;
    let row = wid.y;
    if (row >= params.m || col >= params.n) {
        return;
    }

    let a_row_base = row * params.k;
    let row_block_base = col * params.blocks_per_row;
    var acc: f32 = 0.0;

    for (var b: u32 = 0u; b < params.blocks_per_row; b = b + 1u) {
        let word_base = (row_block_base + b) * 36u;
        let dd = unpack2x16float(w_q4k[word_base]);
        let k_block = b * 256u;

        for (var chunk: u32 = 0u; chunk < 4u; chunk = chunk + 1u) {
            let sm1 = scale_min_k4(word_base, dd, chunk * 2u);
            let sm2 = scale_min_k4(word_base, dd, chunk * 2u + 1u);
            let k_chunk = k_block + chunk * 64u;
            let q_word_base = word_base + 4u + chunk * 8u;

            for (var w_idx: u32 = 0u; w_idx < 8u; w_idx = w_idx + 1u) {
                let q_word = w_q4k[q_word_base + w_idx];
                let k_sub = k_chunk + w_idx * 4u;
                for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                    let byte = (q_word >> (lane * 8u)) & 0xffu;
                    let w_lo = sm1.x * f32(byte & 0x0fu) - sm1.y;
                    let w_hi = sm2.x * f32(byte >> 4u) - sm2.y;
                    let idx_lo = k_sub + lane;
                    if (idx_lo < params.k) {
                        acc = acc + a[a_row_base + idx_lo] * w_lo;
                    }
                    let idx_hi = idx_lo + 32u;
                    if (idx_hi < params.k) {
                        acc = acc + a[a_row_base + idx_hi] * w_hi;
                    }
                }
            }
        }
    }

    c[row * params.n + col] = acc + bias[col];
}
