const BM: u32 = 4u;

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

var<workgroup> a_tile: array<f32, 1024>;

fn decode_q4k_chunk(
    s0: u32,
    s1: u32,
    s2: u32,
    dd: vec2<f32>,
    chunk: u32,
) -> vec4<f32> {
    // Straight-line GGML Q4_K 12-byte scale/min unpacking (no unsigned underflow branch,
    // avoiding FXC /O3 miscompilation on DX12).
    let shift16 = (chunk & 1u) * 16u;
    let l0 = (s0 >> shift16) & 0xffu;
    let l1 = (s0 >> (shift16 + 8u)) & 0xffu;
    let m0 = (s1 >> shift16) & 0xffu;
    let m1 = (s1 >> (shift16 + 8u)) & 0xffu;
    let h0 = (s2 >> shift16) & 0xffu;
    let h1 = (s2 >> (shift16 + 8u)) & 0xffu;

    let is_hi = chunk >= 2u;
    let sc0 = select(l0 & 63u, (h0 & 0x0fu) | ((l0 >> 6u) << 4u), is_hi);
    let mn0 = select(m0 & 63u, (h0 >> 4u) | ((m0 >> 6u) << 4u), is_hi);
    let sc1 = select(l1 & 63u, (h1 & 0x0fu) | ((l1 >> 6u) << 4u), is_hi);
    let mn1 = select(m1 & 63u, (h1 >> 4u) | ((m1 >> 6u) << 4u), is_hi);
    return vec4<f32>(
        dd.x * f32(sc0),
        dd.y * f32(mn0),
        dd.x * f32(sc1),
        dd.y * f32(mn1),
    );
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wid.x * 64u + lid.x;
    let row_base = wid.y * BM;
    let valid_col = col < params.n;
    let has_any_row = row_base < params.m;
    let is_active = valid_col && has_any_row;

    let row_block_base = select(0u, col * params.blocks_per_row, valid_col);
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    for (var b: u32 = 0u; b < params.blocks_per_row; b = b + 1u) {
        let k_block = b * 256u;
        for (var r: u32 = 0u; r < BM; r = r + 1u) {
            let gr = row_base + r;
            let valid_r = gr < params.m;
            let a_row_base = select(0u, gr * params.k, valid_r);
            let tile_row_base = r * 256u;
            for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                let tile_idx = i * 64u + lid.x;
                let k_idx = k_block + tile_idx;
                if (valid_r && k_idx < params.k) {
                    a_tile[tile_row_base + tile_idx] = a[a_row_base + k_idx];
                } else {
                    a_tile[tile_row_base + tile_idx] = 0.0;
                }
            }
        }
        workgroupBarrier();

        if (is_active) {
            let word_base = (row_block_base + b) * 36u;
            let dd = unpack2x16float(w_q4k[word_base]);
            let s0 = w_q4k[word_base + 1u];
            let s1 = w_q4k[word_base + 2u];
            let s2 = w_q4k[word_base + 3u];

            for (var chunk: u32 = 0u; chunk < 4u; chunk = chunk + 1u) {
                let sm = decode_q4k_chunk(s0, s1, s2, dd, chunk);
                let t_chunk = chunk * 64u;
                let q_word_base = word_base + 4u + chunk * 8u;

                for (var w_idx: u32 = 0u; w_idx < 8u; w_idx = w_idx + 1u) {
                    let q_word = w_q4k[q_word_base + w_idx];
                    let t_sub = t_chunk + w_idx * 4u;
                    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                        let byte = (q_word >> (lane * 8u)) & 0xffu;
                        let w_lo = sm.x * f32(byte & 0x0fu) - sm.y;
                        let w_hi = sm.z * f32(byte >> 4u) - sm.w;
                        let t_lo = t_sub + lane;
                        let t_hi = t_lo + 32u;
                        acc0 = acc0 + a_tile[t_lo] * w_lo + a_tile[t_hi] * w_hi;
                        acc1 = acc1 + a_tile[256u + t_lo] * w_lo + a_tile[256u + t_hi] * w_hi;
                        acc2 = acc2 + a_tile[512u + t_lo] * w_lo + a_tile[512u + t_hi] * w_hi;
                        acc3 = acc3 + a_tile[768u + t_lo] * w_lo + a_tile[768u + t_hi] * w_hi;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (valid_col) {
        let bval = bias[col];
        if (row_base < params.m) {
            c[row_base * params.n + col] = acc0 + bval;
        }
        if (row_base + 1u < params.m) {
            c[(row_base + 1u) * params.n + col] = acc1 + bval;
        }
        if (row_base + 2u < params.m) {
            c[(row_base + 2u) * params.n + col] = acc2 + bval;
        }
        if (row_base + 3u < params.m) {
            c[(row_base + 3u) * params.n + col] = acc3 + bval;
        }
    }
}
