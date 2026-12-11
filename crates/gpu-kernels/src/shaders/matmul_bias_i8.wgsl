const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;

struct Params {
    m: u32,
    n: u32,
    k: u32,
    n_quads: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b_packed: array<u32>;
@group(0) @binding(3) var<storage, read> scale_bias: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

var<workgroup> tile_a: array<array<f32, 16>, 64>;
var<workgroup> tile_b: array<array<f32, 64>, 16>;

fn unpack_i8_lane(word: u32, lane: u32) -> f32 {
    let b = (word >> (lane * 8u)) & 0xffu;
    return f32(select(i32(b), i32(b) - 256, b >= 128u));
}

fn store_row(row: u32, col_base: u32, val: vec4<f32>) {
    if (row >= params.m) {
        return;
    }
    let row_off = row * params.n;
    if (col_base < params.n) {
        let sb = scale_bias[col_base];
        c[row_off + col_base] = val.x * sb.x + sb.y;
    }
    if (col_base + 1u < params.n) {
        let sb = scale_bias[col_base + 1u];
        c[row_off + col_base + 1u] = val.y * sb.x + sb.y;
    }
    if (col_base + 2u < params.n) {
        let sb = scale_bias[col_base + 2u];
        c[row_off + col_base + 2u] = val.z * sb.x + sb.y;
    }
    if (col_base + 3u < params.n) {
        let sb = scale_bias[col_base + 3u];
        c[row_off + col_base + 3u] = val.w * sb.x + sb.y;
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 16u + lid.x;
    let r_off = lid.y * 4u;
    let c_off = lid.x * 4u;
    let block_row = wid.y * BM;
    let block_col = wid.x * BN;
    let num_tiles = (params.k + BK - 1u) / BK;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * BK;
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let idx = tid + i * 256u;
            let ar = idx / BK;
            let ac = idx % BK;
            let gr = block_row + ar;
            let gc = k_base + ac;
            if (gr < params.m && gc < params.k) {
                tile_a[ar][ac] = a[gr * params.k + gc];
            } else {
                tile_a[ar][ac] = 0.0;
            }
        }

        let br = tid / 16u;
        let bc = (tid % 16u) * 4u;
        let b_gr = k_base + br;
        let b_gc = block_col + bc;
        if (b_gr < params.k && b_gc < params.n) {
            let word = b_packed[b_gr * params.n_quads + (b_gc / 4u)];
            tile_b[br][bc] = unpack_i8_lane(word, 0u);
            tile_b[br][bc + 1u] = select(0.0, unpack_i8_lane(word, 1u), b_gc + 1u < params.n);
            tile_b[br][bc + 2u] = select(0.0, unpack_i8_lane(word, 2u), b_gc + 2u < params.n);
            tile_b[br][bc + 3u] = select(0.0, unpack_i8_lane(word, 3u), b_gc + 3u < params.n);
        } else {
            tile_b[br][bc] = 0.0;
            tile_b[br][bc + 1u] = 0.0;
            tile_b[br][bc + 2u] = 0.0;
            tile_b[br][bc + 3u] = 0.0;
        }

        workgroupBarrier();

        for (var kk: u32 = 0u; kk < BK; kk = kk + 1u) {
            let b_vec = vec4<f32>(
                tile_b[kk][c_off],
                tile_b[kk][c_off + 1u],
                tile_b[kk][c_off + 2u],
                tile_b[kk][c_off + 3u],
            );
            acc0 = acc0 + tile_a[r_off][kk] * b_vec;
            acc1 = acc1 + tile_a[r_off + 1u][kk] * b_vec;
            acc2 = acc2 + tile_a[r_off + 2u][kk] * b_vec;
            acc3 = acc3 + tile_a[r_off + 3u][kk] * b_vec;
        }

        workgroupBarrier();
    }

    let col_base = block_col + c_off;
    let row_base = block_row + r_off;
    store_row(row_base, col_base, acc0);
    store_row(row_base + 1u, col_base, acc1);
    store_row(row_base + 2u, col_base, acc2);
    store_row(row_base + 3u, col_base, acc3);
}
