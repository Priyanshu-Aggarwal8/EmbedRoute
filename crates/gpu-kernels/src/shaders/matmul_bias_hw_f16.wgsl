enable f16;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;

struct Params {
    m: u32,
    n: u32,
    k: u32,
    n_pairs: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b_packed: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

var<workgroup> tile_a: array<array<f16, 16>, 64>;
var<workgroup> tile_b: array<array<f16, 64>, 16>;

fn store_row(row: u32, col_base: u32, val: vec4<f32>) {
    if (row >= params.m) {
        return;
    }
    let row_off = row * params.n;
    if (col_base < params.n) {
        c[row_off + col_base] = val.x + bias[col_base];
    }
    if (col_base + 1u < params.n) {
        c[row_off + col_base + 1u] = val.y + bias[col_base + 1u];
    }
    if (col_base + 2u < params.n) {
        c[row_off + col_base + 2u] = val.z + bias[col_base + 2u];
    }
    if (col_base + 3u < params.n) {
        c[row_off + col_base + 3u] = val.w + bias[col_base + 3u];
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
                tile_a[ar][ac] = f16(a[gr * params.k + gc]);
            } else {
                tile_a[ar][ac] = 0.0h;
            }
        }

        for (var i: u32 = 0u; i < 2u; i = i + 1u) {
            let w_idx = tid + i * 256u;
            let br = w_idx / 32u;
            let bc_pair = w_idx % 32u;
            let bc = bc_pair * 2u;
            let b_gr = k_base + br;
            let b_gc = block_col + bc;
            if (b_gr < params.k && b_gc < params.n) {
                let pair = unpack2x16float(b_packed[b_gr * params.n_pairs + (b_gc / 2u)]);
                tile_b[br][bc] = f16(pair.x);
                tile_b[br][bc + 1u] = select(0.0h, f16(pair.y), b_gc + 1u < params.n);
            } else {
                tile_b[br][bc] = 0.0h;
                tile_b[br][bc + 1u] = 0.0h;
            }
        }

        workgroupBarrier();

        for (var kk: u32 = 0u; kk < BK; kk = kk + 1u) {
            let b_vec = vec4<f32>(
                f32(tile_b[kk][c_off]),
                f32(tile_b[kk][c_off + 1u]),
                f32(tile_b[kk][c_off + 2u]),
                f32(tile_b[kk][c_off + 3u]),
            );
            acc0 = acc0 + f32(tile_a[r_off][kk]) * b_vec;
            acc1 = acc1 + f32(tile_a[r_off + 1u][kk]) * b_vec;
            acc2 = acc2 + f32(tile_a[r_off + 2u][kk]) * b_vec;
            acc3 = acc3 + f32(tile_a[r_off + 3u][kk]) * b_vec;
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
