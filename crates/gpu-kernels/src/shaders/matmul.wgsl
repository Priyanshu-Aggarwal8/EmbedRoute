const TILE_SIZE: u32 = 16u;

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let lr = tid / TILE_SIZE;
    let lc = tid % TILE_SIZE;
    let row = wid.y * TILE_SIZE + lr;
    let col = wid.x * TILE_SIZE + lc;
    let num_tiles = (params.k + TILE_SIZE - 1u) / TILE_SIZE;

    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * TILE_SIZE + lc;
        var a_val: f32 = 0.0;
        if (row < params.m && a_col < params.k) {
            a_val = a[row * params.k + a_col];
        }
        tile_a[tid] = a_val;

        let b_row = t * TILE_SIZE + lr;
        var b_val: f32 = 0.0;
        if (b_row < params.k && col < params.n) {
            b_val = b[b_row * params.n + col];
        }
        tile_b[tid] = b_val;

        workgroupBarrier();

        for (var i: u32 = 0u; i < TILE_SIZE; i = i + 1u) {
            acc = acc + tile_a[lr * TILE_SIZE + i] * tile_b[i * TILE_SIZE + lc];
        }

        workgroupBarrier();
    }

    if (row < params.m && col < params.n) {
        c[row * params.n + col] = acc;
    }
}
