const WG_SIZE: u32 = 64u;
const PAGE_SIZE: u32 = 16u;

struct Params {
    num_heads: u32,
    head_dim: u32,
    max_blocks_per_seq: u32,
    page_size: u32,
    num_kv_heads: u32,
    num_splits: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read> block_tables: array<u32>;
@group(0) @binding(5) var<storage, read> context_lens: array<u32>;
@group(0) @binding(6) var<storage, read_write> partial_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> split_m: array<f32>;
@group(0) @binding(8) var<storage, read_write> split_l: array<f32>;

var<workgroup> wg_q: array<f32, 256>;
var<workgroup> wg_out: array<f32, 256>;
var<workgroup> wg_scores: array<f32, 64>;
var<workgroup> wg_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.x;
    let h = wid.y;
    let split_idx = wid.z;
    let tid = lid.x;

    let hidden = params.num_heads * params.head_dim;
    let q_base = b * hidden + h * params.head_dim;
    let ctx_len = context_lens[b];
    let split_slot = (b * params.num_heads + h) * params.num_splits + split_idx;
    let partial_base = split_slot * params.head_dim;

    let chunk = (ctx_len + params.num_splits - 1u) / params.num_splits;
    let start_pos = split_idx * chunk;
    let end_pos = min(ctx_len, start_pos + chunk);
    let has_work = start_pos < end_pos;
    let head_iters = (params.head_dim + WG_SIZE - 1u) / WG_SIZE;

    if (!has_work) {
        for (var it: u32 = 0u; it < head_iters; it = it + 1u) {
            let d = it * WG_SIZE + tid;
            if (d < params.head_dim) {
                partial_out[partial_base + d] = 0.0;
            }
        }
        if (tid == 0u) {
            split_m[split_slot] = -1e30;
            split_l[split_slot] = 0.0;
        }
    }

    let kv_heads = select(params.num_heads, params.num_kv_heads, params.num_kv_heads > 0u);
    let kv_h = h / (params.num_heads / kv_heads);
    let page_stride = kv_heads * params.page_size * params.head_dim;
    let head_page_offset = kv_h * params.page_size * params.head_dim;
    let table_base = b * params.max_blocks_per_seq;
    let scale = inverseSqrt(f32(params.head_dim));

    for (var it: u32 = 0u; it < head_iters; it = it + 1u) {
        let d = it * WG_SIZE + tid;
        if (d < params.head_dim) {
            wg_q[d] = select(0.0, q[q_base + d], has_work);
            wg_out[d] = 0.0;
        }
    }
    var running_m: f32 = -1e30;
    var running_l: f32 = 0.0;
    workgroupBarrier();

    var num_tiles: u32 = 0u;
    if (has_work) {
        num_tiles = (end_pos - start_pos + WG_SIZE - 1u) / WG_SIZE;
    }

    for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {
        let tile_start = start_pos + ti * WG_SIZE;
        let tile_count = min(WG_SIZE, end_pos - tile_start);
        let pos = tile_start + tid;
        let valid = pos < end_pos;
        var score: f32 = -1e30;

        if (valid) {
            let logical_blk = pos / params.page_size;
            let page_off = pos % params.page_size;
            let phys_blk = block_tables[table_base + logical_blk];
            let k_base = phys_blk * page_stride + head_page_offset + page_off * params.head_dim;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
                dot = dot + wg_q[d] * k_cache[k_base + d];
            }
            score = dot * scale;
        }
        wg_scores[tid] = score;
        wg_red[tid] = score;
        workgroupBarrier();

        for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
            if (tid < stride) {
                wg_red[tid] = max(wg_red[tid], wg_red[tid + stride]);
            }
            workgroupBarrier();
        }
        let tile_max = wg_red[0];
        let m_new = max(running_m, tile_max);
        workgroupBarrier();

        var p: f32 = 0.0;
        if (valid) {
            p = exp(score - m_new);
        }
        wg_scores[tid] = p;
        wg_red[tid] = p;
        workgroupBarrier();

        for (var stride: u32 = WG_SIZE / 2u; stride > 0u; stride = stride / 2u) {
            if (tid < stride) {
                wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
            }
            workgroupBarrier();
        }
        let tile_l = wg_red[0];
        let alpha = select(exp(running_m - m_new), 0.0, running_m < -1e20);

        for (var it: u32 = 0u; it < head_iters; it = it + 1u) {
            let d = it * WG_SIZE + tid;
            if (d < params.head_dim) {
                var acc = wg_out[d] * alpha;
                for (var j: u32 = 0u; j < tile_count; j = j + 1u) {
                    let w = wg_scores[j];
                    if (w > 0.0) {
                        let kpos = tile_start + j;
                        let logical_blk = kpos / PAGE_SIZE;
                        let page_off = kpos % PAGE_SIZE;
                        let phys_blk = block_tables[table_base + logical_blk];
                        let v_idx = phys_blk * page_stride + head_page_offset + page_off * params.head_dim + d;
                        acc = acc + w * v_cache[v_idx];
                    }
                }
                wg_out[d] = acc;
            }
        }

        running_m = m_new;
        running_l = running_l * alpha + tile_l;
        workgroupBarrier();
    }

    if (has_work) {
        for (var it: u32 = 0u; it < head_iters; it = it + 1u) {
            let d = it * WG_SIZE + tid;
            if (d < params.head_dim) {
                partial_out[partial_base + d] = wg_out[d];
            }
        }
        if (tid == 0u) {
            split_m[split_slot] = running_m;
            split_l[split_slot] = running_l;
        }
    }
}
