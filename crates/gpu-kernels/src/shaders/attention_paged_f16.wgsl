const WG_SIZE: u32 = 64u;
const PAGE_SIZE: u32 = 16u;

struct Params {
    num_heads: u32,
    head_dim: u32,
    max_blocks_per_seq: u32,
    page_size: u32,
    num_kv_heads: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<u32>;
@group(0) @binding(3) var<storage, read> v_cache: array<u32>;
@group(0) @binding(4) var<storage, read> block_tables: array<u32>;
@group(0) @binding(5) var<storage, read> context_lens: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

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
    let tid = lid.x;
    let hidden = params.num_heads * params.head_dim;
    let half_dim = params.head_dim / 2u;
    let q_base = b * hidden + h * params.head_dim;
    let ctx_len = context_lens[b];
    let kv_heads = select(params.num_heads, params.num_kv_heads, params.num_kv_heads > 0u);
    let kv_h = h / (params.num_heads / kv_heads);
    let page_stride = kv_heads * params.page_size * half_dim;
    let head_page_offset = kv_h * params.page_size * half_dim;
    let table_base = b * params.max_blocks_per_seq;
    let scale = inverseSqrt(f32(params.head_dim));

    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        wg_q[d] = q[q_base + d];
        wg_out[d] = 0.0;
    }
    var running_m: f32 = -1e30;
    var running_l: f32 = 0.0;
    workgroupBarrier();

    for (var tile_start: u32 = 0u; tile_start < ctx_len; tile_start = tile_start + WG_SIZE) {
        let tile_count = min(WG_SIZE, ctx_len - tile_start);
        let pos = tile_start + tid;
        let valid = pos < ctx_len;
        var score: f32 = -1e30;

        if (valid) {
            let logical_blk = pos / params.page_size;
            let page_off = pos % params.page_size;
            let phys_blk = block_tables[table_base + logical_blk];
            let k_base = phys_blk * page_stride + head_page_offset + page_off * half_dim;
            var dot: f32 = 0.0;
            for (var dp: u32 = 0u; dp < half_dim; dp = dp + 1u) {
                let kv = unpack2x16float(k_cache[k_base + dp]);
                let d0 = dp * 2u;
                dot = dot + wg_q[d0] * kv.x + wg_q[d0 + 1u] * kv.y;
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

        for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
            var acc = wg_out[d] * alpha;
            let dp = d / 2u;
            let is_hi = (d % 2u) != 0u;
            for (var j: u32 = 0u; j < tile_count; j = j + 1u) {
                let w = wg_scores[j];
                if (w > 0.0) {
                    let kpos = tile_start + j;
                    let logical_blk = kpos / PAGE_SIZE;
                    let page_off = kpos % PAGE_SIZE;
                    let phys_blk = block_tables[table_base + logical_blk];
                    let v_idx = phys_blk * page_stride + head_page_offset + page_off * half_dim + dp;
                    let vv = unpack2x16float(v_cache[v_idx]);
                    acc = acc + w * select(vv.x, vv.y, is_hi);
                }
            }
            wg_out[d] = acc;
        }

        running_m = m_new;
        running_l = running_l * alpha + tile_l;
        workgroupBarrier();
    }

    let inv_l = select(1.0 / running_l, 0.0, running_l <= 0.0);
    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        out[q_base + d] = wg_out[d] * inv_l;
    }
}
