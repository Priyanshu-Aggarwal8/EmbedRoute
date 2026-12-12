use std::collections::HashMap;

use crate::{CoreError, Tensor, TensorShape};

pub const KV_PAGE_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCachePrecision {
    #[default]
    F32,
    F16,
}

impl KvCachePrecision {
    pub fn from_label(label: &str) -> Self {
        if label.eq_ignore_ascii_case("f16") || label.eq_ignore_ascii_case("fp16") {
            Self::F16
        } else {
            Self::F32
        }
    }
}

#[derive(Debug, Clone)]
pub struct PagedBlockAllocator {
    num_pages: usize,
    page_size: usize,
    ref_counts: Vec<usize>,
    free_list: Vec<usize>,
    seq_tables: HashMap<u64, Vec<usize>>,
}

impl PagedBlockAllocator {
    pub fn new(num_pages: usize) -> Result<Self, CoreError> {
        if num_pages == 0 {
            return Err(CoreError::InvalidConfig(
                "num_pages must be non-zero".to_string(),
            ));
        }
        Ok(Self {
            num_pages,
            page_size: KV_PAGE_SIZE,
            ref_counts: vec![0; num_pages],
            free_list: (0..num_pages).rev().collect(),
            seq_tables: HashMap::new(),
        })
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    pub fn total_pages(&self) -> usize {
        self.num_pages
    }

    pub fn page_ref_count(&self, page_id: usize) -> Option<usize> {
        self.ref_counts.get(page_id).copied()
    }

    pub fn allocate_for_seq(
        &mut self,
        seq_id: u64,
        num_tokens: usize,
    ) -> Result<&[usize], CoreError> {
        let needed_blocks = num_tokens.div_ceil(self.page_size);
        let existing = self.seq_tables.get(&seq_id).map_or(0, Vec::len);
        if needed_blocks > existing {
            let delta = needed_blocks - existing;
            if delta > self.free_list.len() {
                return Err(CoreError::InvalidConfig(format!(
                    "KV block pool exhausted: need {delta} pages, {} free",
                    self.free_list.len()
                )));
            }
            let table = self.seq_tables.entry(seq_id).or_default();
            for _ in 0..delta {
                let phys = self.free_list.pop().expect("checked free_list length");
                self.ref_counts[phys] = 1;
                table.push(phys);
            }
        }
        Ok(self.seq_tables.get(&seq_id).map_or(&[], Vec::as_slice))
    }

    pub fn fork_prefix(
        &mut self,
        src_seq_id: u64,
        dst_seq_id: u64,
        prefix_blocks: usize,
    ) -> Result<&[usize], CoreError> {
        if self.seq_tables.contains_key(&dst_seq_id) {
            return Err(CoreError::InvalidConfig(format!(
                "destination sequence {dst_seq_id} already exists"
            )));
        }
        let src_table = self.seq_tables.get(&src_seq_id).ok_or_else(|| {
            CoreError::InvalidConfig(format!("source sequence {src_seq_id} not found"))
        })?;
        if prefix_blocks > src_table.len() {
            return Err(CoreError::InvalidConfig(format!(
                "prefix_blocks {prefix_blocks} exceeds allocated {}",
                src_table.len()
            )));
        }
        let shared = src_table[..prefix_blocks].to_vec();
        for &phys in &shared {
            self.ref_counts[phys] += 1;
        }
        self.seq_tables.insert(dst_seq_id, shared);
        Ok(&self.seq_tables[&dst_seq_id])
    }

    pub fn free_seq(&mut self, seq_id: u64) {
        if let Some(table) = self.seq_tables.remove(&seq_id) {
            for phys in table {
                if self.ref_counts[phys] > 0 {
                    self.ref_counts[phys] -= 1;
                    if self.ref_counts[phys] == 0 {
                        self.free_list.push(phys);
                    }
                }
            }
        }
    }

    pub fn block_table_matrix(&self, seq_ids: &[u64]) -> Result<(Vec<u32>, usize), CoreError> {
        let mut max_blocks = 0_usize;
        for id in seq_ids {
            let len = self.seq_tables.get(id).map_or(0, Vec::len);
            max_blocks = max_blocks.max(len);
        }
        let max_blocks = max_blocks.max(1);
        let mut out = vec![0_u32; seq_ids.len() * max_blocks];
        for (row, id) in seq_ids.iter().enumerate() {
            if let Some(table) = self.seq_tables.get(id) {
                for (col, &phys) in table.iter().enumerate() {
                    out[row * max_blocks + col] = u32::try_from(phys).unwrap_or(0);
                }
            }
        }
        Ok((out, max_blocks))
    }
}

#[derive(Debug, Clone)]
pub struct PrefixCacheEntry {
    pub tokens: Vec<u32>,
    pub seq_id: u64,
    pub num_blocks: usize,
}

#[derive(Debug, Clone)]
pub struct PrefixCache {
    max_entries: usize,
    entries: Vec<PrefixCacheEntry>,
}

impl PrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn match_longest(&mut self, prompt_ids: &[u32], page_size: usize) -> Option<(u64, usize)> {
        if page_size == 0 || prompt_ids.len() <= 1 || self.entries.is_empty() {
            return None;
        }
        let max_prefix_blocks = prompt_ids.len().saturating_sub(1) / page_size;
        if max_prefix_blocks == 0 {
            return None;
        }
        let mut best_idx = None;
        let mut best_blocks = 0_usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let common = entry
                .tokens
                .iter()
                .zip(prompt_ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let reuse_blocks = (common / page_size)
                .min(entry.num_blocks)
                .min(max_prefix_blocks);
            if reuse_blocks >= best_blocks && reuse_blocks > 0 {
                best_blocks = reuse_blocks;
                best_idx = Some(idx);
            }
        }
        let idx = best_idx?;
        let entry = self.entries.remove(idx);
        let seq_id = entry.seq_id;
        self.entries.push(entry);
        Some((seq_id, best_blocks))
    }

    pub fn insert_or_replace(
        &mut self,
        alloc: &mut PagedBlockAllocator,
        tokens: Vec<u32>,
        seq_id: u64,
        page_size: usize,
    ) {
        if self.max_entries == 0 || page_size == 0 || tokens.len() < page_size {
            alloc.free_seq(seq_id);
            return;
        }
        let num_blocks = tokens.len() / page_size;
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            let old = self.entries.remove(pos);
            alloc.free_seq(old.seq_id);
        }
        self.entries.push(PrefixCacheEntry {
            tokens,
            seq_id,
            num_blocks,
        });
        while self.entries.len() > self.max_entries {
            let lru = self.entries.remove(0);
            alloc.free_seq(lru.seq_id);
        }
    }

    pub fn evict_lru_for_pages(
        &mut self,
        alloc: &mut PagedBlockAllocator,
        needed_free_pages: usize,
    ) {
        while alloc.free_pages() < needed_free_pages && !self.entries.is_empty() {
            let lru = self.entries.remove(0);
            alloc.free_seq(lru.seq_id);
        }
    }

    pub fn clear(&mut self, alloc: &mut PagedBlockAllocator) {
        for entry in self.entries.drain(..) {
            alloc.free_seq(entry.seq_id);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_cpu(
    q: &Tensor,
    k_cache: &[f32],
    v_cache: &[f32],
    block_tables: &[u32],
    context_lens: &[u32],
    num_heads: usize,
    head_dim: usize,
    max_blocks_per_seq: usize,
    page_size: usize,
) -> Result<Tensor, CoreError> {
    paged_attention_gqa_cpu(
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        num_heads,
        num_heads,
        head_dim,
        max_blocks_per_seq,
        page_size,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_gqa_cpu(
    q: &Tensor,
    k_cache: &[f32],
    v_cache: &[f32],
    block_tables: &[u32],
    context_lens: &[u32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_blocks_per_seq: usize,
    page_size: usize,
) -> Result<Tensor, CoreError> {
    let (batch_size, hidden_size) = q.dims_2d()?;
    if num_heads == 0
        || num_kv_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
        || head_dim == 0
        || hidden_size != num_heads * head_dim
    {
        return Err(CoreError::InvalidConfig(
            "invalid num_heads/num_kv_heads/head_dim for paged_attention_gqa_cpu".to_string(),
        ));
    }
    if context_lens.len() != batch_size {
        return Err(CoreError::LengthMismatch {
            left: context_lens.len(),
            right: batch_size,
        });
    }
    if block_tables.len() != batch_size * max_blocks_per_seq {
        return Err(CoreError::LengthMismatch {
            left: block_tables.len(),
            right: batch_size * max_blocks_per_seq,
        });
    }
    let page_stride = num_kv_heads * page_size * head_dim;
    if k_cache.len() != v_cache.len() || !k_cache.len().is_multiple_of(page_stride) {
        return Err(CoreError::InvalidConfig(
            "k_cache and v_cache sizes must align cleanly to page_stride".to_string(),
        ));
    }
    let num_pages = k_cache.len() / page_stride;
    let kv_group = num_heads / num_kv_heads;

    let q_slice = q.as_slice();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; batch_size * hidden_size];

    for b in 0..batch_size {
        let ctx_len = context_lens[b] as usize;
        if ctx_len == 0 {
            continue;
        }
        let table = &block_tables[b * max_blocks_per_seq..(b + 1) * max_blocks_per_seq];
        for h in 0..num_heads {
            let kv_h = h / kv_group;
            let q_row =
                &q_slice[b * hidden_size + h * head_dim..b * hidden_size + (h + 1) * head_dim];
            let mut scores = Vec::with_capacity(ctx_len);
            let mut max_score = f32::NEG_INFINITY;

            for pos in 0..ctx_len {
                let logical_blk = pos / page_size;
                let page_off = pos % page_size;
                let phys_blk = table[logical_blk] as usize;
                if phys_blk >= num_pages {
                    return Err(CoreError::InvalidConfig(format!(
                        "physical page {phys_blk} out of bounds ({num_pages})"
                    )));
                }
                let kv_base = phys_blk * page_stride + (kv_h * page_size + page_off) * head_dim;
                let k_row = &k_cache[kv_base..kv_base + head_dim];
                let dot: f32 = q_row.iter().zip(k_row.iter()).map(|(a, x)| a * x).sum();
                let s = dot * scale;
                max_score = max_score.max(s);
                scores.push((s, kv_base));
            }

            let mut sum = 0.0_f32;
            let mut weights = Vec::with_capacity(ctx_len);
            for &(s, _) in &scores {
                let w = (s - max_score).exp();
                sum += w;
                weights.push(w);
            }
            let inv_sum = 1.0 / sum.max(1e-12);
            let dst =
                &mut out[b * hidden_size + h * head_dim..b * hidden_size + (h + 1) * head_dim];
            for (i, &(_, kv_base)) in scores.iter().enumerate() {
                let p = weights[i] * inv_sum;
                let v_row = &v_cache[kv_base..kv_base + head_dim];
                for (o, &vv) in dst.iter_mut().zip(v_row.iter()) {
                    *o += p * vv;
                }
            }
        }
    }

    Tensor::new(out, TensorShape::new(vec![batch_size, hidden_size])?)
}

#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_cpu(
    k_src: &[f32],
    v_src: &[f32],
    slot_mapping: &[u32],
    num_kv_heads: usize,
    head_dim: usize,
    page_size: usize,
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) -> Result<(), CoreError> {
    let num_tokens = slot_mapping.len();
    let kv_hidden = num_kv_heads * head_dim;
    if kv_hidden == 0 || page_size == 0 {
        return Err(CoreError::InvalidConfig(
            "num_kv_heads, head_dim, and page_size must be non-zero".to_string(),
        ));
    }
    let expected_src = num_tokens * kv_hidden;
    if k_src.len() != expected_src || v_src.len() != expected_src {
        return Err(CoreError::ParamLengthMismatch {
            expected: expected_src,
            actual: k_src.len().min(v_src.len()),
        });
    }
    let page_stride = num_kv_heads * page_size * head_dim;
    if k_cache.len() != v_cache.len() || !k_cache.len().is_multiple_of(page_stride) {
        return Err(CoreError::InvalidConfig(
            "k_cache and v_cache sizes must align cleanly to page_stride".to_string(),
        ));
    }
    let total_slots = (k_cache.len() / page_stride) * page_size;
    for (tok, &slot_u32) in slot_mapping.iter().enumerate() {
        let slot = slot_u32 as usize;
        if slot >= total_slots {
            return Err(CoreError::InvalidConfig(format!(
                "kv slot {slot} exceeds total cache slots {total_slots}"
            )));
        }
        let phys_blk = slot / page_size;
        let page_off = slot % page_size;
        for kv_h in 0..num_kv_heads {
            let src_base = tok * kv_hidden + kv_h * head_dim;
            let dst_base = phys_blk * page_stride + (kv_h * page_size + page_off) * head_dim;
            k_cache[dst_base..dst_base + head_dim]
                .copy_from_slice(&k_src[src_base..src_base + head_dim]);
            v_cache[dst_base..dst_base + head_dim]
                .copy_from_slice(&v_src[src_base..src_base + head_dim]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_allocator_shares_prefix_blocks_with_refcounting_and_frees_cleanly() {
        let mut alloc = PagedBlockAllocator::new(8).unwrap();
        assert_eq!(alloc.free_pages(), 8);

        let t1 = alloc.allocate_for_seq(1, 20).unwrap().to_vec();
        assert_eq!(t1.len(), 2);
        assert_eq!(alloc.free_pages(), 6);
        assert_eq!(alloc.page_ref_count(t1[0]), Some(1));

        let t2 = alloc.fork_prefix(1, 2, 1).unwrap().to_vec();
        assert_eq!(t2, vec![t1[0]]);
        assert_eq!(alloc.page_ref_count(t1[0]), Some(2));
        assert_eq!(alloc.free_pages(), 6);

        let t2_ext = alloc.allocate_for_seq(2, 20).unwrap().to_vec();
        assert_eq!(t2_ext[0], t1[0]);
        assert_ne!(t2_ext[1], t1[1]);
        assert_eq!(alloc.free_pages(), 5);

        alloc.free_seq(1);
        assert_eq!(alloc.page_ref_count(t1[0]), Some(1));
        assert_eq!(alloc.page_ref_count(t1[1]), Some(0));
        assert_eq!(alloc.free_pages(), 6);

        alloc.free_seq(2);
        assert_eq!(alloc.free_pages(), 8);
    }

    #[test]
    fn prefix_cache_retains_multiple_prompts_and_evicts_lru_on_pressure() {
        let mut alloc = PagedBlockAllocator::new(6).unwrap();
        let mut cache = PrefixCache::new(2);

        alloc.allocate_for_seq(1, 32).unwrap();
        let p1: Vec<u32> = (100..132).collect();
        cache.insert_or_replace(&mut alloc, p1.clone(), 1, KV_PAGE_SIZE);

        alloc.allocate_for_seq(2, 32).unwrap();
        let p2: Vec<u32> = (200..232).collect();
        cache.insert_or_replace(&mut alloc, p2.clone(), 2, KV_PAGE_SIZE);

        assert_eq!(cache.len(), 2);
        assert_eq!(alloc.free_pages(), 2);

        // Touch p1 so p2 becomes LRU.
        let mut q1 = p1.clone();
        q1.push(999);
        assert_eq!(cache.match_longest(&q1, KV_PAGE_SIZE), Some((1, 2)));

        // Reclaiming 4 free pages evicts p2 first (2 -> 4 free pages) while preserving p1.
        cache.evict_lru_for_pages(&mut alloc, 4);
        assert_eq!(alloc.free_pages(), 4);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.match_longest(&q1, KV_PAGE_SIZE), Some((1, 2)));

        let mut q2 = p2;
        q2.push(999);
        assert_eq!(cache.match_longest(&q2, KV_PAGE_SIZE), None);

        cache.clear(&mut alloc);
        assert_eq!(alloc.free_pages(), 6);
    }
}
