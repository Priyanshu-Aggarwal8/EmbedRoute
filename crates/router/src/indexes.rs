use std::collections::HashMap;

use embedroute_core::l2_normalize_cpu;

use super::{RouteDefinition, RouterConfig};

pub(super) fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub(super) fn hash_delimited(hash: u64, bytes: &[u8]) -> u64 {
    let h = fnv1a_update(hash, &(bytes.len() as u64).to_le_bytes());
    fnv1a_update(h, bytes)
}

pub(super) fn route_manifest_fingerprint(
    model_tag: &str,
    dim: usize,
    routes: &[RouteDefinition],
    config: &RouterConfig,
) -> u64 {
    let mut h = 0xcbf29ce484222325_u64;
    h = hash_delimited(h, model_tag.as_bytes());
    h = fnv1a_update(h, &(dim as u64).to_le_bytes());
    h = hash_delimited(
        h,
        config.document_prefix.as_deref().unwrap_or("").as_bytes(),
    );
    h = fnv1a_update(h, &(routes.len() as u64).to_le_bytes());
    for route in routes {
        h = hash_delimited(h, route.name.as_bytes());
        h = fnv1a_update(h, &route.threshold.to_bits().to_le_bytes());
        h = fnv1a_update(h, &(route.utterances.len() as u64).to_le_bytes());
        for utterance in &route.utterances {
            h = hash_delimited(h, utterance.as_bytes());
        }
    }
    if config.ivf_clusters > 0 {
        h = fnv1a_update(h, &(config.ivf_clusters as u64).to_le_bytes());
    }
    if config.hybrid_alpha > 0.0 {
        h = fnv1a_update(h, &config.hybrid_alpha.to_bits().to_le_bytes());
    }
    h
}

pub(super) fn tokenize_lexical(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                terms.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        terms.push(cur);
    }
    terms
}

#[derive(Debug, Clone)]
pub(super) struct SparseIndex {
    pub(super) df: HashMap<String, usize>,
    pub(super) idf: HashMap<String, f32>,
    pub(super) postings: HashMap<String, Vec<usize>>,
    pub(super) doc_tfs: Vec<HashMap<String, f32>>,
    pub(super) doc_lens: Vec<f32>,
    pub(super) doc_active: Vec<bool>,
    pub(super) active_docs: usize,
    pub(super) total_len: usize,
    pub(super) avgdl: f32,
}

impl SparseIndex {
    pub(super) fn empty() -> Self {
        Self {
            df: HashMap::new(),
            idf: HashMap::new(),
            postings: HashMap::new(),
            doc_tfs: Vec::new(),
            doc_lens: Vec::new(),
            doc_active: Vec::new(),
            active_docs: 0,
            total_len: 0,
            avgdl: 1.0,
        }
    }

    pub(super) fn from_routes(routes: &[RouteDefinition]) -> Self {
        let mut idx = Self::empty();
        let mut slot = 0_usize;
        for route in routes {
            for utt in &route.utterances {
                idx.set_slot(slot, utt);
                slot += 1;
            }
        }
        idx.recompute_stats();
        idx
    }

    pub(super) fn set_slot(&mut self, slot: usize, text: &str) {
        if slot < self.doc_active.len() && self.doc_active[slot] {
            self.remove_slot(slot);
        }
        while self.doc_tfs.len() <= slot {
            self.doc_tfs.push(HashMap::new());
            self.doc_lens.push(0.0);
            self.doc_active.push(false);
        }
        let toks = tokenize_lexical(text);
        let doc_len = toks.len();
        self.total_len += doc_len;
        let mut tf_map: HashMap<String, f32> = HashMap::new();
        for tok in toks {
            *tf_map.entry(tok).or_insert(0.0) += 1.0;
        }
        for term in tf_map.keys() {
            *self.df.entry(term.clone()).or_insert(0) += 1;
            self.postings.entry(term.clone()).or_default().push(slot);
        }
        self.doc_tfs[slot] = tf_map;
        self.doc_lens[slot] = doc_len as f32;
        self.doc_active[slot] = true;
        self.active_docs += 1;
    }

    pub(super) fn remove_slot(&mut self, slot: usize) {
        if slot >= self.doc_active.len() || !self.doc_active[slot] {
            return;
        }
        self.doc_active[slot] = false;
        self.active_docs = self.active_docs.saturating_sub(1);
        let old_tf = std::mem::take(&mut self.doc_tfs[slot]);
        let old_len: usize = old_tf.values().map(|&v| v.round() as usize).sum();
        self.total_len = self.total_len.saturating_sub(old_len);
        self.doc_lens[slot] = 0.0;
        for term in old_tf.keys() {
            let remove_term = if let Some(count) = self.df.get_mut(term) {
                *count = count.saturating_sub(1);
                *count == 0
            } else {
                false
            };
            if remove_term {
                self.df.remove(term);
                self.idf.remove(term);
                self.postings.remove(term);
            } else if let Some(slots) = self.postings.get_mut(term)
                && let Some(pos) = slots.iter().position(|&s| s == slot)
            {
                slots.swap_remove(pos);
            }
        }
    }

    pub(super) fn recompute_stats(&mut self) {
        let n = self.active_docs.max(1) as f32;
        self.avgdl = (self.total_len as f32 / n).max(1.0);
        self.idf.clear();
        self.idf.reserve(self.df.len());
        for (term, &count) in &self.df {
            let c = count as f32;
            let weight = (((n - c + 0.5) / (c + 0.5)) + 1.0).ln().max(0.0);
            self.idf.insert(term.clone(), weight);
        }
    }

    pub(super) fn score_query(&self, query: &str) -> Vec<f32> {
        let mut scores = vec![0.0_f32; self.doc_tfs.len()];
        let q_terms = tokenize_lexical(query);
        if q_terms.is_empty() || self.active_docs == 0 {
            return scores;
        }
        let k1 = 1.5_f32;
        let b = 0.75_f32;
        let mut max_possible = 0.0_f32;
        let mut uniq_q: Vec<(&str, f32)> = Vec::new();
        for term in &q_terms {
            if let Some(&w) = self.idf.get(term)
                && !uniq_q.iter().any(|(t, _)| *t == term.as_str())
            {
                max_possible += w * (k1 + 1.0);
                uniq_q.push((term.as_str(), w));
            }
        }
        if max_possible <= 0.0 {
            return scores;
        }

        for &(term, idf_w) in &uniq_q {
            if let Some(slots) = self.postings.get(term) {
                for &slot in slots {
                    if !self.doc_active[slot] {
                        continue;
                    }
                    if let Some(&tf) = self.doc_tfs[slot].get(term) {
                        let dl = self.doc_lens[slot];
                        let norm = k1 * (1.0 - b + b * (dl / self.avgdl));
                        scores[slot] += idf_w * ((tf * (k1 + 1.0)) / (tf + norm));
                    }
                }
            }
        }
        for (slot, score) in scores.iter_mut().enumerate() {
            if self.doc_active[slot] {
                *score = (*score / max_possible).clamp(0.0, 1.0);
            } else {
                *score = 0.0;
            }
        }
        scores
    }
}

#[derive(Debug, Clone)]
pub(super) struct IvfIndex {
    pub(super) centroids: Vec<f32>,
    pub(super) num_clusters: usize,
    pub(super) nprobe: usize,
    pub(super) buckets: Vec<Vec<usize>>,
    pub(super) build_active_count: usize,
}

impl IvfIndex {
    pub(super) fn build(
        matrix: &[f32],
        num_utt: usize,
        dim: usize,
        clusters: usize,
        nprobe: usize,
    ) -> Option<Self> {
        if clusters == 0 || num_utt <= clusters || dim == 0 {
            return None;
        }
        let active_rows: Vec<usize> = (0..num_utt).collect();
        Self::build_active(matrix, &active_rows, dim, clusters, nprobe)
    }

    pub(super) fn build_active(
        matrix: &[f32],
        active_rows: &[usize],
        dim: usize,
        clusters: usize,
        nprobe: usize,
    ) -> Option<Self> {
        let num_active = active_rows.len();
        if clusters == 0 || num_active <= clusters || dim == 0 {
            return None;
        }
        let k = clusters.min(num_active);
        let probe = nprobe.clamp(1, k);
        let mut centroids = Vec::with_capacity(k * dim);
        for c in 0..k {
            let src_slot = active_rows[(c * num_active) / k];
            centroids.extend_from_slice(&matrix[src_slot * dim..(src_slot + 1) * dim]);
        }

        let mut assign = vec![0_usize; num_active];
        for _iter in 0..8 {
            let mut sums = vec![0.0_f32; k * dim];
            let mut counts = vec![0_usize; k];
            for (&u_idx, slot) in active_rows.iter().zip(assign.iter_mut()) {
                let row = &matrix[u_idx * dim..(u_idx + 1) * dim];
                let mut best_c = 0_usize;
                let mut best_sim = f32::NEG_INFINITY;
                for c in 0..k {
                    let c_row = &centroids[c * dim..(c + 1) * dim];
                    let sim: f32 = row.iter().zip(c_row.iter()).map(|(a, b)| a * b).sum();
                    if sim > best_sim {
                        best_sim = sim;
                        best_c = c;
                    }
                }
                *slot = best_c;
                counts[best_c] += 1;
                let sum_slice = &mut sums[best_c * dim..(best_c + 1) * dim];
                for (dst, &val) in sum_slice.iter_mut().zip(row.iter()) {
                    *dst += val;
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    let norm = l2_normalize_cpu(&sums[c * dim..(c + 1) * dim]);
                    centroids[c * dim..(c + 1) * dim].copy_from_slice(&norm);
                }
            }
        }

        let mut buckets = vec![Vec::new(); k];
        for (&u_idx, &c) in active_rows.iter().zip(assign.iter()) {
            buckets[c].push(u_idx);
        }
        Some(Self {
            centroids,
            num_clusters: k,
            nprobe: probe,
            buckets,
            build_active_count: num_active,
        })
    }

    pub(super) fn remove_slots(&mut self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let mut sorted = slots.to_vec();
        sorted.sort_unstable();
        for bucket in &mut self.buckets {
            bucket.retain(|u| sorted.binary_search(u).is_err());
        }
    }

    pub(super) fn insert_rows(&mut self, matrix: &[f32], dim: usize, slots: &[usize]) {
        for &slot in slots {
            let row = &matrix[slot * dim..(slot + 1) * dim];
            let mut best_c = 0_usize;
            let mut best_sim = f32::NEG_INFINITY;
            for c in 0..self.num_clusters {
                let c_row = &self.centroids[c * dim..(c + 1) * dim];
                let sim: f32 = row.iter().zip(c_row.iter()).map(|(a, b)| a * b).sum();
                if sim > best_sim {
                    best_sim = sim;
                    best_c = c;
                }
            }
            self.buckets[best_c].push(slot);
        }
    }

    pub(super) fn score_query(
        &self,
        matrix: &[f32],
        num_utt: usize,
        dim: usize,
        query_vec: &[f32],
    ) -> Vec<f32> {
        let mut cluster_scores: Vec<(usize, f32)> = (0..self.num_clusters)
            .map(|c| {
                let c_row = &self.centroids[c * dim..(c + 1) * dim];
                let sim: f32 = c_row.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
                (c, sim)
            })
            .collect();
        let probe = self.nprobe.min(self.num_clusters);
        if probe < cluster_scores.len() {
            cluster_scores.select_nth_unstable_by(probe - 1, |a, b| b.1.total_cmp(&a.1));
            cluster_scores.truncate(probe);
        }

        let mut scores = vec![f32::NEG_INFINITY; num_utt];
        for (c, _) in cluster_scores {
            for &u_idx in &self.buckets[c] {
                let row = &matrix[u_idx * dim..(u_idx + 1) * dim];
                let dot: f32 = row.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
                scores[u_idx] = dot;
            }
        }
        scores
    }
}
