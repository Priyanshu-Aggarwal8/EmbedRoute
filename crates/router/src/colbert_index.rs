//! Persistent ColBERT multi-vector index (`EMRTIDX4`).
//!
//! Stores per-document L2-normalized token embeddings keyed by `(doc_id, content_hash)` so
//! `maxsim` late-interaction reranking skips document re-encoding across restarts.

use std::collections::HashMap;
use std::path::Path;

use crate::wal::crc32;
use crate::{RouterError, write_atomic};

const COLBERT_MAGIC: &[u8; 8] = b"EMRTIDX4";
const COLBERT_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct ColBertDocEntry {
    pub doc_id: String,
    pub content_hash: u64,
    pub token_count: usize,
    pub embeddings: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ColBertIndex {
    dim: usize,
    entries: HashMap<String, ColBertDocEntry>,
}

pub fn content_hash_fnv1a(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in text.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

impl ColBertIndex {
    pub fn new(dim: usize) -> Result<Self, RouterError> {
        if dim == 0 {
            return Err(RouterError::InvalidState(
                "ColBERT index dim must be > 0".to_string(),
            ));
        }
        Ok(Self {
            dim,
            entries: HashMap::new(),
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, doc_id: &str, text: &str) -> Option<&[f32]> {
        let entry = self.entries.get(doc_id)?;
        if entry.content_hash != content_hash_fnv1a(text) {
            return None;
        }
        Some(&entry.embeddings)
    }

    pub fn upsert(
        &mut self,
        doc_id: impl Into<String>,
        text: &str,
        flat_token_embeddings: Vec<f32>,
    ) -> Result<(), RouterError> {
        if !flat_token_embeddings.len().is_multiple_of(self.dim) {
            return Err(RouterError::InvalidState(format!(
                "ColBERT embedding length {} is not a multiple of dim {}",
                flat_token_embeddings.len(),
                self.dim
            )));
        }
        let doc_id = doc_id.into();
        let token_count = flat_token_embeddings.len() / self.dim;
        self.entries.insert(
            doc_id.clone(),
            ColBertDocEntry {
                doc_id,
                content_hash: content_hash_fnv1a(text),
                token_count,
                embeddings: flat_token_embeddings,
            },
        );
        Ok(())
    }

    pub fn remove(&mut self, doc_id: &str) -> bool {
        self.entries.remove(doc_id).is_some()
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, RouterError> {
        let mut keys: Vec<&String> = self.entries.keys().collect();
        keys.sort();

        let mut payload = Vec::new();
        payload.extend_from_slice(&COLBERT_VERSION.to_le_bytes());
        payload.extend_from_slice(
            &u32::try_from(self.dim)
                .map_err(|_| RouterError::InvalidState("dim overflow".to_string()))?
                .to_le_bytes(),
        );
        payload.extend_from_slice(
            &u32::try_from(keys.len())
                .map_err(|_| RouterError::InvalidState("entry count overflow".to_string()))?
                .to_le_bytes(),
        );

        for key in keys {
            let entry = &self.entries[key];
            let id_bytes = entry.doc_id.as_bytes();
            let id_len = u32::try_from(id_bytes.len())
                .map_err(|_| RouterError::InvalidState("doc_id length overflow".to_string()))?;
            let tok_len = u32::try_from(entry.token_count)
                .map_err(|_| RouterError::InvalidState("token count overflow".to_string()))?;
            payload.extend_from_slice(&id_len.to_le_bytes());
            payload.extend_from_slice(id_bytes);
            payload.extend_from_slice(&entry.content_hash.to_le_bytes());
            payload.extend_from_slice(&tok_len.to_le_bytes());
            for &v in &entry.embeddings {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }

        let checksum = crc32(&payload);
        let mut out = Vec::with_capacity(COLBERT_MAGIC.len() + payload.len() + 4);
        out.extend_from_slice(COLBERT_MAGIC);
        out.extend_from_slice(&payload);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RouterError> {
        if bytes.len() < COLBERT_MAGIC.len() + 12 + 4 {
            return Err(RouterError::InvalidState(
                "ColBERT index truncated".to_string(),
            ));
        }
        if &bytes[..8] != COLBERT_MAGIC {
            return Err(RouterError::InvalidState(
                "invalid ColBERT index magic (expected EMRTIDX4)".to_string(),
            ));
        }
        let crc_off = bytes.len() - 4;
        let payload = &bytes[8..crc_off];
        let expected_crc = u32::from_le_bytes([
            bytes[crc_off],
            bytes[crc_off + 1],
            bytes[crc_off + 2],
            bytes[crc_off + 3],
        ]);
        let actual_crc = crc32(payload);
        if actual_crc != expected_crc {
            return Err(RouterError::InvalidState(format!(
                "ColBERT index CRC32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
            )));
        }

        let mut pos = 0_usize;
        let read_u32 = |pos: &mut usize| -> Result<u32, RouterError> {
            let slice = payload.get(*pos..*pos + 4).ok_or_else(|| {
                RouterError::InvalidState("unexpected EOF reading u32".to_string())
            })?;
            *pos += 4;
            Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        };
        let read_u64 = |pos: &mut usize| -> Result<u64, RouterError> {
            let slice = payload.get(*pos..*pos + 8).ok_or_else(|| {
                RouterError::InvalidState("unexpected EOF reading u64".to_string())
            })?;
            *pos += 8;
            Ok(u64::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]))
        };

        let version = read_u32(&mut pos)?;
        if version != COLBERT_VERSION {
            return Err(RouterError::InvalidState(format!(
                "unsupported ColBERT index version {version}"
            )));
        }
        let dim = read_u32(&mut pos)? as usize;
        if dim == 0 {
            return Err(RouterError::InvalidState(
                "ColBERT index dim must be > 0".to_string(),
            ));
        }
        let count = read_u32(&mut pos)? as usize;
        let mut entries = HashMap::with_capacity(count);
        for _ in 0..count {
            let id_len = read_u32(&mut pos)? as usize;
            let id_slice = payload.get(pos..pos + id_len).ok_or_else(|| {
                RouterError::InvalidState("unexpected EOF reading doc_id".to_string())
            })?;
            pos += id_len;
            let doc_id = String::from_utf8(id_slice.to_vec())
                .map_err(|e| RouterError::InvalidState(format!("invalid UTF-8 doc_id: {e}")))?;
            let content_hash = read_u64(&mut pos)?;
            let token_count = read_u32(&mut pos)? as usize;
            let float_count = token_count.checked_mul(dim).ok_or_else(|| {
                RouterError::InvalidState("ColBERT embedding count overflow".to_string())
            })?;
            let byte_count = float_count.checked_mul(4).ok_or_else(|| {
                RouterError::InvalidState("ColBERT byte count overflow".to_string())
            })?;
            let f_slice = payload.get(pos..pos + byte_count).ok_or_else(|| {
                RouterError::InvalidState("unexpected EOF reading embeddings".to_string())
            })?;
            pos += byte_count;
            let mut embeddings = Vec::with_capacity(float_count);
            for chunk in f_slice.as_chunks::<4>().0 {
                embeddings.push(f32::from_le_bytes(*chunk));
            }
            entries.insert(
                doc_id.clone(),
                ColBertDocEntry {
                    doc_id,
                    content_hash,
                    token_count,
                    embeddings,
                },
            );
        }
        if pos != payload.len() {
            return Err(RouterError::InvalidState(
                "trailing bytes in ColBERT index".to_string(),
            ));
        }
        Ok(Self { dim, entries })
    }

    pub fn save(&self, path: &Path) -> Result<(), RouterError> {
        let bytes = self.to_bytes()?;
        write_atomic(path, &bytes)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, RouterError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colbert_index_roundtrips_detects_edits_and_corruption() {
        let mut idx = ColBertIndex::new(3).unwrap();
        idx.upsert(
            "d1",
            "vulkan compute shader",
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        )
        .unwrap();
        idx.upsert("d2", "paged kv cache", vec![0.0, 0.0, 1.0])
            .unwrap();

        let bytes = idx.to_bytes().unwrap();
        assert_eq!(&bytes[..8], b"EMRTIDX4");
        let loaded = ColBertIndex::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.dim(), 3);
        assert_eq!(loaded.len(), 2);
        assert_eq!(
            loaded.get("d1", "vulkan compute shader"),
            Some(&[1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0][..])
        );
        // Content change invalidates cache lookup automatically.
        assert_eq!(loaded.get("d1", "different text"), None);

        // Bit flip caught by CRC32.
        let mut corrupt = bytes;
        corrupt[12] ^= 0xff;
        assert!(ColBertIndex::from_bytes(&corrupt).is_err());

        // Atomic save/load roundtrip.
        let tmp =
            std::env::temp_dir().join(format!("embedroute_colbert_{}.idx", std::process::id()));
        loaded.save(&tmp).unwrap();
        let reloaded = ColBertIndex::load(&tmp).unwrap();
        assert_eq!(reloaded.len(), 2);
        let _ = std::fs::remove_file(&tmp);
    }
}
