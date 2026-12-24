use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::TokenBucketLimiter;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TenantSpec {
    pub id: String,
    pub key_sha256: String,
    #[serde(default)]
    pub rps: Option<f64>,
    #[serde(default)]
    pub admin: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TenantsFile {
    pub tenants: Vec<TenantSpec>,
}

#[derive(Debug, Clone)]
pub struct TenantContext {
    pub id: String,
    pub is_admin: bool,
}

struct TenantEntry {
    id: String,
    key_sha256_lower: String,
    limiter: Option<TokenBucketLimiter>,
    is_admin: bool,
}

pub struct TenantRegistry {
    entries: Vec<TenantEntry>,
}

impl TenantRegistry {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let parsed: TenantsFile = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        Self::from_specs(parsed.tenants)
    }

    pub fn from_specs(specs: Vec<TenantSpec>) -> Result<Self, String> {
        let mut entries = Vec::with_capacity(specs.len());
        for spec in specs {
            let id = spec.id.trim().to_string();
            if id.is_empty() {
                return Err("tenant id must be non-empty".to_string());
            }
            let hash = spec.key_sha256.trim().to_ascii_lowercase();
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "tenant '{id}' key_sha256 must be a 64-char hex SHA-256 digest"
                ));
            }
            let limiter = spec
                .rps
                .filter(|&r| r > 0.0 && r.is_finite())
                .map(TokenBucketLimiter::new);
            entries.push(TenantEntry {
                id,
                key_sha256_lower: hash,
                limiter,
                is_admin: spec.admin,
            });
        }
        Ok(Self { entries })
    }

    pub fn authenticate(&self, auth_header: Option<&str>) -> Option<(TenantContext, bool)> {
        let raw = auth_header?;
        let token = raw
            .strip_prefix("Bearer ")
            .or_else(|| raw.strip_prefix("bearer "))
            .unwrap_or(raw)
            .trim();
        if token.is_empty() {
            return None;
        }
        let digest = sha256_hex(token.as_bytes());
        let mut matched: Option<&TenantEntry> = None;
        for entry in &self.entries {
            if constant_time_eq(digest.as_bytes(), entry.key_sha256_lower.as_bytes()) {
                matched = Some(entry);
            }
        }
        let entry = matched?;
        let allowed = entry.limiter.as_ref().is_none_or(TokenBucketLimiter::allow);
        Some((
            TenantContext {
                id: entry.id.clone(),
                is_admin: entry.is_admin,
            },
            allowed,
        ))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

pub fn sanitize_tenant_header(raw: Option<&str>) -> Option<Arc<str>> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return None;
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        Some(Arc::from(trimmed))
    } else {
        None
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).next_multiple_of(64));
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn tenant_registry_authenticates_and_rate_limits_per_tenant() {
        let reg = TenantRegistry::from_specs(vec![
            TenantSpec {
                id: "acme".to_string(),
                key_sha256: sha256_hex(b"acme-key"),
                rps: Some(1.0),
                admin: false,
            },
            TenantSpec {
                id: "ops".to_string(),
                key_sha256: sha256_hex(b"ops-key"),
                rps: None,
                admin: true,
            },
        ])
        .unwrap();

        let (t1, ok1) = reg.authenticate(Some("Bearer acme-key")).unwrap();
        assert_eq!(t1.id, "acme");
        assert!(!t1.is_admin);
        assert!(ok1);
        let (_, ok2) = reg.authenticate(Some("Bearer acme-key")).unwrap();
        assert!(!ok2);

        let (t_ops, ok_ops) = reg.authenticate(Some("Bearer ops-key")).unwrap();
        assert_eq!(t_ops.id, "ops");
        assert!(t_ops.is_admin);
        assert!(ok_ops);

        assert!(reg.authenticate(Some("Bearer wrong")).is_none());
    }
}
