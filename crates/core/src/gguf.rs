use std::collections::HashMap;
use std::path::Path;

use crate::{
    CoreError, ModernBertConfig, ModernBertLayerWeights, ModernBertWeights, PoolingStrategy,
    Tensor, TensorShape, f16_bits_to_f32, transpose_2d_cpu,
};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
}

impl GgmlType {
    fn from_u32(v: u32) -> Result<Self, CoreError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            other => Err(CoreError::WeightLoad {
                name: "gguf".to_string(),
                reason: format!("unsupported ggml_type {other}"),
            }),
        }
    }

    fn byte_size(self, num_elems: usize) -> Result<usize, CoreError> {
        match self {
            Self::F32 => Ok(num_elems * 4),
            Self::F16 => Ok(num_elems * 2),
            Self::Q4_0 => {
                if !num_elems.is_multiple_of(32) {
                    return Err(CoreError::InvalidConfig(
                        "Q4_0 tensor element count must be multiple of 32".to_string(),
                    ));
                }
                Ok((num_elems / 32) * 18)
            }
            Self::Q8_0 => {
                if !num_elems.is_multiple_of(32) {
                    return Err(CoreError::InvalidConfig(
                        "Q8_0 tensor element count must be multiple of 32".to_string(),
                    ));
                }
                Ok((num_elems / 32) * 34)
            }
            Self::Q4K => {
                if !num_elems.is_multiple_of(256) {
                    return Err(CoreError::InvalidConfig(
                        "Q4_K tensor element count must be multiple of 256".to_string(),
                    ));
                }
                Ok((num_elems / 256) * 144)
            }
            Self::Q6K => {
                if !num_elems.is_multiple_of(256) {
                    return Err(CoreError::InvalidConfig(
                        "Q6_K tensor element count must be multiple of 256".to_string(),
                    ));
                }
                Ok((num_elems / 256) * 210)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::I64(v) if v >= 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub struct GgufFile<'a> {
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    data: &'a [u8],
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], CoreError> {
        if self.pos + len > self.bytes.len() {
            return Err(CoreError::WeightLoad {
                name: "gguf".to_string(),
                reason: "unexpected EOF parsing GGUF".to_string(),
            });
        }
        let slice = &self.bytes[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, CoreError> {
        Ok(self.read_exact(1)?[0])
    }
    fn read_u16(&mut self) -> Result<u16, CoreError> {
        Ok(u16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, CoreError> {
        Ok(i16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, CoreError> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, CoreError> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, CoreError> {
        Ok(f32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, CoreError> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, CoreError> {
        Ok(i64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, CoreError> {
        Ok(f64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_string(&mut self) -> Result<String, CoreError> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| CoreError::WeightLoad {
            name: "gguf".to_string(),
            reason: "string length overflow".to_string(),
        })?;
        let raw = self.read_exact(len)?;
        String::from_utf8(raw.to_vec()).map_err(|e| CoreError::WeightLoad {
            name: "gguf".to_string(),
            reason: e.to_string(),
        })
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, CoreError> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count =
                    usize::try_from(self.read_u64()?).map_err(|_| CoreError::WeightLoad {
                        name: "gguf".to_string(),
                        reason: "array count overflow".to_string(),
                    })?;
                let mut items = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    items.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(CoreError::WeightLoad {
                name: "gguf".to_string(),
                reason: format!("unsupported metadata value type {other}"),
            }),
        }
    }
}

pub fn is_gguf_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == GGUF_MAGIC
}

impl<'a> GgufFile<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, CoreError> {
        let mut c = Cursor { bytes, pos: 0 };
        let magic = c.read_exact(4)?;
        if magic != GGUF_MAGIC {
            return Err(CoreError::WeightLoad {
                name: "gguf".to_string(),
                reason: "invalid GGUF magic bytes".to_string(),
            });
        }
        let version = c.read_u32()?;
        if !(2..=3).contains(&version) {
            return Err(CoreError::WeightLoad {
                name: "gguf".to_string(),
                reason: format!("unsupported GGUF version {version}"),
            });
        }
        let tensor_count = usize::try_from(c.read_u64()?).map_err(|_| CoreError::WeightLoad {
            name: "gguf".to_string(),
            reason: "tensor count overflow".to_string(),
        })?;
        let kv_count = usize::try_from(c.read_u64()?).map_err(|_| CoreError::WeightLoad {
            name: "gguf".to_string(),
            reason: "kv count overflow".to_string(),
        })?;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = c.read_string()?;
            let vtype = c.read_u32()?;
            let val = c.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = c.read_string()?;
            let ndims = c.read_u32()? as usize;
            let mut ggml_dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                ggml_dims.push(c.read_u64()? as usize);
            }
            // GGUF stores innermost dim first; reverse to row-major [rows, cols].
            ggml_dims.reverse();
            let ggml_type = GgmlType::from_u32(c.read_u32()?)?;
            let offset = c.read_u64()? as usize;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims: ggml_dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_usize)
            .filter(|&a| a.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);
        let data_offset = c.pos.div_ceil(alignment) * alignment;
        if data_offset > bytes.len() {
            return Err(CoreError::WeightLoad {
                name: "gguf".to_string(),
                reason: "GGUF tensor data offset out of bounds".to_string(),
            });
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            data: &bytes[data_offset..],
        })
    }

    pub fn decode_tensor(&self, name: &str, expected_shape: &[usize]) -> Result<Tensor, CoreError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| CoreError::WeightLoad {
                name: name.to_string(),
                reason: "missing tensor in GGUF".to_string(),
            })?;
        if info.dims != expected_shape {
            return Err(CoreError::WeightLoad {
                name: name.to_string(),
                reason: format!("expected dims {:?}, got {:?}", expected_shape, info.dims),
            });
        }
        let num_elems: usize = expected_shape.iter().product();
        let byte_len = info.ggml_type.byte_size(num_elems)?;
        if info.offset + byte_len > self.data.len() {
            return Err(CoreError::WeightLoad {
                name: name.to_string(),
                reason: "tensor byte slice exceeds GGUF data".to_string(),
            });
        }
        let raw = &self.data[info.offset..info.offset + byte_len];
        let values = decode_ggml_slice(raw, info.ggml_type, num_elems);
        Tensor::new(values, TensorShape::new(expected_shape.to_vec())?)
    }

    pub fn infer_causal_config(&self) -> Result<ModernBertConfig, CoreError> {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("llama");
        let meta_usize = |suffix: &str| {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(GgufValue::as_usize)
        };
        let meta_f32 = |suffix: &str| {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(GgufValue::as_f32)
        };

        let emb = self
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| CoreError::WeightLoad {
                name: "token_embd.weight".to_string(),
                reason: "missing token_embd.weight in GGUF".to_string(),
            })?;
        if emb.dims.len() != 2 {
            return Err(CoreError::InvalidConfig(
                "token_embd.weight must be 2D".to_string(),
            ));
        }

        let vocab_size = emb.dims[0];
        let hidden_size = meta_usize("embedding_length").unwrap_or(emb.dims[1]);
        let num_hidden_layers = meta_usize("block_count").ok_or_else(|| {
            CoreError::InvalidConfig(format!("missing {arch}.block_count in GGUF metadata"))
        })?;
        let num_attention_heads = meta_usize("attention.head_count").ok_or_else(|| {
            CoreError::InvalidConfig(format!(
                "missing {arch}.attention.head_count in GGUF metadata"
            ))
        })?;
        let num_kv_heads = meta_usize("attention.head_count_kv").unwrap_or(num_attention_heads);
        let intermediate_size = meta_usize("feed_forward_length").ok_or_else(|| {
            CoreError::InvalidConfig(format!(
                "missing {arch}.feed_forward_length in GGUF metadata"
            ))
        })?;
        let max_seq_len = meta_usize("context_length").unwrap_or(2048);
        let norm_eps = meta_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = meta_f32("rope.freq_base").unwrap_or(10_000.0);

        let cfg = ModernBertConfig {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_kv_heads,
            intermediate_size,
            max_seq_len,
            norm_eps,
            rope_theta,
            pooling: PoolingStrategy::LastToken,
            is_causal: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

fn decode_ggml_slice(raw: &[u8], kind: GgmlType, num_elems: usize) -> Vec<f32> {
    match kind {
        GgmlType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        GgmlType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity(num_elems);
            for block in raw.as_chunks::<34>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for &q in &block[2..34] {
                    out.push(f32::from(q as i8) * d);
                }
            }
            out
        }
        GgmlType::Q4_0 => {
            let mut out = vec![0.0_f32; num_elems];
            for (b_idx, block) in raw.as_chunks::<18>().0.iter().enumerate() {
                let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dst = &mut out[b_idx * 32..(b_idx + 1) * 32];
                for (j, &packed) in block[2..18].iter().enumerate() {
                    let lo = i32::from(packed & 0x0f) - 8;
                    let hi = i32::from(packed >> 4) - 8;
                    dst[j] = (lo as f32) * d;
                    dst[j + 16] = (hi as f32) * d;
                }
            }
            out
        }
        GgmlType::Q4K => decode_q4_k(raw, num_elems),
        GgmlType::Q6K => decode_q6_k(raw, num_elems),
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

pub fn pack_q4_k_matrix_row_major(weight: &Tensor) -> Result<Vec<u32>, CoreError> {
    let (k, n) = weight.dims_2d()?;
    if k == 0 {
        return Err(CoreError::InvalidConfig(
            "Q4_K packing requires non-zero inner dimension k".to_string(),
        ));
    }
    let blocks_per_row = k.div_ceil(256);
    let w = weight.as_slice();
    let mut raw_bytes = vec![0_u8; n * blocks_per_row * 144];
    for col in 0..n {
        let read_w = |row: usize| if row < k { w[row * n + col] } else { 0.0_f32 };
        for blk in 0..blocks_per_row {
            let mut sub_scales = [0.0_f32; 8];
            let mut sub_mins = [0.0_f32; 8];
            let mut sub_max_scale = 0.0_f32;
            let mut sub_max_min = 0.0_f32;
            for sub in 0..8 {
                let mut vmin = f32::INFINITY;
                let mut vmax = f32::NEG_INFINITY;
                let k_base = blk * 256 + sub * 32;
                for i in 0..32 {
                    let val = read_w(k_base + i);
                    vmin = vmin.min(val);
                    vmax = vmax.max(val);
                }
                let m = (-vmin).max(0.0);
                let hi = vmax.max(0.0);
                let sc = (hi + m) / 15.0;
                sub_scales[sub] = sc;
                sub_mins[sub] = m;
                sub_max_scale = sub_max_scale.max(sc);
                sub_max_min = sub_max_min.max(m);
            }
            let d = sub_max_scale / 63.0;
            let dmin = sub_max_min / 63.0;
            let d_f16 = crate::ops::f32_to_f16_bits(d);
            let dmin_f16 = crate::ops::f32_to_f16_bits(dmin);
            let d_eff = f16_bits_to_f32(d_f16);
            let dmin_eff = f16_bits_to_f32(dmin_f16);

            let mut sc_q = [0_u8; 8];
            let mut mn_q = [0_u8; 8];
            for sub in 0..8 {
                sc_q[sub] = if d_eff > 0.0 {
                    ((sub_scales[sub] / d_eff).round() as i32).clamp(0, 63) as u8
                } else {
                    0
                };
                mn_q[sub] = if dmin_eff > 0.0 {
                    ((sub_mins[sub] / dmin_eff).round() as i32).clamp(0, 63) as u8
                } else {
                    0
                };
            }

            let mut scales_12 = [0_u8; 12];
            for j in 0..4 {
                scales_12[j] = sc_q[j] & 63;
                scales_12[j + 4] = mn_q[j] & 63;
            }
            for j in 4..8 {
                scales_12[j + 4] = (sc_q[j] & 0x0f) | ((mn_q[j] & 0x0f) << 4);
                scales_12[j - 4] |= (sc_q[j] >> 4) << 6;
                scales_12[j] |= (mn_q[j] >> 4) << 6;
            }

            let dst = &mut raw_bytes[(col * blocks_per_row + blk) * 144..][..144];
            dst[0..2].copy_from_slice(&d_f16.to_le_bytes());
            dst[2..4].copy_from_slice(&dmin_f16.to_le_bytes());
            dst[4..16].copy_from_slice(&scales_12);

            for chunk in 0..4 {
                let s_lo = d_eff * f32::from(sc_q[chunk * 2]);
                let m_lo = dmin_eff * f32::from(mn_q[chunk * 2]);
                let s_hi = d_eff * f32::from(sc_q[chunk * 2 + 1]);
                let m_hi = dmin_eff * f32::from(mn_q[chunk * 2 + 1]);
                let k_chunk = blk * 256 + chunk * 64;
                for l in 0..32 {
                    let v_lo = read_w(k_chunk + l);
                    let v_hi = read_w(k_chunk + 32 + l);
                    let q_lo = if s_lo > 0.0 {
                        (((v_lo + m_lo) / s_lo).round() as i32).clamp(0, 15) as u8
                    } else {
                        0
                    };
                    let q_hi = if s_hi > 0.0 {
                        (((v_hi + m_hi) / s_hi).round() as i32).clamp(0, 15) as u8
                    } else {
                        0
                    };
                    dst[16 + chunk * 32 + l] = q_lo | (q_hi << 4);
                }
            }
        }
    }
    let words = raw_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    Ok(words)
}

pub fn decode_q4_k(raw: &[u8], num_elems: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elems);
    for block in raw.as_chunks::<144>().0 {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let min = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; 12] = block[4..16].try_into().unwrap();
        let qs = &block[16..144];
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = min * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = min * f32::from(m2);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for &byte in q {
                out.push(d1 * f32::from(byte & 0x0f) - min1);
            }
            for &byte in q {
                out.push(d2 * f32::from(byte >> 4) - min2);
            }
        }
    }
    out
}

fn decode_q6_k(raw: &[u8], num_elems: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_elems];
    for (b_idx, block) in raw.as_chunks::<210>().0.iter().enumerate() {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = f16_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let base = b_idx * 256;
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let dst = &mut out[base + half * 128..base + (half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let d1 = d * f32::from(sc[is] as i8);
                let d2 = d * f32::from(sc[is + 2] as i8);
                let d3 = d * f32::from(sc[is + 4] as i8);
                let d4 = d * f32::from(sc[is + 6] as i8);
                let ql1 = ql[l];
                let ql2 = ql[l + 32];
                let qhb = qh[l];
                let q1 = i32::from((ql1 & 0x0f) | ((qhb & 0x03) << 4)) - 32;
                let q2 = i32::from((ql2 & 0x0f) | (((qhb >> 2) & 0x03) << 4)) - 32;
                let q3 = i32::from((ql1 >> 4) | (((qhb >> 4) & 0x03) << 4)) - 32;
                let q4 = i32::from((ql2 >> 4) | (((qhb >> 6) & 0x03) << 4)) - 32;
                dst[l] = d1 * (q1 as f32);
                dst[l + 32] = d2 * (q2 as f32);
                dst[l + 64] = d3 * (q3 as f32);
                dst[l + 96] = d4 * (q4 as f32);
            }
        }
    }
    out
}

pub fn load_modernbert_from_gguf_file(
    path: impl AsRef<Path>,
    config_override: Option<ModernBertConfig>,
) -> Result<ModernBertWeights, CoreError> {
    let bytes = std::fs::read(path)?;
    load_modernbert_from_gguf_bytes(&bytes, config_override)
}

pub fn load_modernbert_from_gguf_bytes(
    bytes: &[u8],
    config_override: Option<ModernBertConfig>,
) -> Result<ModernBertWeights, CoreError> {
    let gguf = GgufFile::from_bytes(bytes)?;
    let config = match config_override {
        Some(c) => {
            c.validate()?;
            c
        }
        None => gguf.infer_causal_config()?,
    };
    let h = config.hidden_size;
    let head_dim = h / config.num_attention_heads;
    let kv_h = config.effective_kv_heads() * head_dim;
    let inter = config.intermediate_size;

    let word_embeddings = gguf.decode_tensor("token_embd.weight", &[config.vocab_size, h])?;
    let final_norm_w = if gguf.tensors.contains_key("output_norm.weight") {
        gguf.decode_tensor("output_norm.weight", &[h])?
    } else {
        Tensor::new(vec![1.0_f32; h], TensorShape::new(vec![h])?)?
    };
    let lm_head_w = if gguf.tensors.contains_key("output.weight") {
        Some(transpose_2d_cpu(
            &gguf.decode_tensor("output.weight", &[config.vocab_size, h])?,
        )?)
    } else {
        None
    };

    let zero_bias = |len: usize| Tensor::new(vec![0.0_f32; len], TensorShape::new(vec![len])?);
    let opt_bias = |name: &str, len: usize| -> Result<Tensor, CoreError> {
        if gguf.tensors.contains_key(name) {
            gguf.decode_tensor(name, &[len])
        } else {
            zero_bias(len)
        }
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let attn_norm_w = gguf.decode_tensor(&format!("blk.{i}.attn_norm.weight"), &[h])?;
        let w_q =
            transpose_2d_cpu(&gguf.decode_tensor(&format!("blk.{i}.attn_q.weight"), &[h, h])?)?;
        let w_k =
            transpose_2d_cpu(&gguf.decode_tensor(&format!("blk.{i}.attn_k.weight"), &[kv_h, h])?)?;
        let w_v =
            transpose_2d_cpu(&gguf.decode_tensor(&format!("blk.{i}.attn_v.weight"), &[kv_h, h])?)?;
        let w_o = transpose_2d_cpu(
            &gguf.decode_tensor(&format!("blk.{i}.attn_output.weight"), &[h, h])?,
        )?;
        let ffn_norm_w = gguf.decode_tensor(&format!("blk.{i}.ffn_norm.weight"), &[h])?;
        let w_gate = transpose_2d_cpu(
            &gguf.decode_tensor(&format!("blk.{i}.ffn_gate.weight"), &[inter, h])?,
        )?;
        let w_up =
            transpose_2d_cpu(&gguf.decode_tensor(&format!("blk.{i}.ffn_up.weight"), &[inter, h])?)?;
        let w_down = transpose_2d_cpu(
            &gguf.decode_tensor(&format!("blk.{i}.ffn_down.weight"), &[h, inter])?,
        )?;

        layers.push(ModernBertLayerWeights {
            attn_norm_w,
            w_q,
            b_q: opt_bias(&format!("blk.{i}.attn_q.bias"), h)?,
            w_k,
            b_k: opt_bias(&format!("blk.{i}.attn_k.bias"), kv_h)?,
            w_v,
            b_v: opt_bias(&format!("blk.{i}.attn_v.bias"), kv_h)?,
            w_o,
            b_o: opt_bias(&format!("blk.{i}.attn_output.bias"), h)?,
            ffn_norm_w,
            w_gate,
            b_gate: zero_bias(inter)?,
            w_up,
            b_up: zero_bias(inter)?,
            w_down,
            b_down: zero_bias(h)?,
        });
    }

    Ok(ModernBertWeights {
        config,
        word_embeddings,
        final_norm_w,
        lm_head_w,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f32_to_f16_bits;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
        push_str(out, k);
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_str(out, v);
    }

    fn push_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
        push_str(out, k);
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
        push_str(out, k);
        out.extend_from_slice(&6_u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for blk in vals.as_chunks::<32>().0 {
            let max_abs = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            out.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
            for &v in blk {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        out
    }

    #[test]
    fn loads_gguf_v3_with_q8_0_and_f16_tensors_into_modernbert_weights() {
        let vocab = 16_usize;
        let h = 32_usize;
        let kv_h = 16_usize;
        let inter = 64_usize;

        let tensors_raw: Vec<(&str, [usize; 2], GgmlType, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                [vocab, h],
                GgmlType::F16,
                (0..vocab * h)
                    .flat_map(|i| f32_to_f16_bits(((i % 7) as f32) * 0.05).to_le_bytes())
                    .collect(),
            ),
            (
                "output_norm.weight",
                [h, 0],
                GgmlType::F32,
                vec![1.0_f32; h]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            (
                "blk.0.attn_norm.weight",
                [h, 0],
                GgmlType::F32,
                vec![1.0_f32; h]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            (
                "blk.0.attn_q.weight",
                [h, h],
                GgmlType::Q8_0,
                encode_q8_0(&vec![0.02_f32; h * h]),
            ),
            (
                "blk.0.attn_k.weight",
                [kv_h, h],
                GgmlType::Q8_0,
                encode_q8_0(&vec![-0.01_f32; kv_h * h]),
            ),
            (
                "blk.0.attn_v.weight",
                [kv_h, h],
                GgmlType::Q8_0,
                encode_q8_0(&vec![0.015_f32; kv_h * h]),
            ),
            (
                "blk.0.attn_output.weight",
                [h, h],
                GgmlType::F32,
                vec![0.01_f32; h * h]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            (
                "blk.0.ffn_norm.weight",
                [h, 0],
                GgmlType::F32,
                vec![1.0_f32; h]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            (
                "blk.0.ffn_gate.weight",
                [inter, h],
                GgmlType::Q8_0,
                encode_q8_0(&vec![0.02_f32; inter * h]),
            ),
            (
                "blk.0.ffn_up.weight",
                [inter, h],
                GgmlType::Q8_0,
                encode_q8_0(&vec![-0.01_f32; inter * h]),
            ),
            (
                "blk.0.ffn_down.weight",
                [h, inter],
                GgmlType::F32,
                vec![0.01_f32; h * inter]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&(tensors_raw.len() as u64).to_le_bytes());
        buf.extend_from_slice(&8_u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "qwen2");
        push_kv_u32(&mut buf, "qwen2.embedding_length", h as u32);
        push_kv_u32(&mut buf, "qwen2.block_count", 1);
        push_kv_u32(&mut buf, "qwen2.attention.head_count", 4);
        push_kv_u32(&mut buf, "qwen2.attention.head_count_kv", 2);
        push_kv_u32(&mut buf, "qwen2.feed_forward_length", inter as u32);
        push_kv_u32(&mut buf, "qwen2.context_length", 128);
        push_kv_f32(&mut buf, "qwen2.attention.layer_norm_rms_epsilon", 1e-6);

        let mut data_blob = Vec::new();
        for (name, shape, kind, tbytes) in &tensors_raw {
            push_str(&mut buf, name);
            if shape[1] == 0 {
                buf.extend_from_slice(&1_u32.to_le_bytes());
                buf.extend_from_slice(&(shape[0] as u64).to_le_bytes());
            } else {
                buf.extend_from_slice(&2_u32.to_le_bytes());
                buf.extend_from_slice(&(shape[1] as u64).to_le_bytes());
                buf.extend_from_slice(&(shape[0] as u64).to_le_bytes());
            }
            buf.extend_from_slice(&(*kind as u32).to_le_bytes());
            let offset = data_blob.len() as u64;
            buf.extend_from_slice(&offset.to_le_bytes());
            data_blob.extend_from_slice(tbytes);
            while !data_blob.len().is_multiple_of(DEFAULT_ALIGNMENT) {
                data_blob.push(0);
            }
        }
        while !buf.len().is_multiple_of(DEFAULT_ALIGNMENT) {
            buf.push(0);
        }
        buf.extend_from_slice(&data_blob);

        assert!(is_gguf_bytes(&buf));
        let weights = load_modernbert_from_gguf_bytes(&buf, None).expect("parse gguf");
        assert_eq!(weights.config.hidden_size, h);
        assert_eq!(weights.config.num_kv_heads, 2);
        let logits = weights.next_token_logits_cpu(&[1, 2, 3]).unwrap();
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn decodes_q4_k_and_q6_k_superblocks_matching_ggml_spec() {
        let mut q4k = [0_u8; 144];
        q4k[0..2].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
        q4k[2..4].copy_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
        let sc: [u8; 8] = [2, 3, 4, 5, 18, 20, 22, 24];
        let mn: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        for j in 0..4 {
            q4k[4 + j] = (sc[j] & 0x3f) | ((sc[j + 4] >> 4) << 6);
            q4k[4 + j + 4] = (mn[j] & 0x3f) | ((mn[j + 4] >> 4) << 6);
            q4k[4 + j + 8] = (sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4);
        }
        for i in 0..128 {
            q4k[16 + i] = ((i % 15) as u8) | ((((i + 3) % 15) as u8) << 4);
        }
        let decoded_q4k = decode_ggml_slice(&q4k, GgmlType::Q4K, 256);
        assert_eq!(decoded_q4k.len(), 256);
        assert!((decoded_q4k[0] - 0.5 * 2.0 * 0.0 + 0.25 * 1.0).abs() < 1e-4);
        assert!((decoded_q4k[32] - (0.5 * 3.0 * 3.0 - 0.25 * 2.0)).abs() < 1e-4);
        assert!((decoded_q4k[224] - (0.5 * 24.0 * 9.0 - 0.25 * 8.0)).abs() < 1e-4);

        let mut q6k = [0_u8; 210];
        q6k[208..210].copy_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
        for i in 0..16 {
            q6k[192 + i] = ((i as i8) - 4) as u8;
        }
        let mut expected_q6k = Vec::with_capacity(256);
        let mut q_vals = [0_u8; 256];
        for (i, q) in q_vals.iter_mut().enumerate() {
            *q = (i % 64) as u8;
            let sb = i / 16;
            let sc = q6k[192 + sb] as i8;
            expected_q6k.push(0.25 * f32::from(sc) * ((i32::from(*q) - 32) as f32));
        }
        for half in 0..2 {
            let j = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            for l in 0..32 {
                let q1 = q_vals[j + l] & 0x0f;
                let q2 = q_vals[j + l + 32] & 0x0f;
                let q3 = q_vals[j + l + 64] & 0x0f;
                let q4 = q_vals[j + l + 96] & 0x0f;
                q6k[ql_off + l] = q1 | (q3 << 4);
                q6k[ql_off + l + 32] = q2 | (q4 << 4);
                q6k[128 + qh_off + l] = (q_vals[j + l] >> 4)
                    | ((q_vals[j + l + 32] >> 4) << 2)
                    | ((q_vals[j + l + 64] >> 4) << 4)
                    | ((q_vals[j + l + 96] >> 4) << 6);
            }
        }
        let decoded_q6k = decode_ggml_slice(&q6k, GgmlType::Q6K, 256);
        for (idx, (&exp, &got)) in expected_q6k.iter().zip(&decoded_q6k).enumerate() {
            assert!(
                (exp - got).abs() < 1e-4,
                "q6_k mismatch at {idx}: exp={exp} got={got}"
            );
        }
    }

    #[test]
    fn pack_q4_k_matrix_row_major_pads_non_256_inner_dim() {
        let (k, n): (usize, usize) = (384, 4);
        let data: Vec<f32> = (0..(k * n))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let tensor = Tensor::from_slice(&data, vec![k, n]).unwrap();
        let packed = pack_q4_k_matrix_row_major(&tensor).unwrap();
        assert_eq!(packed.len(), n * k.div_ceil(256) * 36);
    }
}
