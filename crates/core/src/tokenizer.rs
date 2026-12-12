use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::CoreError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBatch {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
}

pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str, max_len: usize) -> TokenBatch;
    fn encode_pair(&self, query: &str, document: &str, max_len: usize) -> TokenBatch;
    fn decode(&self, ids: &[u32]) -> String;

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn vocab_pieces(&self, vocab_size: usize) -> Vec<String> {
        Vec::with_capacity(vocab_size.min(1))
    }
}

#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
    cls_id: u32,
    sep_id: u32,
    unk_id: u32,
    pad_id: u32,
    lowercase: bool,
    subword_prefix: String,
}

impl WordPieceTokenizer {
    pub fn from_vocab_file(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_vocab_str(&content)
    }

    pub fn from_vocab_str(vocab_txt: &str) -> Result<Self, CoreError> {
        let mut vocab = HashMap::new();
        for (idx, line) in vocab_txt.lines().enumerate() {
            let token = line.trim_end_matches('\r');
            if !token.is_empty() {
                vocab.insert(token.to_string(), idx as u32);
            }
        }
        Self::from_vocab_map(vocab, "[CLS]", "[SEP]", "[UNK]", "[PAD]", true, "##")
    }

    pub fn from_vocab_map(
        vocab: HashMap<String, u32>,
        cls_tok: &str,
        sep_tok: &str,
        unk_tok: &str,
        pad_tok: &str,
        lowercase: bool,
        subword_prefix: impl Into<String>,
    ) -> Result<Self, CoreError> {
        let lookup = |tok: &str| {
            vocab
                .get(tok)
                .copied()
                .ok_or_else(|| CoreError::InvalidConfig(format!("missing token {tok} in vocab")))
        };
        Ok(Self {
            cls_id: lookup(cls_tok)?,
            sep_id: lookup(sep_tok)?,
            unk_id: lookup(unk_tok)?,
            pad_id: lookup(pad_tok)?,
            vocab,
            lowercase,
            subword_prefix: subword_prefix.into(),
        })
    }

    fn split_basic_tokens(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current = String::new();
        let chars: Box<dyn Iterator<Item = char>> = if self.lowercase {
            Box::new(text.chars().flat_map(|c| c.to_lowercase()))
        } else {
            Box::new(text.chars())
        };
        for ch in chars {
            if ch.is_whitespace() {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            } else if ch.is_ascii_punctuation() {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                tokens.push(ch.to_string());
            } else {
                current.push(ch);
            }
        }
        if !current.is_empty() {
            tokens.push(current);
        }
        tokens
    }

    fn tokenize_word(&self, word: &str) -> Vec<u32> {
        let chars: Vec<char> = word.chars().collect();
        let mut ids = Vec::new();
        let mut start = 0;

        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let slice: String = chars[start..end].iter().collect();
                let candidate = if start > 0 {
                    format!("{}{slice}", self.subword_prefix)
                } else {
                    slice
                };
                if let Some(&id) = self.vocab.get(&candidate) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    ids.push(id);
                    start = end;
                }
                None => return vec![self.unk_id],
            }
        }
        ids
    }

    fn content_ids(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for word in self.split_basic_tokens(text) {
            ids.extend(self.tokenize_word(&word));
        }
        ids
    }
}

fn wrap_pair_tokens(
    bos_id: Option<u32>,
    sep_id: Option<u32>,
    pad_id: u32,
    unk_id: u32,
    mut q_ids: Vec<u32>,
    mut d_ids: Vec<u32>,
    max_len: usize,
) -> TokenBatch {
    let special = usize::from(bos_id.is_some()) + 2 * usize::from(sep_id.is_some());
    if max_len < special.max(1) {
        return TokenBatch {
            input_ids: vec![pad_id; max_len],
            attention_mask: vec![0; max_len],
        };
    }
    let budget = max_len - special;
    while q_ids.len() + d_ids.len() > budget {
        if d_ids.len() >= q_ids.len() && !d_ids.is_empty() {
            d_ids.pop();
        } else if !q_ids.is_empty() {
            q_ids.pop();
        } else {
            break;
        }
    }
    let mut ids = Vec::with_capacity(max_len);
    if let Some(bos) = bos_id {
        ids.push(bos);
    }
    ids.extend(q_ids);
    if let Some(sep) = sep_id {
        ids.push(sep);
    }
    ids.extend(d_ids);
    if let Some(sep) = sep_id {
        ids.push(sep);
    }
    if ids.is_empty() {
        ids.push(unk_id);
    }
    let real_len = ids.len();
    TokenBatch {
        input_ids: ids,
        attention_mask: vec![1_u32; real_len],
    }
}

impl Tokenizer for WordPieceTokenizer {
    fn encode(&self, text: &str, max_len: usize) -> TokenBatch {
        wrap_with_special_tokens(
            Some(self.cls_id),
            Some(self.sep_id),
            self.pad_id,
            self.unk_id,
            self.content_ids(text),
            max_len,
        )
    }

    fn encode_pair(&self, query: &str, document: &str, max_len: usize) -> TokenBatch {
        wrap_pair_tokens(
            Some(self.cls_id),
            Some(self.sep_id),
            self.pad_id,
            self.unk_id,
            self.content_ids(query),
            self.content_ids(document),
            max_len,
        )
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut inv = HashMap::with_capacity(self.vocab.len());
        for (tok, &id) in &self.vocab {
            inv.insert(id, tok.as_str());
        }
        let mut out = String::new();
        for &id in ids {
            if id == self.cls_id || id == self.sep_id || id == self.pad_id {
                continue;
            }
            let Some(&piece) = inv.get(&id) else {
                continue;
            };
            if let Some(rest) = piece.strip_prefix(&self.subword_prefix) {
                out.push_str(rest);
            } else if out.is_empty()
                || (piece.len() == 1
                    && piece
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_punctuation()))
            {
                out.push_str(piece);
            } else {
                out.push(' ');
                out.push_str(piece);
            }
        }
        out
    }

    fn vocab_pieces(&self, vocab_size: usize) -> Vec<String> {
        let mut out = vec![String::new(); vocab_size];
        for (tok, &id) in &self.vocab {
            let idx = id as usize;
            if idx < vocab_size && id != self.cls_id && id != self.sep_id && id != self.pad_id {
                out[idx] = tok
                    .strip_prefix(&self.subword_prefix)
                    .unwrap_or(tok)
                    .to_string();
            }
        }
        out
    }
}

fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    (0_u8..=255).find(|&b| gpt2_byte_to_char(b) == ch)
}

fn gpt2_byte_to_char(byte: u8) -> char {
    let direct = (0x21..=0x7E).contains(&byte)
        || (0xA1..=0xAC).contains(&byte)
        || (0xAE..=0xFF).contains(&byte);
    if direct {
        return char::from(byte);
    }
    let mut extra_idx = 0_u32;
    for b in 0..byte {
        let is_direct =
            (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        if !is_direct {
            extra_idx += 1;
        }
    }
    char::from_u32(256 + extra_idx).unwrap_or('?')
}

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    unk_id: u32,
    pad_id: u32,
    lowercase: bool,
    byte_level: bool,
}

impl BpeTokenizer {
    fn encode_piece(&self, piece: &str) -> Vec<u32> {
        let mut syms: Vec<String> = if self.byte_level {
            piece
                .as_bytes()
                .iter()
                .map(|&b| gpt2_byte_to_char(b).to_string())
                .collect()
        } else {
            piece.chars().map(|c| c.to_string()).collect()
        };

        while syms.len() >= 2 {
            let mut best_idx = None;
            let mut best_rank = usize::MAX;
            for i in 0..syms.len() - 1 {
                let pair = (syms[i].clone(), syms[i + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&pair)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            let Some(i) = best_idx else {
                break;
            };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }

        syms.into_iter()
            .map(|tok| self.vocab.get(&tok).copied().unwrap_or(self.unk_id))
            .collect()
    }

    fn split_pieces(&self, text: &str) -> Vec<String> {
        let normalized = if self.lowercase {
            text.to_lowercase()
        } else {
            text.to_string()
        };
        if !self.byte_level {
            return normalized
                .split_whitespace()
                .map(ToString::to_string)
                .collect();
        }
        let mut pieces = Vec::new();
        let mut cur = String::new();
        for ch in normalized.chars() {
            if ch.is_whitespace() {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                cur.push(ch);
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            pieces.push(cur);
        }
        pieces
    }
}

fn wrap_with_special_tokens(
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: u32,
    unk_id: u32,
    content: Vec<u32>,
    max_len: usize,
) -> TokenBatch {
    let reserved = usize::from(bos_id.is_some()) + usize::from(eos_id.is_some());
    if max_len < reserved.max(1) {
        return TokenBatch {
            input_ids: vec![pad_id; max_len],
            attention_mask: vec![0; max_len],
        };
    }

    let limit = max_len - reserved;
    let mut ids = Vec::with_capacity(content.len().min(limit) + reserved);
    if let Some(bos) = bos_id {
        ids.push(bos);
    }
    ids.extend(content.into_iter().take(limit));
    if let Some(eos) = eos_id {
        ids.push(eos);
    }
    if ids.is_empty() {
        ids.push(unk_id);
    }

    let real_len = ids.len();
    TokenBatch {
        input_ids: ids,
        attention_mask: vec![1_u32; real_len],
    }
}

impl BpeTokenizer {
    fn content_ids(&self, text: &str) -> Vec<u32> {
        let mut content = Vec::new();
        for piece in self.split_pieces(text) {
            content.extend(self.encode_piece(&piece));
        }
        content
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str, max_len: usize) -> TokenBatch {
        wrap_with_special_tokens(
            self.bos_id,
            self.eos_id,
            self.pad_id,
            self.unk_id,
            self.content_ids(text),
            max_len,
        )
    }

    fn encode_pair(&self, query: &str, document: &str, max_len: usize) -> TokenBatch {
        wrap_pair_tokens(
            self.bos_id,
            self.eos_id,
            self.pad_id,
            self.unk_id,
            self.content_ids(query),
            self.content_ids(document),
            max_len,
        )
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut inv = HashMap::with_capacity(self.vocab.len());
        for (tok, &id) in &self.vocab {
            inv.insert(id, tok.as_str());
        }
        if !self.byte_level {
            let mut parts = Vec::new();
            for &id in ids {
                if Some(id) == self.bos_id || Some(id) == self.eos_id || id == self.pad_id {
                    continue;
                }
                if let Some(&piece) = inv.get(&id) {
                    parts.push(piece);
                }
            }
            return parts.join(" ");
        }
        let mut bytes = Vec::new();
        for &id in ids {
            if Some(id) == self.bos_id || Some(id) == self.eos_id || id == self.pad_id {
                continue;
            }
            if let Some(&piece) = inv.get(&id) {
                for ch in piece.chars() {
                    if let Some(b) = gpt2_char_to_byte(ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0_u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_id
    }

    fn vocab_pieces(&self, vocab_size: usize) -> Vec<String> {
        let mut out = vec![String::new(); vocab_size];
        for (tok, &id) in &self.vocab {
            let idx = id as usize;
            if idx >= vocab_size
                || Some(id) == self.bos_id
                || Some(id) == self.eos_id
                || id == self.pad_id
            {
                continue;
            }
            if !self.byte_level {
                out[idx] = tok.clone();
            } else {
                let mut bytes = Vec::new();
                for ch in tok.chars() {
                    if let Some(b) = gpt2_char_to_byte(ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0_u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out[idx] = String::from_utf8_lossy(&bytes).into_owned();
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct UnigramTokenizer {
    pieces: HashMap<String, (u32, f64)>,
    max_piece_bytes: usize,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    unk_id: u32,
    pad_id: u32,
    lowercase: bool,
}

impl UnigramTokenizer {
    fn encode_word(&self, word: &str) -> Vec<u32> {
        let n = word.len();
        if n == 0 {
            return Vec::new();
        }
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut backptr = vec![(0_usize, self.unk_id); n + 1];
        best_score[0] = 0.0;

        for start in 0..n {
            if !word.is_char_boundary(start) || best_score[start] == f64::NEG_INFINITY {
                continue;
            }
            let max_end = (start + self.max_piece_bytes).min(n);
            let mut matched = false;
            for end in (start + 1)..=max_end {
                if !word.is_char_boundary(end) {
                    continue;
                }
                if let Some(&(id, score)) = self.pieces.get(&word[start..end]) {
                    let cand = best_score[start] + score;
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        backptr[end] = (start, id);
                    }
                    matched = true;
                }
            }
            if !matched && let Some(ch) = word[start..].chars().next() {
                let end = start + ch.len_utf8();
                let cand = best_score[start] - 1e9;
                if cand > best_score[end] {
                    best_score[end] = cand;
                    backptr[end] = (start, self.unk_id);
                }
            }
        }

        let mut rev = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let (prev, id) = backptr[pos];
            rev.push(id);
            pos = prev;
        }
        rev.reverse();
        rev
    }

    fn content_ids(&self, text: &str) -> Vec<u32> {
        let normalized = if self.lowercase {
            text.to_lowercase()
        } else {
            text.to_string()
        };
        let mut content = Vec::new();
        for raw_word in normalized.split_whitespace() {
            let sp_word = format!("\u{2581}{raw_word}");
            content.extend(self.encode_word(&sp_word));
        }
        content
    }
}

impl Tokenizer for UnigramTokenizer {
    fn encode(&self, text: &str, max_len: usize) -> TokenBatch {
        wrap_with_special_tokens(
            self.bos_id,
            self.eos_id,
            self.pad_id,
            self.unk_id,
            self.content_ids(text),
            max_len,
        )
    }

    fn encode_pair(&self, query: &str, document: &str, max_len: usize) -> TokenBatch {
        wrap_pair_tokens(
            self.bos_id,
            self.eos_id,
            self.pad_id,
            self.unk_id,
            self.content_ids(query),
            self.content_ids(document),
            max_len,
        )
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut inv = HashMap::with_capacity(self.pieces.len());
        for (tok, &(id, _)) in &self.pieces {
            inv.insert(id, tok.as_str());
        }
        let mut raw = String::new();
        for &id in ids {
            if Some(id) == self.bos_id || Some(id) == self.eos_id || id == self.pad_id {
                continue;
            }
            if let Some(&piece) = inv.get(&id) {
                raw.push_str(piece);
            }
        }
        raw.replace('\u{2581}', " ").trim_start().to_string()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_id
    }

    fn vocab_pieces(&self, vocab_size: usize) -> Vec<String> {
        let mut out = vec![String::new(); vocab_size];
        for (tok, &(id, _)) in &self.pieces {
            let idx = id as usize;
            if idx < vocab_size
                && Some(id) != self.bos_id
                && Some(id) != self.eos_id
                && id != self.pad_id
            {
                out[idx] = tok.replace('\u{2581}', " ");
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub enum AnyTokenizer {
    WordPiece(WordPieceTokenizer),
    Bpe(BpeTokenizer),
    Unigram(UnigramTokenizer),
}

impl Tokenizer for AnyTokenizer {
    fn encode(&self, text: &str, max_len: usize) -> TokenBatch {
        match self {
            Self::WordPiece(t) => t.encode(text, max_len),
            Self::Bpe(t) => t.encode(text, max_len),
            Self::Unigram(t) => t.encode(text, max_len),
        }
    }

    fn encode_pair(&self, query: &str, document: &str, max_len: usize) -> TokenBatch {
        match self {
            Self::WordPiece(t) => t.encode_pair(query, document, max_len),
            Self::Bpe(t) => t.encode_pair(query, document, max_len),
            Self::Unigram(t) => t.encode_pair(query, document, max_len),
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        match self {
            Self::WordPiece(t) => t.decode(ids),
            Self::Bpe(t) => t.decode(ids),
            Self::Unigram(t) => t.decode(ids),
        }
    }
    fn eos_token_id(&self) -> Option<u32> {
        match self {
            Self::WordPiece(t) => t.eos_token_id(),
            Self::Bpe(t) => t.eos_token_id(),
            Self::Unigram(t) => t.eos_token_id(),
        }
    }

    fn vocab_pieces(&self, vocab_size: usize) -> Vec<String> {
        match self {
            Self::WordPiece(t) => t.vocab_pieces(vocab_size),
            Self::Bpe(t) => t.vocab_pieces(vocab_size),
            Self::Unigram(t) => t.vocab_pieces(vocab_size),
        }
    }
}

impl From<WordPieceTokenizer> for AnyTokenizer {
    fn from(value: WordPieceTokenizer) -> Self {
        Self::WordPiece(value)
    }
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HfMergeEntry {
    Joined(String),
    Pair(String, String),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HfVocabSection {
    Map(HashMap<String, u32>),
    ScoredList(Vec<(String, f64)>),
}

#[derive(Debug, Deserialize)]
struct HfModelSection {
    #[serde(rename = "type")]
    model_type: Option<String>,
    unk_token: Option<String>,
    unk_id: Option<u32>,
    continuing_subword_prefix: Option<String>,
    vocab: HfVocabSection,
    merges: Option<Vec<HfMergeEntry>>,
}

#[derive(Debug, Deserialize)]
struct HfNormalizerSection {
    lowercase: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct HfPreTokenizerSection {
    #[serde(rename = "type")]
    pre_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    normalizer: Option<HfNormalizerSection>,
    pre_tokenizer: Option<HfPreTokenizerSection>,
    model: HfModelSection,
}

impl AnyTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path_ref = path.as_ref();
        let content = std::fs::read_to_string(path_ref)?;
        let looks_json = path_ref
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            || content.trim_start().starts_with('{');
        if looks_json {
            Self::from_tokenizer_json_str(&content)
        } else {
            Ok(Self::WordPiece(WordPieceTokenizer::from_vocab_str(
                &content,
            )?))
        }
    }

    pub fn from_tokenizer_json_str(json: &str) -> Result<Self, CoreError> {
        let parsed: HfTokenizerJson =
            serde_json::from_str(json).map_err(|e| CoreError::InvalidConfig(e.to_string()))?;
        let lowercase = parsed
            .normalizer
            .as_ref()
            .and_then(|n| n.lowercase)
            .unwrap_or(false);

        let is_unigram = parsed
            .model
            .model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("unigram"))
            || matches!(parsed.model.vocab, HfVocabSection::ScoredList(_));

        if is_unigram {
            let HfVocabSection::ScoredList(list) = parsed.model.vocab else {
                return Err(CoreError::InvalidConfig(
                    "Unigram tokenizer requires [[piece, score], ...] vocab array".to_string(),
                ));
            };
            let mut pieces = HashMap::with_capacity(list.len());
            let mut max_piece_bytes = 1_usize;
            for (idx, (tok, score)) in list.into_iter().enumerate() {
                max_piece_bytes = max_piece_bytes.max(tok.len());
                pieces.insert(tok, (idx as u32, score));
            }
            let mut special_ids: HashMap<String, u32> = HashMap::new();
            for (tok, (id, _)) in &pieces {
                special_ids.insert(tok.clone(), *id);
            }
            for added in parsed.added_tokens {
                special_ids.insert(added.content.clone(), added.id);
                max_piece_bytes = max_piece_bytes.max(added.content.len());
                pieces.entry(added.content).or_insert((added.id, 0.0));
            }
            let find_id =
                |candidates: &[&str]| candidates.iter().find_map(|k| special_ids.get(*k).copied());
            let unk_id = parsed
                .model
                .unk_id
                .or_else(|| find_id(&["<unk>", "[UNK]"]))
                .unwrap_or(0);
            let pad_id = find_id(&["<pad>", "[PAD]"]).unwrap_or(unk_id);
            let bos_id = find_id(&["<s>", "[CLS]"]);
            let eos_id = find_id(&["</s>", "[SEP]"]);
            return Ok(Self::Unigram(UnigramTokenizer {
                pieces,
                max_piece_bytes,
                bos_id,
                eos_id,
                unk_id,
                pad_id,
                lowercase,
            }));
        }

        let mut vocab = match parsed.model.vocab {
            HfVocabSection::Map(m) => m,
            HfVocabSection::ScoredList(_) => unreachable!(),
        };
        for added in parsed.added_tokens {
            vocab.insert(added.content, added.id);
        }

        let is_bpe = parsed
            .model
            .model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("bpe"))
            || parsed.model.merges.is_some();

        if !is_bpe {
            let unk = parsed.model.unk_token.as_deref().unwrap_or("[UNK]");
            let cls = if vocab.contains_key("[CLS]") {
                "[CLS]"
            } else if vocab.contains_key("<s>") {
                "<s>"
            } else {
                unk
            };
            let sep = if vocab.contains_key("[SEP]") {
                "[SEP]"
            } else if vocab.contains_key("</s>") {
                "</s>"
            } else {
                unk
            };
            let pad = if vocab.contains_key("[PAD]") {
                "[PAD]"
            } else if vocab.contains_key("<pad>") {
                "<pad>"
            } else {
                unk
            };
            let prefix = parsed
                .model
                .continuing_subword_prefix
                .unwrap_or_else(|| "##".to_string());
            let lowercase = parsed
                .normalizer
                .as_ref()
                .and_then(|n| n.lowercase)
                .unwrap_or(true);
            return Ok(Self::WordPiece(WordPieceTokenizer::from_vocab_map(
                vocab, cls, sep, unk, pad, lowercase, prefix,
            )?));
        }

        let mut merge_ranks = HashMap::new();
        for (rank, entry) in parsed
            .model
            .merges
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            match entry {
                HfMergeEntry::Pair(a, b) => {
                    merge_ranks.insert((a, b), rank);
                }
                HfMergeEntry::Joined(line) => {
                    if let Some((a, b)) = line.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let byte_level = parsed
            .pre_tokenizer
            .as_ref()
            .and_then(|p| p.pre_type.as_deref())
            .is_some_and(|t| t.eq_ignore_ascii_case("bytelevel"))
            || vocab.keys().any(|k| k.contains('\u{0120}'));

        let find_any = |candidates: &[&str]| candidates.iter().find_map(|k| vocab.get(*k).copied());
        let unk_id = parsed
            .model
            .unk_token
            .as_deref()
            .and_then(|t| vocab.get(t).copied())
            .or_else(|| find_any(&["<unk>", "[UNK]"]))
            .unwrap_or(0);
        let pad_id = find_any(&["<pad>", "[PAD]"]).unwrap_or(unk_id);
        let bos_id = find_any(&["<s>", "[CLS]", "<|endoftext|>"]);
        let eos_id = find_any(&["</s>", "[SEP]", "<|endoftext|>"]);

        Ok(Self::Bpe(BpeTokenizer {
            vocab,
            merge_ranks,
            bos_id,
            eos_id,
            unk_id,
            pad_id,
            lowercase,
            byte_level,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordpiece_splits_subwords_and_wraps_cls_sep() {
        let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nplay\n##ing\n!\n";
        let tok = WordPieceTokenizer::from_vocab_str(vocab).unwrap();
        let batch = tok.encode("Playing!", 16);
        assert_eq!(batch.input_ids, vec![2, 4, 5, 6, 3]);
        assert_eq!(batch.attention_mask, vec![1, 1, 1, 1, 1]);
        assert_eq!(tok.decode(&batch.input_ids), "playing!");

        let pair = tok.encode_pair("play", "playing", 7);
        assert_eq!(pair.input_ids, vec![2, 4, 3, 4, 5, 3]);
        assert_eq!(pair.attention_mask, vec![1, 1, 1, 1, 1, 1]);

        let truncated = tok.encode_pair("playing play", "playing!", 7);
        assert_eq!(truncated.input_ids.len(), 7);
    }

    #[test]
    fn hf_tokenizer_json_supports_wordpiece_and_bpe_merges() {
        let wp_json = r###"{
            "added_tokens": [
                {"id": 0, "content": "[PAD]"},
                {"id": 1, "content": "[UNK]"},
                {"id": 2, "content": "[CLS]"},
                {"id": 3, "content": "[SEP]"}
            ],
            "normalizer": {"lowercase": true},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {"play": 4, "##ing": 5}
            }
        }"###;
        let wp = AnyTokenizer::from_tokenizer_json_str(wp_json).unwrap();
        assert_eq!(wp.encode("Playing", 16).input_ids, vec![2, 4, 5, 3]);

        let bpe_json = r#"{
            "added_tokens": [
                {"id": 0, "content": "<s>"},
                {"id": 1, "content": "<pad>"},
                {"id": 2, "content": "</s>"},
                {"id": 3, "content": "<unk>"}
            ],
            "pre_tokenizer": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "g": 4,
                    "p": 5,
                    "u": 6,
                    "gp": 7,
                    "gpu": 8
                },
                "merges": ["g p", ["gp", "u"]]
            }
        }"#;
        let bpe = AnyTokenizer::from_tokenizer_json_str(bpe_json).unwrap();
        let batch = bpe.encode("gpu", 16);
        assert_eq!(batch.input_ids, vec![0, 8, 2]);
        assert_eq!(batch.attention_mask, vec![1, 1, 1]);

        let unigram_json = r#"{
            "added_tokens": [
                {"id": 0, "content": "<s>"},
                {"id": 1, "content": "<pad>"},
                {"id": 2, "content": "</s>"},
                {"id": 3, "content": "<unk>"}
            ],
            "model": {
                "type": "Unigram",
                "unk_id": 3,
                "vocab": [
                    ["<s>", 0.0],
                    ["<pad>", 0.0],
                    ["</s>", 0.0],
                    ["<unk>", 0.0],
                    ["▁hello", -1.5],
                    ["▁", -5.0],
                    ["he", -3.0],
                    ["llo", -3.0],
                    ["▁world", -1.2]
                ]
            }
        }"#;
        let uni = AnyTokenizer::from_tokenizer_json_str(unigram_json).unwrap();
        let u_batch = uni.encode("hello world", 16);
        assert_eq!(u_batch.input_ids, vec![0, 4, 8, 2]);
        assert_eq!(uni.decode(&u_batch.input_ids), "hello world");
        assert_eq!(bpe.decode(&batch.input_ids), "gpu");
        assert_eq!(wp.decode(&wp.encode("Playing", 16).input_ids), "playing");
    }
}
