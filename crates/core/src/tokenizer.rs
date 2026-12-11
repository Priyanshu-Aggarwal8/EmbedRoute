use std::collections::HashMap;
use std::path::Path;

use crate::CoreError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBatch {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
}

pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str, max_len: usize) -> TokenBatch;
}

#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
    cls_id: u32,
    sep_id: u32,
    unk_id: u32,
    pad_id: u32,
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
        let lookup = |tok: &str| {
            vocab
                .get(tok)
                .copied()
                .ok_or_else(|| CoreError::InvalidConfig(format!("missing token {tok} in vocab")))
        };
        Ok(Self {
            cls_id: lookup("[CLS]")?,
            sep_id: lookup("[SEP]")?,
            unk_id: lookup("[UNK]")?,
            pad_id: lookup("[PAD]")?,
            vocab,
        })
    }

    fn split_basic_tokens(text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current = String::new();
        for ch in text.chars().flat_map(|c| c.to_lowercase()) {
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
                    format!("##{slice}")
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
}

impl Tokenizer for WordPieceTokenizer {
    fn encode(&self, text: &str, max_len: usize) -> TokenBatch {
        if max_len < 2 {
            return TokenBatch {
                input_ids: vec![self.pad_id; max_len],
                attention_mask: vec![0; max_len],
            };
        }

        let mut ids = Vec::with_capacity(max_len);
        ids.push(self.cls_id);
        for word in Self::split_basic_tokens(text) {
            for sub_id in self.tokenize_word(&word) {
                if ids.len() + 1 >= max_len {
                    break;
                }
                ids.push(sub_id);
            }
            if ids.len() + 1 >= max_len {
                break;
            }
        }
        ids.push(self.sep_id);

        let real_len = ids.len();
        let mask = vec![1_u32; real_len];
        TokenBatch {
            input_ids: ids,
            attention_mask: mask,
        }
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
    }
}
