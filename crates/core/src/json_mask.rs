use crate::{SamplingParams, sample_next_token};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LexPhase {
    Start,
    ObjectKeyOrEnd,
    ObjectColon,
    Value,
    ObjectCommaOrEnd,
    ArrayValueOrEnd,
    ArrayCommaOrEnd,
    InString { is_key: bool, escaped: bool },
    InLiteral(&'static [u8], usize),
    InNumber { has_digit: bool },
    Done,
}

#[derive(Debug, Clone)]
pub struct JsonMaskState {
    stack: Vec<Container>,
    phase: LexPhase,
}

impl Default for JsonMaskState {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonMaskState {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            phase: LexPhase::Start,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.stack.is_empty()
            && matches!(
                self.phase,
                LexPhase::Done | LexPhase::InNumber { has_digit: true }
            )
    }

    fn finish_value(&mut self) {
        self.phase = match self.stack.last() {
            Some(Container::Object) => LexPhase::ObjectCommaOrEnd,
            Some(Container::Array) => LexPhase::ArrayCommaOrEnd,
            None => LexPhase::Done,
        };
    }

    fn feed_byte(&mut self, b: u8) -> bool {
        loop {
            match self.phase {
                LexPhase::Start => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    match b {
                        b'{' => {
                            self.stack.push(Container::Object);
                            self.phase = LexPhase::ObjectKeyOrEnd;
                            return true;
                        }
                        b'[' => {
                            self.stack.push(Container::Array);
                            self.phase = LexPhase::ArrayValueOrEnd;
                            return true;
                        }
                        _ => return false,
                    }
                }
                LexPhase::ObjectKeyOrEnd => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    match b {
                        b'"' => {
                            self.phase = LexPhase::InString {
                                is_key: true,
                                escaped: false,
                            };
                            return true;
                        }
                        b'}' if self.stack.last() == Some(&Container::Object) => {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        _ => return false,
                    }
                }
                LexPhase::ObjectColon => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    if b == b':' {
                        self.phase = LexPhase::Value;
                        return true;
                    }
                    return false;
                }
                LexPhase::Value => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    return self.start_value_byte(b);
                }
                LexPhase::ArrayValueOrEnd => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    if b == b']' && self.stack.last() == Some(&Container::Array) {
                        self.stack.pop();
                        self.finish_value();
                        return true;
                    }
                    return self.start_value_byte(b);
                }
                LexPhase::ObjectCommaOrEnd => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    match b {
                        b',' => {
                            self.phase = LexPhase::ObjectKeyOrEnd;
                            return true;
                        }
                        b'}' if self.stack.last() == Some(&Container::Object) => {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        _ => return false,
                    }
                }
                LexPhase::ArrayCommaOrEnd => {
                    if b.is_ascii_whitespace() {
                        return true;
                    }
                    match b {
                        b',' => {
                            self.phase = LexPhase::Value;
                            return true;
                        }
                        b']' if self.stack.last() == Some(&Container::Array) => {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        _ => return false,
                    }
                }
                LexPhase::InString { is_key, escaped } => {
                    if escaped {
                        let ok = matches!(
                            b,
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
                        );
                        if !ok {
                            return false;
                        }
                        self.phase = LexPhase::InString {
                            is_key,
                            escaped: false,
                        };
                        return true;
                    }
                    if b == b'\\' {
                        self.phase = LexPhase::InString {
                            is_key,
                            escaped: true,
                        };
                        return true;
                    }
                    if b == b'"' {
                        if is_key {
                            self.phase = LexPhase::ObjectColon;
                        } else {
                            self.finish_value();
                        }
                        return true;
                    }
                    return b >= 0x20;
                }
                LexPhase::InLiteral(target, pos) => {
                    if pos < target.len() && b == target[pos] {
                        if pos + 1 == target.len() {
                            self.finish_value();
                        } else {
                            self.phase = LexPhase::InLiteral(target, pos + 1);
                        }
                        return true;
                    }
                    return false;
                }
                LexPhase::InNumber { has_digit } => {
                    if b.is_ascii_digit() {
                        self.phase = LexPhase::InNumber { has_digit: true };
                        return true;
                    }
                    if has_digit && matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                        return true;
                    }
                    if has_digit {
                        self.finish_value();
                        continue;
                    }
                    return false;
                }
                LexPhase::Done => return b.is_ascii_whitespace(),
            }
        }
    }

    fn start_value_byte(&mut self, b: u8) -> bool {
        match b {
            b'{' => {
                self.stack.push(Container::Object);
                self.phase = LexPhase::ObjectKeyOrEnd;
                true
            }
            b'[' => {
                self.stack.push(Container::Array);
                self.phase = LexPhase::ArrayValueOrEnd;
                true
            }
            b'"' => {
                self.phase = LexPhase::InString {
                    is_key: false,
                    escaped: false,
                };
                true
            }
            b't' => {
                self.phase = LexPhase::InLiteral(b"true", 1);
                true
            }
            b'f' => {
                self.phase = LexPhase::InLiteral(b"false", 1);
                true
            }
            b'n' => {
                self.phase = LexPhase::InLiteral(b"null", 1);
                true
            }
            b'-' => {
                self.phase = LexPhase::InNumber { has_digit: false };
                true
            }
            b'0'..=b'9' => {
                self.phase = LexPhase::InNumber { has_digit: true };
                true
            }
            _ => false,
        }
    }

    pub fn feed_str(&mut self, piece: &str) -> bool {
        for &b in piece.as_bytes() {
            if !self.feed_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn allows_piece(&self, piece: &str) -> bool {
        if piece.is_empty() {
            return false;
        }
        let mut probe = self.clone();
        probe.feed_str(piece)
    }

    pub fn allow_bitset(&self, vocab_pieces: &[String], eos_token_id: Option<u32>) -> Vec<u32> {
        let mut bits = vec![0_u32; vocab_pieces.len().div_ceil(32)];
        let mut any_valid = false;
        for (idx, piece) in vocab_pieces.iter().enumerate() {
            let allowed = if Some(idx as u32) == eos_token_id {
                self.is_complete()
            } else {
                self.allows_piece(piece)
            };
            if allowed {
                bits[idx / 32] |= 1_u32 << (idx % 32);
                any_valid = true;
            }
        }
        if !any_valid {
            bits.fill(u32::MAX);
        }
        bits
    }

    pub fn select_next_token(
        &self,
        logits: &[f32],
        vocab_pieces: &[String],
        eos_token_id: Option<u32>,
        sampling: SamplingParams,
        step: usize,
    ) -> u32 {
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        let mut order: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        let top_k = order.len().min(256);
        order.select_nth_unstable_by(top_k.saturating_sub(1), |a, b| b.1.total_cmp(&a.1));

        let mut any_valid = false;
        for &(idx, val) in &order[..top_k] {
            if Some(idx as u32) == eos_token_id {
                if self.is_complete() {
                    masked[idx] = val;
                    any_valid = true;
                }
                continue;
            }
            if let Some(piece) = vocab_pieces.get(idx)
                && self.allows_piece(piece)
            {
                masked[idx] = val;
                any_valid = true;
            }
        }

        if !any_valid {
            for (idx, &val) in logits.iter().enumerate() {
                if Some(idx as u32) == eos_token_id {
                    if self.is_complete() {
                        masked[idx] = val;
                        any_valid = true;
                    }
                    continue;
                }
                if let Some(piece) = vocab_pieces.get(idx)
                    && self.allows_piece(piece)
                {
                    masked[idx] = val;
                    any_valid = true;
                }
            }
        }

        if any_valid {
            sample_next_token(&masked, sampling, step)
        } else {
            sample_next_token(logits, sampling, step)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_mask_accepts_valid_json_and_blocks_invalid_prefix() {
        let mut state = JsonMaskState::new();
        assert!(!state.is_complete());
        assert!(!state.allows_piece("hello"));
        assert!(state.allows_piece("{\"route\":"));

        assert!(state.feed_str("{\"route\": \"gpu\", \"ok\": true}"));
        assert!(state.is_complete());
        assert!(!state.allows_piece(", \"extra\": 1"));

        let pieces = vec![
            "{".to_string(),
            "bad".to_string(),
            "\"k\"".to_string(),
            ":1}".to_string(),
            "</s>".to_string(),
        ];
        let mut s2 = JsonMaskState::new();
        let tok0 = s2.select_next_token(
            &[1.0, 10.0, 0.1, 0.1, 9.0],
            &pieces,
            Some(4),
            SamplingParams {
                max_tokens: 8,
                seed: 1,
                ..SamplingParams::default()
            },
            0,
        );
        assert_eq!(tok0, 0);
        s2.feed_str(&pieces[tok0 as usize]);
        let tok1 = s2.select_next_token(
            &[0.1, 10.0, 2.0, 0.1, 9.0],
            &pieces,
            Some(4),
            SamplingParams {
                max_tokens: 8,
                seed: 1,
                ..SamplingParams::default()
            },
            1,
        );
        assert_eq!(tok1, 2);
        s2.feed_str(&pieces[tok1 as usize]);
        let tok2 = s2.select_next_token(
            &[0.1, 10.0, 0.1, 3.0, 9.0],
            &pieces,
            Some(4),
            SamplingParams {
                max_tokens: 8,
                seed: 1,
                ..SamplingParams::default()
            },
            2,
        );
        assert_eq!(tok2, 3);
        s2.feed_str(&pieces[tok2 as usize]);
        assert!(s2.is_complete());
    }
}
