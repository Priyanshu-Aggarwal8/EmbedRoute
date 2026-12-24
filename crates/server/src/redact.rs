pub fn redact_sensitive_text(input: &str) -> (String, usize) {
    let mut redactions = 0_usize;
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0_usize;

    while i < chars.len() {
        if let Some((next_i, token)) = try_match_secret(&chars, i) {
            out.push_str(token);
            redactions += 1;
            i = next_i;
            continue;
        }
        if let Some((next_i, token)) = try_match_ssn(&chars, i) {
            out.push_str(token);
            redactions += 1;
            i = next_i;
            continue;
        }
        if let Some((next_i, token)) = try_match_email(&chars, i) {
            out.push_str(token);
            redactions += 1;
            i = next_i;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }

    (out, redactions)
}

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
}

fn try_match_secret(chars: &[char], i: usize) -> Option<(usize, &'static str)> {
    const PREFIXES: &[(&str, usize)] = &[
        ("sk-", 16),
        ("ghp_", 20),
        ("gho_", 20),
        ("AKIA", 16),
        ("xoxb-", 16),
        ("cio", 20),
    ];
    if i > 0 && is_token_char(chars[i - 1]) {
        return None;
    }
    for &(prefix, min_tail) in PREFIXES {
        let pchars: Vec<char> = prefix.chars().collect();
        if i + pchars.len() <= chars.len() && chars[i..i + pchars.len()] == pchars[..] {
            let mut j = i + pchars.len();
            while j < chars.len() && is_token_char(chars[j]) {
                j += 1;
            }
            if j - (i + pchars.len()) >= min_tail {
                return Some((j, "[REDACTED_SECRET]"));
            }
        }
    }
    None
}

fn try_match_ssn(chars: &[char], i: usize) -> Option<(usize, &'static str)> {
    if i + 11 > chars.len() {
        return None;
    }
    if i > 0 && chars[i - 1].is_ascii_alphanumeric() {
        return None;
    }
    if i + 11 < chars.len() && chars[i + 11].is_ascii_alphanumeric() {
        return None;
    }
    let digits = [0, 1, 2, 4, 5, 7, 8, 9, 10];
    if chars[i + 3] == '-'
        && chars[i + 6] == '-'
        && digits.iter().all(|&o| chars[i + o].is_ascii_digit())
    {
        return Some((i + 11, "[REDACTED_SSN]"));
    }
    None
}

fn try_match_email(chars: &[char], i: usize) -> Option<(usize, &'static str)> {
    if i > 0 && is_token_char(chars[i - 1]) {
        return None;
    }
    let mut j = i;
    while j < chars.len() && is_email_local(chars[j]) {
        j += 1;
    }
    if j == i || j >= chars.len() || chars[j] != '@' {
        return None;
    }
    let at = j;
    j += 1;
    let mut has_dot = false;
    let mut last_dot = at;
    while j < chars.len() && (chars[j].is_ascii_alphanumeric() || matches!(chars[j], '.' | '-')) {
        if chars[j] == '.' {
            has_dot = true;
            last_dot = j;
        }
        j += 1;
    }
    if !has_dot || last_dot == at + 1 || j <= last_dot + 2 {
        return None;
    }
    Some((j, "[REDACTED_EMAIL]"))
}

fn is_email_local(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_emails_ssns_and_api_keys() {
        let raw =
            "Contact alice.smith@example.com with SSN 123-45-6789 and key sk-abcdefghijklmnop1234";
        let (clean, count) = redact_sensitive_text(raw);
        assert_eq!(count, 3);
        assert!(!clean.contains("alice.smith@example.com"));
        assert!(!clean.contains("123-45-6789"));
        assert!(!clean.contains("sk-abcdefghijklmnop1234"));
        assert!(clean.contains("[REDACTED_EMAIL]"));
        assert!(clean.contains("[REDACTED_SSN]"));
        assert!(clean.contains("[REDACTED_SECRET]"));
    }

    #[test]
    fn leaves_normal_prompts_unchanged() {
        let raw = "Explain WGSL compute shader workgroup barriers on Vulkan.";
        let (clean, count) = redact_sensitive_text(raw);
        assert_eq!(count, 0);
        assert_eq!(clean, raw);
    }
}
