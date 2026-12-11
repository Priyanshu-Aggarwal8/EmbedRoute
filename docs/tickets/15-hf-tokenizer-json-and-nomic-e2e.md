# 15: HuggingFace `tokenizer.json` (WordPiece + BPE) and NomicEmbed E2E

**What to build:** Support HuggingFace `tokenizer.json` (`WordPiece` and `BPE` models with string or pair merges) via `AnyTokenizer` in `crates/core/src/tokenizer.rs`, allow `BertEmbedder` and `embedroute-server` to load either `tokenizer.json` or `vocab.txt` (auto-detecting siblings of `EMBEDROUTE_MODEL`), and add an ignored `nomic_e2e` checkpoint test in `crates/server/tests/nomic_e2e.rs`.

**Blocked by:** 14: GPU TokenBatcher integration, Docker runtime, and HuggingFace fetcher

**Status:** done

- [x] `AnyTokenizer::from_tokenizer_json_str` decodes both HuggingFace `WordPiece` and `BPE` formats cleanly in pure Rust
- [x] `AnyTokenizer::from_file` auto-detects `tokenizer.json` vs `vocab.txt`, and `main.rs` auto-resolves sibling tokenizers
- [x] Real `nomic-embed-text-v1.5` checkpoint E2E test harness added in `crates/server/tests/nomic_e2e.rs`
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test --workspace` pass
