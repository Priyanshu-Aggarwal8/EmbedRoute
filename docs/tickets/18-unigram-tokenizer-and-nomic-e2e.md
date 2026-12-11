# 18: Pure-Rust Unigram tokenizer, FP16 safetensors decoding, and Nomic E2E

**What to build:** Add `Dtype::F16` decoding (`f16_bits_to_f32`) to `crates/core/src/bert.rs` for FP16 HuggingFace checkpoints; implement `UnigramTokenizer` (SentencePiece `▁` metaspace + Viterbi DP segmentation) in `crates/core/src/tokenizer.rs` supporting HuggingFace `ScoredList` `tokenizer.json`; and verify against a real checkpoint or unit test suite.

**Blocked by:** 17: Hardware `SHADER_F16` compute path, GPU routing benchmarks, and `v0.2.0`

**Status:** done

- [x] `decode_view_f32` decodes `F32`, `BF16`, and `F16` safetensors tensors seamlessly
- [x] `AnyTokenizer` parses HuggingFace `Unigram` `[[piece, score], ...]` `tokenizer.json` schemas and segments via Viterbi DP
- [x] Real `nomic-embed-text-v1.5` checkpoint (`Wqkv` + zero bias + `fc12=gate`/`fc11=up`) passes CPU/GPU/F16 parity and semantic routing E2E
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test --workspace` pass
