# Ticket 22: RoBERTa and XLM-RoBERTa Architecture Support

Status: done

## Goal
Add first-class `"roberta"` / `"xlm-roberta"` encoder support across `embedroute-core`, `embedroute-gpu`, and `embedroute-server`, reusing existing BERT transformer layers with RoBERTa's `padding_idx + 1` position-ID offset and tensor prefix handling.

## Acceptance Criteria
1. `ModelConfig::from_hf_config_str` parses `model_type: "roberta"` and `"xlm-roberta"` into `RobertaConfig` / `ModelConfig::Roberta` with `pad_token_id` and `roberta.` prefix loading.
2. CPU golden reference and `embed_lookup.wgsl` / `GpuRobertaModel` match within `1e-4` across masked batches (`pad_token_id = 1`) and `F16Packed`/`F16Auto` weight tiers.
3. End-to-end HTTP/gRPC server components load a RoBERTa/XLM-RoBERTa config cleanly with BPE or SentencePiece Unigram tokenizers.
