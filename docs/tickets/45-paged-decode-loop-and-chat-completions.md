# Ticket 45: Paged KV Write Kernel (reshape_and_cache.wgsl), Causal Decode Loop & /v1/chat/completions

Status: done

## Goal
Add `Tokenizer::decode`, optional `lm_head` / tied word embeddings, `reshape_and_cache.wgsl` writing physical `PagedBlockAllocator` pages, multi-step prefill + paged decode generation with prefix block sharing (`fork_prefix`) and greedy/top-p/temperature sampling on OpenAI-compatible `POST /v1/chat/completions` (`stream` SSE & non-streaming).
