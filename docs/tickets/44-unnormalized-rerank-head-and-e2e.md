# Ticket 44: Unnormalized Cross-Encoder RerankHead Logits & Real Reranker E2E

Status: done

## Goal
Fix Cross-Encoder scoring parity so `RerankHead` operates on raw unnormalized pooled hidden states before sigmoid normalization, add `bge-reranker` / `ModernBERT` support to `examples/fetch_model.py`, and add real checkpoint reranker E2E tests.
