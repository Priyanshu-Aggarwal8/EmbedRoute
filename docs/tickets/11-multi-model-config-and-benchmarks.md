# 11: Multi-model HuggingFace config detection, precision serving, and benchmarks

**What to build:** Auto-detect `bert` and `nomic_bert` architectures from HuggingFace `config.json` (`ModelConfig` and `ModelWeights` in `embedroute-core`), wire `NomicWeights`/`GpuNomicModel` and `WeightPrecision::F16Packed` into `embedroute-server` (`EMBEDROUTE_CONFIG`, `EMBEDROUTE_PRECISION`, `EMBEDROUTE_POOLING`), expand `benches/kernels.rs` with `F32` vs `F16Packed` and batched GPU benchmarks, and document configuration and measured numbers in `README.md`.

**Blocked by:** 10: Batched GPU inference for BERT and NomicEmbed

**Status:** done

- [x] `ModelConfig::from_hf_config_str` parses standard HuggingFace `bert` and `nomic_bert` `config.json` schemas
- [x] `BertEmbedder` and `embedroute-server` serve both `Bert` and `Nomic` checkpoints in `F32` or `F16Packed`
- [x] Integration tests verify HTTP `/v1/embeddings` + `/v1/route` and gRPC RPCs on `F16Packed` and `Nomic` backends
- [x] `criterion` benchmarks compare CPU vs GPU `F32` vs `F16Packed` and batched throughput
- [x] `README.md` updated cleanly and all verification gates (`fmt`, `clippy`, `naga`, `test`) pass
