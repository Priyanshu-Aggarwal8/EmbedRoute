# Glossary

Canonical terms used across EmbedRoute crates, ADRs, tickets, and shaders.

## Core compute terms

- **Row-major contiguous tensor:** A flat `f32` array where the last dimension (`cols` or `hidden_dim`) varies fastest in memory. Element `(r, c)` in a 2D `[rows, cols]` tensor sits at index `r * cols + c`.
- **Golden reference:** The plain Rust CPU implementation of an operation in `embedroute-core` used as ground truth for GPU differential tests and CPU fallback execution.
- **Differential tolerance:** The maximum allowed elementwise absolute difference (`1e-4` for `f32`) between a CPU golden reference output and the corresponding `wgpu` compute shader output.
- **Storage buffer:** A GPU buffer bound with `wgpu::BufferBindingType::Storage` holding tensor weights, activations, or outputs as `array<f32>`.
- **Uniform buffer:** A small 16-byte-aligned read-only GPU buffer holding tensor dimensions (`M`, `N`, `K`, `eps`) for a dispatch.
- **Staging buffer:** A host-mappable GPU buffer (`MAP_READ | COPY_DST`) used to read computed `f32` outputs back to CPU memory.
- **Workgroup:** A 3D block of shader invocations (`@workgroup_size(x, y, z)`) sharing fast on-chip `var<workgroup>` memory and barrier synchronization (`workgroupBarrier()`).

## Model and encoder terms

- **Encoder:** A bidirectional Transformer stack (such as BERT or BGE-small) that maps token IDs to contextual hidden states and pools them into a fixed-length embedding vector.
- **Mean pooling:** Averaging token hidden states across non-padding positions (weighted by `attention_mask`) to produce one `[hidden_dim]` vector per input sequence.
- **L2 normalization:** Dividing a vector by its Euclidean norm so its length equals `1.0`. Dot product between two L2-normalized vectors equals cosine similarity.

## Routing terms

- **Route:** A named destination (`route_id`, similarity `threshold`, optional `handler` metadata) defined by one or more representative example utterances.
- **Route utterance matrix:** An L2-normalized `[num_utterances, hidden_dim]` matrix precomputed at server startup for fast similarity lookup.
- **L1 exact cache:** A hash-keyed cache mapping normalized query text directly to a prior `RouteDecision` without running GPU inference.
- **L2 semantic route lookup:** Embedding an incoming query, computing dot products against the route utterance matrix, and returning the highest-scoring route if it meets `threshold`.
