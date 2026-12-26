# Verified Benchmarks

All bare-metal and baseline GPU/CPU benchmarks for **EmbedRoute** are consolidated here.

- **RTX 4050 & Intel(R) Graphics:** Measured on `main` @ `71bcbc8` (Windows `x86_64`, compiled with `cargo 1.100.1` `x86_64-pc-windows-gnu` release profile) using `BAAI/bge-small-en-v1.5` (`384`-dim) and `cargo bench -p embedroute-benches --bench kernels`.
- **GeForce MX450 Baseline:** Historical `v4.2.0`/`v5.0.0` Vulkan reference originally recorded on `NVIDIA GeForce MX450`.
- **AMD RDNA (Linux RADV / Windows DX12) & Apple M1–M4 (Metal):** `pending capture` — bare-metal AMD RDNA and Apple Silicon hardware are not available on the current Windows RTX 4050 capture host. No values are estimated or interpolated.

---

## Reproducible Capture Protocol

Use the commands below to capture bare-metal vendor telemetry (CLI flags verified against `crates/server/src/main.rs` and `examples/convert_beir_corpus.py`).

### Required Host Metadata

Record all of the following alongside every submitted benchmark run:

| Field | What to Record |
| --- | --- |
| **GPU Name** | Exact `wgpu` adapter name, device class (`DiscreteGpu` / `IntegratedGpu`), and VRAM or unified memory capacity |
| **Driver Version** | Exact driver/stack version (e.g., Mesa RADV version on Linux, AMD Adrenalin on Windows, macOS/Metal version on Apple Silicon) |
| **Backend** | `wgpu` backend (`vulkan` / `dx12` / `metal`), `supports_shader_f16` capability flag, and any `WGPU_BACKEND` or `EMBEDROUTE_ADAPTER` override |
| **OS** | OS name, release/build, kernel version, and CPU architecture |
| **RAM** | Total system RAM (note unified/shared memory for iGPU and Apple Silicon) |
| **Commit SHA** | Exact git commit SHA (`git rev-parse --short HEAD`), plus `rustc`/`cargo` version and target triple |
| **Model & Corpus** | Checkpoint ID/dim (e.g., `BAAI/bge-small-en-v1.5`, `384`-dim) and retrieval corpus ID, doc/query counts, and `--seed` |

### Environment Variables

- `EMBEDROUTE_MODEL` (required): path to model weights (e.g., `model.safetensors`).
- `EMBEDROUTE_VOCAB` (required unless `tokenizer.json` or `vocab.txt` sits beside `EMBEDROUTE_MODEL`): path to tokenizer/vocab file.
- `EMBEDROUTE_ROUTES` (required only for `serve` and `eval-routes`; optional for `verify`, `bench`, `bench-matrix`, and `bench-retrieval`).
- `WGPU_BACKEND`: `vulkan`, `dx12`, or `metal`.
- `EMBEDROUTE_ADAPTER` (optional): substring match to pin a specific GPU adapter on multi-GPU hosts.
- `EMBEDROUTE_BACKEND=cpu` (optional): force CPU reference execution.
- `EMBEDROUTE_PRECISION` (optional): `f32`, `f16`, `f16_hw`, `i8`, or `i4` (note: `bench-matrix` and `bench-retrieval` automatically sweep all five precisions).
- `EMBEDROUTE_MAX_SEQ_LEN` (optional, default `128`), `EMBEDROUTE_MODEL_NAME` (optional, default `bge-small-en-v1.5`), `EMBEDROUTE_CONFIG`, `EMBEDROUTE_ARCH`, `EMBEDROUTE_POOLING`.

### Exact Capture Commands

```sh
# 1. End-to-end precision x batch matrix (sweeps f32, f16, f16_hw, i8, i4 across batch 1/8/32)
#    Prints JSON report followed by a markdown table.
WGPU_BACKEND=vulkan \
EMBEDROUTE_MODEL=/path/to/model.safetensors \
EMBEDROUTE_VOCAB=/path/to/tokenizer.json \
embedroute-server bench-matrix 30

# 2. Convert a BEIR (or MTEB) dataset into deterministic RetrievalCorpus JSON
#    Flags: --format {beir,mteb} (default beir), --input, --output, --seed (default 0),
#           --max-queries, --max-docs, --self-test
python examples/convert_beir_corpus.py \
  --format beir \
  --input /path/to/beir-dataset-dir \
  --output corpus.json \
  --seed 0

# 3. Retrieval quality, latency, and memory breakdown with MaxSim reranking
#    Usage: bench-retrieval [corpus.json] [iters] [--rerank none|cross_encoder|maxsim] [--rerank-top-k N]
#    Sweeps f32, f16, f16_hw, i8, i4 across dense, ivf(c=4,p=2), and hybrid(a=0.35).
#    Record the full JSON output (including reported memory breakdown fields) and markdown table.
WGPU_BACKEND=vulkan \
EMBEDROUTE_MODEL=/path/to/model.safetensors \
EMBEDROUTE_VOCAB=/path/to/tokenizer.json \
embedroute-server bench-retrieval corpus.json 5 --rerank maxsim --rerank-top-k 20

# 4. Supporting single-request parity, warmed latency, and kernel microbenchmarks
embedroute-server verify
embedroute-server bench 50
cargo bench -p embedroute-benches --bench kernels
```

Windows PowerShell 5.1 equivalent for step 1 (`AMD RDNA`, `DX12`):

```powershell
$env:WGPU_BACKEND = "dx12"
$env:EMBEDROUTE_MODEL = "C:\path\to\model.safetensors"
$env:EMBEDROUTE_VOCAB = "C:\path\to\tokenizer.json"
embedroute-server bench-matrix 30
embedroute-server bench-retrieval corpus.json 5 --rerank maxsim --rerank-top-k 20
```

For Apple Silicon (`M1–M4`), replace `WGPU_BACKEND=vulkan` with `WGPU_BACKEND=metal`. For Linux `AMD RDNA` (`RADV`), keep `WGPU_BACKEND=vulkan`.

---

## Side-by-Side Vendor Parity Comparison

*Existing verified rows (`RTX 4050`, `Intel iGPU`, `MX450`) were captured with `bench-matrix 10` and default retrieval corpus (`16` docs / `8` queries, `iters=3`). Pending vendor columns target the `bench-matrix 30` and `bench-retrieval <corpus.json> 5 --rerank maxsim --rerank-top-k 20` protocol above.*

| Metric / Workload | `Intel Core 5 210H` (CPU) | `Intel(R) Graphics` (iGPU) | `NVIDIA MX450` (Baseline) | `NVIDIA RTX 4050 Laptop` (6 GB) | `AMD RDNA` (Linux RADV) | `AMD RDNA` (Windows DX12) | `Apple M1–M4` (Metal) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`bge-small` `batch=32` (Vulkan best)** | `12.1–18.1 vec/s` | `127.5 vec/s` (`f16_hw`, `6.42x`) | `390.5 vec/s` (`f16_hw`, `22.50x`) | **`1779.4 vec/s`** (`i8_packed`, `147.78x`) | `pending capture` | `n/a` | `n/a` |
| **`bge-small` `batch=32` (DX12 best)** | `12.1–22.0 vec/s` | `170.8 vec/s` (`f16_packed`, `7.71x`) | `n/a` | **`2066.3 vec/s`** (`f16_packed`, `162.66x`) | `n/a` | `pending capture` | `n/a` |
| **`bge-small` `batch=32` (Metal best)** | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `pending capture` |
| **`bge-small` `batch=1` (Vulkan best)** | `9.5–9.7 vec/s` | `23.2 vec/s` (`f16_hw`, `43.77 ms`) | `n/a` | **`90.9 vec/s`** (`i8_packed`, `10.92 ms`) | `pending capture` | `n/a` | `n/a` |
| **`bge-small` `batch=1` (DX12 best)** | `10.1–17.3 vec/s` | `33.4 vec/s` (`f16_packed`, `27.89 ms`) | `n/a` | **`65.1 vec/s`** (`f32`, `15.65 ms`) | `n/a` | `pending capture` | `n/a` |
| **`bge-small` `batch=1` (Metal best)** | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `pending capture` |
| **Warmed `bench 50` (`i8_packed`)** | — | `33.77 ms` (`29.6 vec/s`, Vulkan) | — | **`6.92 ms`** (`132.2 vec/s`, Vulkan) | `pending capture` | `pending capture` | `pending capture` |
| **Warmed `bench 50` (`i4_packed`)** | — | `38.69 ms` (`25.9 vec/s`, Vulkan) | `17.95 ms` (`65.6 vec/s`, Vulkan) | **`8.86 ms`** (`114.9 vec/s`, Vulkan) | `pending capture` | `pending capture` | `pending capture` |
| **`bench-retrieval` dense (`i8_packed`)** | `14.2–14.4 q/s` | `24.1 q/s` (`40.94 ms`, Vulkan) | — | **`96.0 q/s`** (`10.53 ms`, Vulkan) | `pending capture` | `pending capture` | `pending capture` |
| **`384`-dim `6L` (`seq64`, `F16Auto` kernel)** | `83.65–85.20 ms` | `23.84 ms` (`3.57x`) | `8.71 ms` (`10.3x`) | **`4.64 ms`** (`18.0x`) | `pending capture` | `pending capture` | `pending capture` |
| **`384`-dim `6L` (`batch=8`, `F16Packed`)** | `673.88–705.97 ms` | `166.82 ms` (`4.23x`) | `33.55 ms` (`21.3x`) | **`10.91 ms`** (`61.8x`) | `pending capture` | `pending capture` | `pending capture` |
| **`768`-dim `6L` (`seq64`, `I8Packed` kernel)** | `494.26–539.28 ms` | `60.71 ms` (`8.88x`) | `17.53 ms` (`31.8x`) | **`7.87 ms`** (`62.8x`) | `pending capture` | `pending capture` | `pending capture` |
| **Shared-KV FlashAttention (`seq512`, `768d`)** | `109.71–126.15 ms` | `164.97 ms` (`0.67x`) | `36.86 ms` (`4.32x`) | **`12.15 ms`** (`10.38x`) | `pending capture` | `pending capture` | `pending capture` |
| **Cosine Matrix (`4096 x 384`)** | `774.53–776.71 µs` | `1.30 ms` (`0.60x`) | `1.02 ms` (`1.14x`) | **`186.35 µs`** (`4.17x`) | `pending capture` | `pending capture` | `pending capture` |

### Side-by-Side Retrieval Quality & Footprint Parity

*Verified rows below come from Sections 1.4 and 2.4 (default corpus: `16` docs, `8` queries, `iters=3`, no reranker). Pending vendor slots use `bench-retrieval <corpus.json> 5 --rerank maxsim --rerank-top-k 20`. No values are estimated or interpolated.*

| Hardware / Backend | Precision | Mode / Rerank | Corpus | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Intel Core 5 210H` (CPU) | `cpu_f32` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `73.37` | `80.68` | `14.4` | `n/a` | `24.0` | verified |
| `Intel Core 5 210H` (CPU) | `cpu_f32` | `ivf(c=4,p=2)` | default (`16/8`, `i=3`) | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `76.72` | `92.44` | `13.2` | `n/a` | `30.2` | verified |
| `Intel Core 5 210H` (CPU) | `cpu_f32` | `hybrid(a=0.35)` | default (`16/8`, `i=3`) | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `74.79` | `92.34` | `13.7` | `n/a` | `24.0` | verified |
| `NVIDIA RTX 4050` (Vulkan) | `f32` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `12.98` | `14.64` | `76.4` | `126.46` | `24.0` | verified |
| `NVIDIA RTX 4050` (Vulkan) | `f16_hw` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `11.14` | `12.27` | `90.9` | `85.96` | `24.0` | verified |
| `NVIDIA RTX 4050` (Vulkan) | `i8_packed` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | **`10.53`** | `12.23` | **`96.0`** | `65.71` | `24.0` | verified |
| `NVIDIA RTX 4050` (Vulkan) | `i8_packed` | `ivf(c=4,p=2)` | default (`16/8`, `i=3`) | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `10.87` | `11.97` | `94.1` | `65.71` | `30.2` | verified |
| `NVIDIA RTX 4050` (Vulkan) | `i8_packed` | `hybrid(a=0.35)` | default (`16/8`, `i=3`) | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `10.76` | `12.26` | `91.8` | `65.71` | `24.0` | verified |
| `NVIDIA RTX 4050` (Vulkan) | `i4_packed` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.886` | `0.854` | `11.08` | `12.85` | `89.8` | **`55.59`** | `24.0` | verified |
| `NVIDIA RTX 4050` (Vulkan) | `i8_packed` | `maxsim(top_k=20)` | BEIR/MTEB (`i=5`) | — | — | — | — | — | — | — | — | — | — | pending capture |
| `Intel(R) Graphics` (Vulkan) | `f32` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `45.43` | `54.46` | `21.9` | `126.46` | `24.0` | verified |
| `Intel(R) Graphics` (Vulkan) | `f16_hw` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `45.20` | `51.98` | `22.3` | `85.96` | `24.0` | verified |
| `Intel(R) Graphics` (Vulkan) | `i8_packed` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | **`40.94`** | `51.23` | **`24.1`** | `65.71` | `24.0` | verified |
| `Intel(R) Graphics` (Vulkan) | `i8_packed` | `ivf(c=4,p=2)` | default (`16/8`, `i=3`) | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `45.49` | `49.58` | `22.9` | `65.71` | `30.2` | verified |
| `Intel(R) Graphics` (Vulkan) | `i8_packed` | `hybrid(a=0.35)` | default (`16/8`, `i=3`) | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `42.98` | `50.01` | `23.3` | `65.71` | `24.0` | verified |
| `Intel(R) Graphics` (Vulkan) | `i4_packed` | `dense` | default (`16/8`, `i=3`) | `0.500` | `0.938` | `1.000` | `0.886` | `0.854` | `44.39` | `50.28` | `22.4` | **`55.59`** | `24.0` | verified |
| `NVIDIA MX450` (Vulkan) | — | — | not recorded in v4.2/v5.0 | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | n/a |
| `AMD RDNA` (Linux RADV) | `f32`/`f16_hw`/`i8_packed`/`i4_packed` | `dense` / `ivf` / `hybrid` + `maxsim(top_k=20)` | BEIR/MTEB (`i=5`) | — | — | — | — | — | — | — | — | — | — | pending capture |
| `AMD RDNA` (Windows DX12) | `f32`/`f16_packed`/`i8_packed`/`i4_packed` | `dense` / `ivf` / `hybrid` + `maxsim(top_k=20)` | BEIR/MTEB (`i=5`) | — | — | — | — | — | — | — | — | — | — | pending capture |
| `Apple M1–M4` (Metal) | `f32`/`f16_hw`/`i8_packed`/`i4_packed` | `dense` / `ivf` / `hybrid` + `maxsim(top_k=20)` | BEIR/MTEB (`i=5`) | — | — | — | — | — | — | — | — | — | — | pending capture |

---

## 1. NVIDIA GeForce RTX 4050 Laptop GPU (`6 GB`, Vulkan & DX12)

### Environment

| Component | Measured Value |
| --- | --- |
| **GPU Adapter** | `NVIDIA GeForce RTX 4050 Laptop GPU` (`DiscreteGpu`, `6141 MiB` VRAM, driver `616.64`) |
| **CPU Reference** | `Intel(R) Core(TM) 5 210H` (`8` cores / `12` logical processors) |
| **Backends** | `wgpu` **Vulkan** (`supports_shader_f16=true`) and **DirectX 12 (`Dx12`)** (`supports_shader_f16=false`) |
| **Checkpoint** | `BAAI/bge-small-en-v1.5` (`384`-dim, `model.safetensors` + `tokenizer.json`) |

### 1.1 End-to-End Matrix — Vulkan (`embedroute-server bench-matrix 10`)

| Precision | Batch | p50 (ms) | p95 (ms) | Throughput (vec/s) | vs CPU | Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_f32` | `1` | `106.46` | `114.85` | `9.5` | `1.00x` | `1.00000` |
| `cpu_f32` | `8` | `673.11` | `698.93` | `11.9` | `1.00x` | `1.00000` |
| `cpu_f32` | `32` | `2670.98` | `2721.53` | `12.1` | `1.00x` | `1.00000` |
| `f32` | `1` | `14.25` | `15.49` | `71.5` | `7.47x` | `1.00000` |
| `f32` | `8` | `13.75` | `17.13` | `558.3` | `48.95x` | `1.00000` |
| `f32` | `32` | `18.88` | `20.20` | `1689.4` | `141.48x` | `1.00000` |
| `f16_packed` | `1` | `12.23` | `13.02` | `82.7` | `8.71x` | `1.00000` |
| `f16_packed` | `8` | `13.06` | `13.93` | `603.9` | `51.54x` | `1.00000` |
| `f16_packed` | `32` | `19.45` | `20.25` | `1658.4` | `137.33x` | `1.00000` |
| `f16_hw` | `1` | `11.80` | `13.80` | `83.6` | `9.02x` | `1.00000` |
| `f16_hw` | `8` | `13.86` | `14.74` | `583.8` | `48.57x` | `1.00000` |
| `f16_hw` | `32` | `18.47` | `19.60` | `1740.8` | `144.59x` | `1.00000` |
| **`i8_packed` (`4x`)** | `1` | **`10.92`** | `12.70` | **`90.9`** | **`9.75x`** | `0.99985` |
| **`i8_packed` (`4x`)** | `8` | **`12.51`** | `13.30` | **`644.0`** | **`53.80x`** | `0.99985` |
| **`i8_packed` (`4x`)** | **`32`** | **`18.07`** | `19.15` | **`1779.4`** | **`147.78x`** | `0.99985` |
| `i4_packed` (`8x`) | `1` | `13.06` | `14.28` | `78.5` | `8.15x` | `0.98096` |
| `i4_packed` (`8x`) | `8` | `13.80` | `14.44` | `582.0` | `48.77x` | `0.98096` |
| `i4_packed` (`8x`) | `32` | `22.90` | `23.55` | `1421.6` | `116.64x` | `0.98096` |

### 1.2 End-to-End Matrix — DirectX 12 (`WGPU_BACKEND=dx12`)

On DX12, `wgpu` reports `supports_shader_f16=false`, so `f16_hw` falls back to `f16_packed`.

| Precision | Batch | p50 (ms) | p95 (ms) | Throughput (vec/s) | vs CPU | Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_f32` | `1` | `96.49` | `118.11` | `10.1` | `1.00x` | `1.00000` |
| `cpu_f32` | `8` | `637.19` | `645.09` | `12.7` | `1.00x` | `1.00000` |
| `cpu_f32` | `32` | `2599.24` | `2786.72` | `12.1` | `1.00x` | `1.00000` |
| `f32` | `1` | `15.65` | `17.96` | `65.1` | `6.17x` | `1.00000` |
| `f32` | `8` | `15.92` | `23.95` | `471.4` | `40.02x` | `1.00000` |
| `f32` | `32` | `16.31` | `21.89` | `1823.7` | `159.32x` | `1.00000` |
| `f16_packed` | `1` | `16.59` | `19.24` | `62.3` | `5.82x` | `1.00000` |
| `f16_packed` | `8` | `16.07` | `16.40` | `515.0` | `39.64x` | `1.00000` |
| `f16_packed` | `32` | `17.19` | `19.46` | `1942.7` | `151.17x` | `1.00000` |
| `f16_packed` (`f16_hw` fallback) | `1` | `15.72` | `19.24` | `64.4` | `6.14x` | `1.00000` |
| `f16_packed` (`f16_hw` fallback) | `8` | `15.94` | `18.48` | `506.9` | `39.97x` | `1.00000` |
| **`f16_packed` (`f16_hw` fallback)** | **`32`** | **`15.98`** | `17.72` | **`2066.3`** | **`162.66x`** | `1.00000` |
| `i8_packed` (`4x`) | `1` | `16.09` | `17.26` | `64.6` | `6.00x` | `0.99985` |
| `i8_packed` (`4x`) | `8` | `15.64` | `20.24` | `512.5` | `40.73x` | `0.99985` |
| `i8_packed` (`4x`) | `32` | `16.12` | `19.02` | `1925.3` | `161.19x` | `0.99985` |
| `i4_packed` (`8x`) | `1` | `16.14` | `17.86` | `63.6` | `5.98x` | `0.98096` |
| `i4_packed` (`8x`) | `8` | **`15.57`** | `18.66` | **`515.2`** | **`40.94x`** | `0.98096` |
| `i4_packed` (`8x`) | `32` | `18.90` | `20.34` | `1762.2` | `137.56x` | `0.98096` |

### 1.3 Single-Request Parity, Routing & Warmed Latency (`verify`, `eval-routes`, `bench 50`)

Measured on Vulkan against [examples/routes.json](examples/routes.json) (`3` routes, `9` utterances):

| Precision | Verify Cosine | Max Abs Diff | Route Accuracy | Warmed `p50` (ms) | Warmed `p95` (ms) | Single-Stream (`vec/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32` (`verify`) | `1.00000` | `1.42e-7` | — | — | — | — |
| `f16_hw` | `1.00000` | `4.91e-5` | `100%` (`9/9`, `126.86 ms`) | `8.00` | `9.51` | `121.9` |
| **`i8_packed`** | `0.99985` | `2.63e-3` | `100%` (`9/9`, `105.81 ms`) | **`6.92`** | `9.75` | **`132.2`** |
| `i4_packed` | `0.98264` | `3.10e-2` | `100%` (`9/9`, `114.68 ms`) | `8.86` | `9.98` | `114.9` |

*(DX12 `verify` at `f32` passed with `cosine_similarity = 1.00000`, `max_abs_diff = 1.19e-7`.)*

### 1.4 Retrieval Quality & Footprint (`embedroute-server bench-retrieval`, Vulkan)

Default corpus (`16` documents, `8` queries, `iters=3`):

| Backend | Precision | Mode | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu` | `cpu_f32` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `73.37` | `80.68` | `14.4` | `n/a` | `24.0` |
| `cpu` | `cpu_f32` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `76.72` | `92.44` | `13.2` | `n/a` | `30.2` |
| `cpu` | `cpu_f32` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `74.79` | `92.34` | `13.7` | `n/a` | `24.0` |
| `gpu` | `f32` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `12.98` | `14.64` | `76.4` | `126.46` | `24.0` |
| `gpu` | `f32` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `11.75` | `13.58` | `84.9` | `126.46` | `30.2` |
| `gpu` | `f32` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `12.10` | `13.97` | `81.4` | `126.46` | `24.0` |
| `gpu` | `f16_packed` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `10.94` | `12.36` | `89.9` | `85.96` | `24.0` |
| `gpu` | `f16_packed` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `11.20` | `12.73` | `90.6` | `85.96` | `30.2` |
| `gpu` | `f16_packed` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `11.17` | `12.85` | `89.7` | `85.96` | `24.0` |
| `gpu` | `f16_hw` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `11.14` | `12.27` | `90.9` | `85.96` | `24.0` |
| `gpu` | `f16_hw` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `11.74` | `13.51` | `86.4` | `85.96` | `30.2` |
| `gpu` | `f16_hw` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `11.02` | `12.52` | `91.3` | `85.96` | `24.0` |
| `gpu` | `i8_packed` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | **`10.53`** | `12.23` | **`96.0`** | `65.71` | `24.0` |
| `gpu` | `i8_packed` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `10.87` | `11.97` | `94.1` | `65.71` | `30.2` |
| `gpu` | `i8_packed` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `10.76` | `12.26` | `91.8` | `65.71` | `24.0` |
| `gpu` | `i4_packed` | `dense` | `0.500` | `0.938` | `1.000` | `0.886` | `0.854` | `11.08` | `12.85` | `89.8` | **`55.59`** | `24.0` |
| `gpu` | `i4_packed` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.840` | `0.813` | `10.82` | `12.56` | `92.1` | **`55.59`** | `30.2` |
| `gpu` | `i4_packed` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `10.92` | `12.83` | `90.5` | **`55.59`** | `24.0` |

### 1.5 Kernel Microbenchmarks (`cargo bench -p embedroute-benches --bench kernels`, Vulkan)

| Workload | CPU golden | `wgpu` GPU | Speedup |
| --- | --- | --- | --- |
| `matmul_256x256` | `2.29 ms` | `1.15 ms` | `2.00x` |
| `384`-dim `6L` (`seq64`, `F32`) | `83.65 ms` | `5.12 ms` | `16.3x` |
| `384`-dim `6L` (`seq64`, `F16Packed`) | `83.65 ms` | `4.85 ms` | `17.3x` |
| **`384`-dim `6L` (`seq64`, `F16Auto`)** | `83.65 ms` | **`4.64 ms`** | **`18.0x`** |
| **`384`-dim `6L` batched (`batch=8`, `seq64`, `F16Packed`)** | `673.88 ms` | **`10.91 ms`** (`1.36 ms/item`) | **`61.8x`** |
| `384`-dim `6L` skewed varlen (`1x128 + 7x8`, `F16Packed`) | n/a | **`6.56 ms`** | n/a |
| `768`-dim `6L` (`seq64`, `F32`) | `494.26 ms` | `8.49 ms` | `58.2x` |
| `768`-dim `6L` (`seq64`, `F16Packed`) | `494.26 ms` | `8.49 ms` | `58.2x` |
| `768`-dim `6L` (`seq64`, `F16Auto`) | `494.26 ms` | `8.25 ms` | `59.9x` |
| **`768`-dim `6L` (`seq64`, `I8Packed` `4x` compressed)** | `494.26 ms` | **`7.87 ms`** | **`62.8x`** |
| Shared-KV FlashAttention (`seq512`, `768`-dim) | `126.15 ms` | **`12.15 ms`** | **`10.38x`** |
| Utterance matrix cosine (`4096` x `384`) | `776.71 µs` | **`186.35 µs`** | **`4.17x`** |

### 1.6 Live HTTP Soak & Concurrent Load (`bge-small-en-v1.5`, `f16_packed`, Vulkan release binary)

Measured against `target/release/embedroute-server.exe serve` on `127.0.0.1:18080`:

| Harness | Config | OK | Errors | Throughput | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `examples/soak_test.py` | `duration=10s`, `workers=4`, `--mutate` | `8,668` (`18` mutations) | `0` (`0` mut) | `~867 req/s` | `2.65` | — | `28.14` |
| `examples/bench_vs_backends.py` | `batch_size=8`, `requests=40`, `concurrency=4` | `40` | `0` | `44.6 req/s` (`356.6 vec/s`) | `87.82` | `116.35` | `117.32` |
| Router L1 exact cache hit | `341.14 ns` | n/a | n/a |
| Router L2 cosine lookup (`64` routes) | `12.79 µs` | n/a | n/a |
| Router coarse-to-fine `IVF` (`4,096` utterances, `k=64`, `nprobe=4`) | `112.38 µs` (vs `765.46 µs` flat) | n/a | `6.81x` |

### 1.6 How the RTX 4050 (6 GB) Performs

1. **4.5x–5.3x faster than the MX450 baseline:** At `batch=32`, the RTX 4050 hits **`1779.4 vec/s`** (`i8_packed`) / **`1740.8 vec/s`** (`f16_hw`) on Vulkan and **`2066.3 vec/s`** (`f16_packed`) on DX12, up to `162.66x` over CPU.
2. **Vulkan vs. DX12 trade-off:** Vulkan delivers lower single-request latency (`6.92 ms` in `bench 50`, `10.92 ms` at `batch=1`) and hardware `SHADER_F16` (`supports_shader_f16=true`), while DX12 reaches higher `batch=32` throughput (`15.98–18.90 ms` vs `18.07–22.90 ms`).
3. **Quantization balance:** `i8_packed` trims `bge-small-en-v1.5` weights from `126.46 MB` to `65.71 MB` while hitting top Vulkan speed (`1779.4 vec/s`, `96.0 q/s` retrieval, `cos = 0.99985`, `100%` route accuracy). `i4_packed` compresses further to `55.59 MB` (`1421.6` Vulkan / `1762.2` DX12 `vec/s`, `100%` route accuracy).

---

## 2. Intel(R) Graphics (Integrated GPU, Vulkan & DX12)

### Environment & Direct Adapter Pinning

The integrated GPU is selected directly without switching Windows/BIOS display GPUs using `EMBEDROUTE_ADAPTER`:
- `EMBEDROUTE_ADAPTER="intel(r) graphics vulkan"` (`IntegratedGpu`, `supports_shader_f16=true`)
- `EMBEDROUTE_ADAPTER="intel(r) graphics dx12"` (`IntegratedGpu`, `supports_shader_f16=false`)

| Component | Measured Value |
| --- | --- |
| **GPU Adapter** | `Intel(R) Graphics` (`IntegratedGpu`, driver `32.0.101.7076`) |
| **CPU Reference** | `Intel(R) Core(TM) 5 210H` (`8` cores / `12` logical processors) |
| **Checkpoint** | `BAAI/bge-small-en-v1.5` (`384`-dim, `model.safetensors` + `tokenizer.json`) |

### 2.1 End-to-End Matrix — Vulkan (`EMBEDROUTE_ADAPTER="intel(r) graphics vulkan"`)

| Precision | Batch | p50 (ms) | p95 (ms) | Throughput (vec/s) | vs CPU | Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_f32` | `1` | `104.39` | `107.07` | `9.7` | `1.00x` | `1.00000` |
| `cpu_f32` | `8` | `694.27` | `721.74` | `11.5` | `1.00x` | `1.00000` |
| `cpu_f32` | `32` | `1614.08` | `2369.93` | `18.1` | `1.00x` | `1.00000` |
| `f32` | `1` | `47.08` | `52.20` | `21.8` | `2.22x` | `1.00000` |
| `f32` | `8` | `101.88` | `104.60` | `79.2` | `6.81x` | `1.00000` |
| `f32` | `32` | `294.25` | `299.75` | `108.6` | `5.49x` | `1.00000` |
| `f16_packed` | `1` | `46.86` | `54.30` | `21.7` | `2.23x` | `1.00000` |
| `f16_packed` | `8` | `102.97` | `110.81` | `78.7` | `6.74x` | `1.00000` |
| `f16_packed` | `32` | `289.38` | `290.29` | `110.7` | `5.58x` | `1.00000` |
| **`f16_hw`** | `1` | `43.77` | `46.66` | **`23.2`** | `2.39x` | `1.00000` |
| **`f16_hw`** | `8` | **`91.00`** | `99.06` | **`88.6`** | **`7.63x`** | `1.00000` |
| **`f16_hw`** | **`32`** | **`251.26`** | `252.43` | **`127.5`** | **`6.42x`** | `1.00000` |
| `i8_packed` (`4x`) | `1` | **`43.14`** | `49.73` | `23.1` | **`2.42x`** | `0.99985` |
| `i8_packed` (`4x`) | `8` | `92.81` | `97.97` | `86.6` | `7.48x` | `0.99985` |
| `i8_packed` (`4x`) | `32` | `276.73` | `277.69` | `115.6` | `5.83x` | `0.99985` |
| `i4_packed` (`8x`) | `1` | `48.59` | `54.03` | `20.8` | `2.15x` | `0.98096` |
| `i4_packed` (`8x`) | `8` | `102.92` | `112.77` | `77.8` | `6.75x` | `0.98096` |
| `i4_packed` (`8x`) | `32` | `301.63` | `303.53` | `106.3` | `5.35x` | `0.98096` |

### 2.2 End-to-End Matrix — DirectX 12 (`EMBEDROUTE_ADAPTER="intel(r) graphics dx12"`)

On DX12, `wgpu` reports `supports_shader_f16=false`, so `f16_hw` falls back to `f16_packed`.

| Precision | Batch | p50 (ms) | p95 (ms) | Throughput (vec/s) | vs CPU | Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_f32` | `1` | `58.96` | `59.92` | `17.3` | `1.00x` | `1.00000` |
| `cpu_f32` | `8` | `384.31` | `415.45` | `20.6` | `1.00x` | `1.00000` |
| `cpu_f32` | `32` | `1445.44` | `1488.17` | `22.0` | `1.00x` | `1.00000` |
| `f32` | `1` | `36.12` | `48.01` | `27.9` | `1.63x` | `1.00000` |
| `f32` | `8` | `64.35` | `72.05` | `123.8` | `5.97x` | `1.00000` |
| `f32` | `32` | `195.37` | `197.53` | `163.9` | `7.40x` | `1.00000` |
| **`f16_packed`** | `1` | **`27.89`** | `42.23` | **`33.4`** | **`2.11x`** | `1.00000` |
| **`f16_packed`** | `8` | `62.94` | `71.12` | **`126.3`** | `6.11x` | `1.00000` |
| **`f16_packed`** | **`32`** | **`187.43`** | `188.25` | **`170.8`** | **`7.71x`** | `1.00000` |
| `f16_packed` (`f16_hw` fallback) | `1` | `28.76` | `40.60` | `33.3` | `2.05x` | `1.00000` |
| `f16_packed` (`f16_hw` fallback) | `8` | **`62.61`** | `71.26` | `124.7` | **`6.14x`** | `1.00000` |
| `f16_packed` (`f16_hw` fallback) | `32` | `189.26` | `189.99` | `169.3` | `7.64x` | `1.00000` |
| `i8_packed` (`4x`) | `1` | `31.98` | `33.10` | `31.3` | `1.84x` | `0.99985` |
| `i8_packed` (`4x`) | `8` | `62.78` | `71.27` | `125.2` | `6.12x` | `0.99985` |
| `i8_packed` (`4x`) | `32` | `188.50` | `190.04` | `169.7` | `7.67x` | `0.99985` |
| `i4_packed` (`8x`) | `1` | `35.04` | `43.22` | `29.0` | `1.68x` | `0.98096` |
| `i4_packed` (`8x`) | `8` | `66.37` | `74.95` | `120.0` | `5.79x` | `0.98096` |
| `i4_packed` (`8x`) | `32` | `197.07` | `198.28` | `162.3` | `7.33x` | `0.98096` |

### 2.3 Single-Request Parity, Routing & Warmed Latency (`verify`, `eval-routes`, `bench 50`)

Measured on Vulkan against [examples/routes.json](examples/routes.json) (`3` routes, `9` utterances):

| Precision | Verify Cosine | Max Abs Diff | Route Accuracy | Warmed `p50` (ms) | Warmed `p95` (ms) | Single-Stream (`vec/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32` (`verify`) | `1.00000` | `1.49e-7` | — | — | — | — |
| `f16_hw` | `1.00000` | `5.26e-5` | `100%` (`9/9`, `384.92 ms`) | `37.17` | `38.91` | `26.9` |
| **`i8_packed`** | `0.99985` | `2.63e-3` | `100%` (`9/9`, `356.52 ms`) | **`33.77`** | `35.00` | **`29.6`** |
| `i4_packed` | `0.98264` | `3.10e-2` | `100%` (`9/9`, `430.86 ms`) | `38.69` | `40.43` | `25.9` |

*(DX12 `verify` at `f32` passed with `cosine_similarity = 1.00000`, `max_abs_diff = 1.12e-7`.)*

### 2.4 Retrieval Quality & Footprint (`embedroute-server bench-retrieval`, Vulkan)

Default corpus (`16` documents, `8` queries, `iters=3`):

| Backend | Precision | Mode | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu` | `cpu_f32` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `70.44` | `88.52` | `14.2` | `n/a` | `24.0` |
| `cpu` | `cpu_f32` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `71.79` | `86.96` | `13.7` | `n/a` | `30.2` |
| `cpu` | `cpu_f32` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `64.08` | `73.04` | `16.3` | `n/a` | `24.0` |
| `gpu` | `f32` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `45.43` | `54.46` | `21.9` | `126.46` | `24.0` |
| `gpu` | `f32` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `45.70` | `55.32` | `21.9` | `126.46` | `30.2` |
| `gpu` | `f32` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `43.73` | `53.88` | `22.2` | `126.46` | `24.0` |
| `gpu` | `f16_packed` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `46.55` | `49.52` | `21.9` | `85.96` | `24.0` |
| `gpu` | `f16_packed` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `42.42` | `53.71` | `22.1` | `85.96` | `30.2` |
| `gpu` | `f16_packed` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `40.76` | `52.44` | `23.2` | `85.96` | `24.0` |
| `gpu` | `f16_hw` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | `45.20` | `51.98` | `22.3` | `85.96` | `24.0` |
| `gpu` | `f16_hw` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `46.63` | `50.78` | `21.4` | `85.96` | `30.2` |
| `gpu` | `f16_hw` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `43.04` | `50.35` | `22.8` | `85.96` | `24.0` |
| `gpu` | `i8_packed` | `dense` | `0.500` | `0.938` | `1.000` | `0.893` | `0.875` | **`40.94`** | `51.23` | **`24.1`** | `65.71` | `24.0` |
| `gpu` | `i8_packed` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.846` | `0.833` | `45.49` | `49.58` | `22.9` | `65.71` | `30.2` |
| `gpu` | `i8_packed` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `42.98` | `50.01` | `23.3` | `65.71` | `24.0` |
| `gpu` | `i4_packed` | `dense` | `0.500` | `0.938` | `1.000` | `0.886` | `0.854` | `44.39` | `50.28` | `22.4` | **`55.59`** | `24.0` |
| `gpu` | `i4_packed` | `ivf(c=4,p=2)` | `0.500` | `0.875` | `0.938` | `0.840` | `0.813` | `44.61` | `51.04` | `22.1` | **`55.59`** | `30.2` |
| `gpu` | `i4_packed` | `hybrid(a=0.35)` | `0.688` | `1.000` | `1.000` | `0.966` | `1.000` | `43.23` | `50.30` | `22.5` | **`55.59`** | `24.0` |

### 2.5 Kernel Microbenchmarks (`cargo bench -p embedroute-benches --bench kernels`, Vulkan)

| Workload | CPU golden | `wgpu` GPU | Speedup |
| --- | --- | --- | --- |
| `matmul_256x256` | `1.28 ms` | `4.34 ms` | `0.30x` (CPU faster) |
| `384`-dim `6L` (`seq64`, `F32`) | `85.20 ms` | `28.71 ms` | `2.97x` |
| `384`-dim `6L` (`seq64`, `F16Packed`) | `85.20 ms` | `28.60 ms` | `2.98x` |
| **`384`-dim `6L` (`seq64`, `F16Auto`)** | `85.20 ms` | **`23.84 ms`** | **`3.57x`** |
| `384`-dim `6L` batched (`batch=8`, `seq64`, `F16Packed`) | `705.97 ms` | `166.82 ms` (`20.85 ms/item`) | `4.23x` |
| `384`-dim `6L` skewed varlen (`1x128 + 7x8`, `F16Packed`) | n/a | `78.99 ms` | n/a |
| `768`-dim `6L` (`seq64`, `F32`) | `539.28 ms` | `70.21 ms` | `7.68x` |
| `768`-dim `6L` (`seq64`, `F16Packed`) | `539.28 ms` | `65.85 ms` | `8.19x` |
| **`768`-dim `6L` (`seq64`, `F16Auto`)** | `539.28 ms` | **`59.38 ms`** | **`9.08x`** |
| `768`-dim `6L` (`seq64`, `I8Packed` `4x` compressed) | `539.28 ms` | `60.71 ms` | `8.88x` |
| Shared-KV FlashAttention (`seq512`, `768`-dim) | `109.71 ms` | `164.97 ms` | `0.67x` (CPU faster) |
| Utterance matrix cosine (`4096` x `384`) | `774.53 µs` | `1.30 ms` | `0.60x` (CPU faster) |
| Router L1 exact cache hit | `314.41 ns` | n/a | n/a |
| Router L2 cosine lookup (`64` routes) | `12.62 µs` | n/a | n/a |
| Router coarse-to-fine `IVF` (`4,096` utterances, `k=64`, `nprobe=4`) | `110.20 µs` (vs `773.69 µs` flat) | n/a | `7.02x` |

### 2.6 How the Intel(R) Graphics Integrated GPU Performs

1. **DX12 beats Vulkan by ~34% on Intel(R) Graphics:** On integrated graphics, DX12 reaches **`170.8 vec/s`** (`187.43 ms` p50, **`7.71x`** vs CPU) at `batch=32` (`f16_packed`) and **`27.89 ms`** at `batch=1`, versus `127.5 vec/s` (`f16_hw`) and `43.77 ms` on Vulkan.
2. **Solid speedup over CPU on batched transformer workloads:** Despite sharing system RAM with the CPU, the iGPU delivers `5.35x–7.71x` speedup on `bge-small-en-v1.5` (`batch=32`) and **`9.08x`** on `768`-dim `6L` (`59.38 ms` vs `539.28 ms` CPU).
3. **Small/single-dispatch kernels favor CPU or discrete GPU:** Tiny `256x256` matmul (`4.34 ms` iGPU vs `1.28 ms` CPU), `4096 x 384` cosine scoring (`1.30 ms` iGPU vs `774.53 µs` CPU), and `seq512` tiled-KV attention (`164.97 ms` iGPU vs `109.71 ms` CPU) are slower on the iGPU due to shared memory bandwidth and dispatch overhead.

---

## 3. NVIDIA GeForce MX450 (Historical Reference Baseline, Vulkan)

Measured end-to-end via `embedroute-server bench-matrix 10` on **`BAAI/bge-small-en-v1.5`** (`384`-dim) and **`NVIDIA GeForce MX450` (Vulkan)**:

| Precision | Batch | p50 (ms) | p95 (ms) | Throughput (vec/s) | vs CPU | Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_f32` | `32` | `1841.52` | `1861.54` | `17.4` | `1.00x` | `1.00000` |
| `f32` | `32` | `96.13` | `96.38` | `333.5` | `19.16x` | `1.00000` |
| `f16_packed` | `32` | `95.23` | `96.68` | `335.6` | `19.34x` | `1.00000` |
| **`f16_hw`** | **`32`** | **`81.86`** | **`82.65`** | **`390.5`** | **`22.50x`** | **`1.00000`** |
| `i8_packed` (`4x`) | `32` | `93.80` | `94.41` | `341.6` | `19.63x` | `0.99985` |
| `i4_packed` (`8x`) | `32` | `97.67` | `98.33` | `328.0` | `18.86x` | `0.98096` |

Kernel-level microbenchmarks (`cargo bench -p embedroute-benches --bench kernels`) on **`NVIDIA GeForce MX450` (Vulkan)**:

| Workload | CPU golden | `wgpu` GPU | Speedup |
| --- | --- | --- | --- |
| `384`-dim `6L` (`seq64`, `F32`) | `89.52 ms` | `8.46 ms` | `10.6x` |
| `384`-dim `6L` (`seq64`, `F16Packed`) | `89.52 ms` | `8.65 ms` | `10.3x` |
| `384`-dim `6L` (`seq64`, `F16Auto`) | `89.52 ms` | `8.71 ms` | `10.3x` |
| `384`-dim `6L` batched (`batch=8`, `seq64`, `F16Packed`) | `714.10 ms` | `33.55 ms` (`4.19 ms/item`) | `21.3x` |
| `768`-dim `6L` (`seq64`, `F32`) | `556.57 ms` | `18.38 ms` | `30.3x` |
| `768`-dim `6L` (`seq64`, `F16Packed`) | `556.57 ms` | `18.20 ms` | `30.6x` |
| `768`-dim `6L` (`seq64`, `F16Auto`) | `556.57 ms` | `17.96 ms` | `31.0x` |
| **`768`-dim `6L` (`seq64`, `I8Packed` `4x` compressed)** | `556.57 ms` | **`17.53 ms`** | **`31.8x`** |
| **`384`-dim `6L` real `bge-small-en-v1.5` (`i4_packed` `8x` compressed)** | `cos = 0.9826` vs CPU | **`17.95 ms` (`p50`) / `65.6 vec/s`** | `100%` route accuracy |
| Shared-KV FlashAttention (`seq512`, `768`-dim) | `159.12 ms` | `36.86 ms` | `4.32x` |
| Utterance matrix cosine (`4096` x `384`) | `1.16 ms` | `1.02 ms` | `1.14x` |
| Router L1 exact cache hit | `200.58 ns` | n/a | n/a |
| Router L2 cosine lookup (`64` routes) | `17.88 µs` | n/a | n/a |
| Router coarse-to-fine `IVF` (`4,096` utterances, `k=64`, `nprobe=4`) | `169.04 µs` (vs `1.15 ms` flat) | n/a | `6.82x` |

---

## 3.5 BEIR SciFact Retrieval Capture (`100` docs, `25` queries, `--seed 0`)

Measured on `v6.0.0` (`3333eb1`, `NVIDIA GeForce MX450`, Vulkan, `supports_shader_f16=true`, `pipeline_cache_status="hit"`) with `BAAI/bge-small-en-v1.5` (`384`-dim) using the official BEIR `scifact.zip` dataset converted via:

```powershell
python examples/convert_beir_corpus.py --format beir --input scifact --output scifact_100x25.json --max-docs 100 --max-queries 25 --seed 0
# wrote 100 docs, 25 queries, avg_relevant=1.04, skipped_orphan_qrels=0
embedroute-server bench-retrieval scifact_100x25.json 1 --rerank none
```

| Backend | Precision | Mode | Rerank | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | dR@1 | dNDCG@10 | dMRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | cpu_f32 | dense | none | 0.860 | 0.920 | 0.920 | 0.900 | 0.897 | n/a | n/a | n/a | 79.30 | 122.43 | 12.2 | 126.69 | 150.0 |
| cpu | cpu_f32 | ivf(c=4,p=2) | none | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | n/a | n/a | n/a | 78.96 | 124.47 | 11.6 | 126.69 | 156.8 |
| cpu | cpu_f32 | hybrid(a=0.35) | none | 0.820 | 0.960 | 1.000 | 0.923 | 0.898 | n/a | n/a | n/a | 77.56 | 115.71 | 12.4 | 126.69 | 150.0 |
| gpu | f32 | dense | none | 0.860 | 0.920 | 0.920 | 0.900 | 0.897 | n/a | n/a | n/a | 16.56 | 19.57 | 59.6 | 126.46 | 150.0 |
| gpu | f32 | ivf(c=4,p=2) | none | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | n/a | n/a | n/a | 16.23 | 17.81 | 60.8 | 126.46 | 156.8 |
| gpu | f32 | hybrid(a=0.35) | none | 0.820 | 0.960 | 1.000 | 0.923 | 0.898 | n/a | n/a | n/a | 16.85 | 18.78 | 58.7 | 126.46 | 150.0 |
| gpu | f16_packed | dense | none | 0.860 | 0.920 | 0.920 | 0.900 | 0.897 | n/a | n/a | n/a | 16.35 | 17.97 | 60.6 | 85.96 | 150.0 |
| gpu | f16_packed | ivf(c=4,p=2) | none | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | n/a | n/a | n/a | 15.99 | 18.20 | 61.5 | 85.96 | 156.8 |
| gpu | f16_packed | hybrid(a=0.35) | none | 0.820 | 0.960 | 1.000 | 0.923 | 0.898 | n/a | n/a | n/a | 16.17 | 18.01 | 60.9 | 85.96 | 150.0 |
| gpu | f16_hw | dense | none | 0.860 | 0.920 | 0.920 | 0.900 | 0.897 | n/a | n/a | n/a | 15.85 | 16.94 | 62.5 | 85.96 | 150.0 |
| gpu | f16_hw | ivf(c=4,p=2) | none | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | n/a | n/a | n/a | 15.84 | 17.04 | 62.8 | 85.96 | 156.8 |
| gpu | f16_hw | hybrid(a=0.35) | none | 0.820 | 0.960 | 1.000 | 0.923 | 0.898 | n/a | n/a | n/a | 16.16 | 17.69 | 61.9 | 85.96 | 150.0 |
| gpu | i8_packed | dense | none | 0.860 | 0.920 | 0.920 | 0.900 | 0.898 | n/a | n/a | n/a | 14.98 | 17.19 | 66.5 | 65.71 | 150.0 |
| gpu | i8_packed | ivf(c=4,p=2) | none | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | n/a | n/a | n/a | 15.08 | 16.70 | 66.0 | 65.71 | 156.8 |
| gpu | i8_packed | hybrid(a=0.35) | none | 0.820 | 0.960 | 1.000 | 0.923 | 0.898 | n/a | n/a | n/a | 14.82 | 16.36 | 66.6 | 65.71 | 150.0 |
| gpu | i4_packed | dense | none | 0.860 | 0.920 | 0.920 | 0.905 | 0.903 | n/a | n/a | n/a | 15.68 | 16.96 | 63.3 | 55.59 | 150.0 |
| gpu | i4_packed | ivf(c=4,p=2) | none | 0.860 | 0.920 | 0.920 | 0.905 | 0.904 | n/a | n/a | n/a | 15.39 | 18.31 | 63.6 | 55.59 | 156.8 |
| gpu | i4_packed | hybrid(a=0.35) | none | 0.820 | 0.960 | 0.960 | 0.905 | 0.890 | n/a | n/a | n/a | 15.56 | 17.62 | 63.6 | 55.59 | 150.0 |

Observations:
- `i8_packed` (`65.71 MB` weights vs `126.46 MB` `f32`) delivers identical `Recall@10` / `NDCG@10` to `f32` and CPU reference across all three modes while reaching the lowest p50 latency (`14.82 ms`, `66.6 q/s`, ~5.3x faster than CPU `f32`).
- `hybrid(a=0.35)` lifts `Recall@10` from `0.920` to `1.000` and `NDCG@10` from `0.900` to `0.923` across `f32`, `f16_packed`, `f16_hw`, and `i8_packed`.
- `i4_packed` (`55.59 MB`) keeps `dense` `NDCG@10` at `0.905` and dips slightly on `hybrid` (`Recall@10` `0.960` vs `1.000`, `NDCG@10` `0.905` vs `0.923`).
- Windows process RSS (`process_rss_bytes`) was measured at `155,447,296` bytes (~148 MiB) on `cpu_f32` dense.

Note: `--rerank maxsim` originally exceeded `300s` due to uncached per-query document-token encoding; adding `CachedMaxSimReranker` and `--skip-cpu` reduced the full 15-row GPU sweep below to `67s` on the same host.

### 3.6 BEIR SciFact with `MaxSim@10` Reranking (`--skip-cpu`, cached token states)

```powershell
embedroute-server bench-retrieval scifact_100x25.json 1 --rerank maxsim --rerank-top-k 10 --skip-cpu
```

| Backend | Precision | Mode | Rerank | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | dR@1 | dNDCG@10 | dMRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpu | f32 | dense | maxsim@10 | 0.900 | 0.920 | 0.920 | 0.920 | 0.924 | +0.040 | +0.020 | +0.027 | 100.17 | 239.58 | 8.8 | 126.46 | 150.0 |
| gpu | f32 | ivf(c=4,p=2) | maxsim@10 | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | +0.000 | +0.000 | +0.000 | 33.58 | 45.52 | 29.0 | 126.46 | 156.8 |
| gpu | f32 | hybrid(a=0.35) | maxsim@10 | 0.900 | 0.960 | 1.000 | 0.948 | 0.932 | +0.080 | +0.024 | +0.034 | 40.74 | 84.26 | 21.0 | 126.46 | 150.0 |
| gpu | f16_packed | dense | maxsim@10 | 0.900 | 0.920 | 0.920 | 0.920 | 0.924 | +0.040 | +0.020 | +0.027 | 98.52 | 246.15 | 8.8 | 85.96 | 150.0 |
| gpu | f16_packed | ivf(c=4,p=2) | maxsim@10 | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | +0.000 | +0.000 | +0.000 | 34.06 | 44.50 | 28.3 | 85.96 | 156.8 |
| gpu | f16_packed | hybrid(a=0.35) | maxsim@10 | 0.900 | 0.960 | 1.000 | 0.948 | 0.932 | +0.080 | +0.024 | +0.034 | 38.22 | 88.89 | 22.1 | 85.96 | 150.0 |
| gpu | f16_hw | dense | maxsim@10 | 0.900 | 0.920 | 0.920 | 0.920 | 0.924 | +0.040 | +0.020 | +0.027 | 81.73 | 187.40 | 10.5 | 85.96 | 150.0 |
| gpu | f16_hw | ivf(c=4,p=2) | maxsim@10 | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | +0.000 | +0.000 | +0.000 | 33.25 | 40.12 | 29.0 | 85.96 | 156.8 |
| gpu | f16_hw | hybrid(a=0.35) | maxsim@10 | 0.900 | 0.960 | 1.000 | 0.948 | 0.932 | +0.080 | +0.024 | +0.034 | 43.35 | 67.52 | 22.8 | 85.96 | 150.0 |
| gpu | i8_packed | dense | maxsim@10 | 0.900 | 0.920 | 0.920 | 0.920 | 0.924 | +0.040 | +0.020 | +0.027 | 96.20 | 244.72 | 8.6 | 65.71 | 150.0 |
| gpu | i8_packed | ivf(c=4,p=2) | maxsim@10 | 0.860 | 0.880 | 0.880 | 0.880 | 0.885 | +0.000 | +0.000 | +0.000 | 33.40 | 37.04 | 30.3 | 65.71 | 156.8 |
| gpu | i8_packed | hybrid(a=0.35) | maxsim@10 | 0.900 | 0.960 | 1.000 | 0.948 | 0.932 | +0.080 | +0.024 | +0.034 | 38.00 | 88.96 | 22.5 | 65.71 | 150.0 |
| gpu | i4_packed | dense | maxsim@10 | 0.900 | 0.920 | 0.920 | 0.920 | 0.923 | +0.040 | +0.015 | +0.020 | 96.90 | 244.06 | 8.3 | 55.59 | 150.0 |
| gpu | i4_packed | ivf(c=4,p=2) | maxsim@10 | 0.900 | 0.920 | 0.920 | 0.920 | 0.924 | +0.040 | +0.015 | +0.020 | 33.58 | 41.83 | 28.9 | 55.59 | 156.8 |
| gpu | i4_packed | hybrid(a=0.35) | maxsim@10 | 0.900 | 0.920 | 0.960 | 0.933 | 0.929 | +0.080 | +0.028 | +0.039 | 35.03 | 63.59 | 25.6 | 55.59 | 150.0 |

Note on stage1 vs stage2 latency: `dense` runs first in each precision sweep and pays the one-time `CachedMaxSimReranker` encoding for candidate documents (`~82–100 ms` p50); `ivf` and `hybrid` reuse cached token vectors (`~33–43 ms` p50). `peak_vram_estimate_bytes` for `f32` was `321,644,948` bytes (`132,605,952` weights + `189,038,996` scratch).

### 3.7 BEIR SciFact `500×50` Quantization Parity (`MX450`, `Dx12`)

Captured via `examples/convert_beir_corpus.py --format beir` on `scifact_500x50.json` (`500` docs, `50` test queries, `iters=1`, `--skip-cpu`) on `NVIDIA GeForce MX450 (Dx12)` (`supports_shader_f16=false`, so `f16_hw` cleanly resolves to `f16_packed`).

```powershell
$env:WGPU_BACKEND = "dx12"
embedroute-server bench-retrieval scifact_500x50.json 1 --skip-cpu
```

| Backend | Precision | Mode | Rerank | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpu | f32 | dense | none | 0.800 | 0.860 | 0.870 | 0.843 | 0.839 | 16.64 | 31.37 | 48.6 | 126.46 | 750.0 |
| gpu | f32 | ivf(c=4,p=2) | none | 0.800 | 0.860 | 0.890 | 0.849 | 0.840 | 29.29 | 32.66 | 39.5 | 126.46 | 759.9 |
| gpu | f32 | hybrid(a=0.35) | none | 0.740 | 0.910 | 0.950 | 0.852 | 0.823 | 30.62 | 32.44 | 35.3 | 126.46 | 750.0 |
| gpu | f16_packed | dense | none | 0.800 | 0.860 | 0.870 | 0.843 | 0.839 | 16.61 | 30.96 | 47.9 | 85.96 | 750.0 |
| gpu | f16_packed | ivf(c=4,p=2) | none | 0.800 | 0.860 | 0.890 | 0.849 | 0.840 | 17.04 | 31.66 | 45.3 | 85.96 | 759.9 |
| gpu | f16_packed | hybrid(a=0.35) | none | 0.740 | 0.910 | 0.950 | 0.852 | 0.823 | 17.86 | 31.79 | 43.2 | 85.96 | 750.0 |
| gpu | i8_packed | dense | none | 0.800 | 0.860 | 0.890 | 0.850 | 0.841 | 28.47 | 32.53 | 41.2 | 65.71 | 750.0 |
| gpu | i8_packed | ivf(c=4,p=2) | none | 0.780 | 0.840 | 0.870 | 0.831 | 0.823 | 28.37 | 32.87 | 42.6 | 65.71 | 759.9 |
| gpu | i8_packed | hybrid(a=0.35) | none | 0.740 | 0.910 | 0.950 | 0.852 | 0.823 | 30.07 | 33.26 | 36.5 | 65.71 | 750.0 |
| gpu | i4_packed | dense | none | 0.760 | 0.880 | 0.890 | 0.841 | 0.827 | 30.16 | 33.23 | 36.6 | 55.59 | 750.0 |
| gpu | i4_packed | ivf(c=4,p=2) | none | 0.760 | 0.880 | 0.890 | 0.843 | 0.831 | 16.46 | 32.09 | 46.5 | 55.59 | 759.9 |
| gpu | i4_packed | hybrid(a=0.35) | none | 0.740 | 0.910 | 0.950 | 0.859 | 0.834 | 30.84 | 33.49 | 33.7 | 55.59 | 750.0 |

Note on full `5,183`-doc SciFact: on `22452cc`, `run_retrieval_benchmark` re-embedded documents per mode (`dense`/`ivf`/`hybrid`) and hit a Windows TDR on `i8`. After sharing `doc_matrix` across modes (`0b81f7d`), the full `5,183 × 300` sweep completed cleanly across all 5 precisions in `23m05s` (Section 3.8 below).

### 3.8 Full BEIR SciFact (`5,183 × 300`, `MX450`, `Vulkan`, shared `doc_matrix`)

Captured on `main` @ `0b81f7d` (`NVIDIA GeForce MX450 (Vulkan)`, `supports_shader_f16=true`, `BAAI/bge-small-en-v1.5`, `max_seq_len=128`, `iters=1`, `--skip-cpu`, `--precisions f32,f16_hw,i8,i4,q4_k`). Sharing the normalized `doc_matrix` across `dense`, `ivf`, and `hybrid` cut `f32`/`f16_hw` runtime from `~7m17s`/`6m41s` down to `3m00s`/`2m32s` and eliminated the TDR.

```powershell
$env:WGPU_BACKEND = "vulkan"
$env:EMBEDROUTE_ADAPTER = "1"
embedroute-server bench-retrieval scifact_full.json 1 --skip-cpu --precisions f32,f16_hw,i8,i4,q4_k
```

| Backend | Precision | Mode | Rerank | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpu | f32 | dense | none | 0.530 | 0.727 | 0.798 | 0.671 | 0.641 | 30.36 | 32.78 | 32.0 | 126.46 | 7774.5 |
| gpu | f32 | ivf(c=4,p=2) | none | 0.517 | 0.703 | 0.768 | 0.650 | 0.624 | 30.84 | 32.91 | 32.1 | 126.46 | 7821.0 |
| gpu | f32 | hybrid(a=0.35) | none | 0.597 | 0.788 | 0.843 | 0.730 | 0.703 | 40.94 | 51.74 | 24.0 | 126.46 | 7774.5 |
| gpu | f16_hw | dense | none | 0.530 | 0.727 | 0.798 | 0.671 | 0.641 | 30.52 | 32.80 | 32.1 | 85.96 | 7774.5 |
| gpu | f16_hw | ivf(c=4,p=2) | none | 0.517 | 0.706 | 0.772 | 0.652 | 0.626 | 30.69 | 32.63 | 32.1 | 85.96 | 7821.0 |
| gpu | f16_hw | hybrid(a=0.35) | none | 0.597 | 0.788 | 0.843 | 0.730 | 0.703 | 31.56 | 40.17 | 30.6 | 85.96 | 7774.5 |
| gpu | i8_packed | dense | none | 0.524 | 0.727 | 0.795 | 0.667 | 0.637 | 30.28 | 33.43 | 32.0 | 65.71 | 7774.5 |
| gpu | i8_packed | ivf(c=4,p=2) | none | 0.517 | 0.703 | 0.768 | 0.651 | 0.625 | 30.58 | 33.55 | 31.9 | 65.71 | 7821.0 |
| gpu | i8_packed | hybrid(a=0.35) | none | 0.598 | 0.788 | 0.840 | 0.729 | 0.704 | 37.37 | 50.67 | 25.8 | 65.71 | 7774.5 |
| gpu | i4_packed | dense | none | 0.530 | 0.750 | 0.801 | 0.675 | 0.647 | **18.46** | **20.39** | **52.6** | **55.59** | 7774.5 |
| gpu | i4_packed | ivf(c=4,p=2) | none | 0.523 | 0.730 | 0.776 | 0.660 | 0.634 | **17.64** | **19.73** | **54.8** | **55.59** | 7821.0 |
| gpu | i4_packed | hybrid(a=0.35) | none | 0.598 | 0.788 | **0.858** | **0.735** | 0.704 | 22.71 | 28.42 | 42.8 | **55.59** | 7774.5 |
| gpu | q4_k | dense | none | 0.537 | 0.734 | 0.782 | 0.672 | 0.649 | 30.08 | 39.91 | 31.6 | 59.38 | 7774.5 |
| gpu | q4_k | ivf(c=4,p=2) | none | 0.540 | 0.722 | 0.772 | 0.669 | 0.647 | 30.30 | 39.98 | 32.0 | 59.38 | 7821.0 |
| gpu | q4_k | hybrid(a=0.35) | none | 0.598 | 0.785 | 0.846 | 0.733 | **0.706** | 36.59 | 53.33 | 25.8 | 59.38 | 7774.5 |

Key observation: `i4_packed` (`55.59 MB`, `2.27×` smaller than `f32`) matched or slightly beat `f32` quality (`hybrid NDCG@10 0.735` vs `0.730`, `R@10 0.858` vs `0.843`) while delivering the lowest latency (`18.46 ms` dense p50, `52.6 q/s`). Note on `q4_k` DX12 parity: an `FXC /O3` miscompilation in `matmul_bias_q4_k.wgsl` previously broke DX12 release builds (`0.451` on `bge-small`, `0.067` on `all-MiniLM-L6-v2`, `0.465` on `nomic`); rewriting scale/min unpacking with straight-line `u32` bit ops aligned DX12 bit-for-bit with Vulkan (`bge-small`: `0.985528` on NVIDIA Vulkan, NVIDIA DX12, and AMD DX12; `all-MiniLM-L6-v2`: `0.971583` on Vulkan and DX12). For `nomic-embed-text-v1.5` (`768`-dim), both `i4_packed` (`0.7802`) and `q4_k` (`0.7754`) lose accuracy due to 4-bit quantization sensitivity; `f16_hw` (`0.999998`) and `i8_packed` (`0.997691`) are recommended instead.

### 3.9 Full BEIR NFCorpus (`3,633 × 323`, `MX450`, `Vulkan`, straight-line `q4_k`)

Captured on `NVIDIA GeForce MX450 (Vulkan)` (`supports_shader_f16=true`, `BAAI/bge-small-en-v1.5`, `max_seq_len=128`, `iters=1`, `--skip-cpu`, `--precisions f32,f16_hw,i8,i4,q4_k`, `14m51s` total across all 5 precisions) using `BeIR/nfcorpus` (`3,633` documents, `323` test queries).

```powershell
$env:WGPU_BACKEND = "vulkan"
$env:EMBEDROUTE_ADAPTER = "1"
embedroute-server bench-retrieval nfcorpus_full.json 1 --skip-cpu --precisions f32,f16_hw,i8,i4,q4_k
```

| Backend | Precision | Mode | Rerank | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR | p50 (ms) | p95 (ms) | q/s | Weights (MB) | Index (KB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpu | f32 | dense | none | 0.055 | 0.115 | 0.157 | 0.329 | 0.531 | 17.46 | 19.58 | 55.0 | 126.46 | 5449.5 |
| gpu | f32 | ivf(c=4,p=2) | none | 0.045 | 0.099 | 0.137 | 0.298 | 0.502 | 17.10 | 18.66 | 57.3 | 126.46 | 5483.9 |
| gpu | f32 | hybrid(a=0.35) | none | 0.065 | 0.136 | 0.171 | 0.352 | 0.566 | 19.06 | 42.28 | 44.7 | 126.46 | 5449.5 |
| gpu | f16_hw | dense | none | 0.055 | 0.115 | 0.157 | 0.329 | 0.531 | 17.09 | 18.67 | 57.3 | 85.96 | 5449.5 |
| gpu | f16_hw | ivf(c=4,p=2) | none | 0.045 | 0.100 | 0.136 | 0.296 | 0.502 | 16.62 | 18.12 | **59.0** | 85.96 | 5483.9 |
| gpu | f16_hw | hybrid(a=0.35) | none | 0.065 | 0.136 | 0.171 | 0.352 | 0.566 | 30.64 | 33.95 | 32.1 | 85.96 | 5449.5 |
| gpu | i8_packed | dense | none | 0.055 | 0.117 | 0.157 | 0.328 | 0.530 | 30.93 | 32.43 | 32.6 | 65.71 | 5449.5 |
| gpu | i8_packed | ivf(c=4,p=2) | none | 0.045 | 0.100 | 0.138 | 0.297 | 0.502 | 30.97 | 32.86 | 31.9 | 65.71 | 5483.9 |
| gpu | i8_packed | hybrid(a=0.35) | none | 0.065 | 0.136 | 0.170 | 0.351 | 0.565 | 31.07 | 34.27 | 31.3 | 65.71 | 5449.5 |
| gpu | i4_packed | dense | none | **0.057** | **0.120** | 0.157 | **0.332** | **0.539** | 30.78 | 32.27 | 32.4 | **55.59** | 5449.5 |
| gpu | i4_packed | ivf(c=4,p=2) | none | 0.048 | 0.106 | 0.136 | 0.300 | 0.508 | 30.92 | 32.49 | 32.1 | **55.59** | 5483.9 |
| gpu | i4_packed | hybrid(a=0.35) | none | **0.065** | **0.139** | **0.173** | **0.358** | **0.575** | 30.98 | 33.72 | 32.1 | **55.59** | 5449.5 |
| gpu | q4_k | dense | none | 0.056 | 0.117 | 0.153 | 0.327 | 0.532 | **15.89** | 31.14 | 52.1 | 59.38 | 5449.5 |
| gpu | q4_k | ivf(c=4,p=2) | none | 0.047 | 0.102 | 0.132 | 0.296 | 0.511 | 16.85 | 32.52 | 46.3 | 59.38 | 5483.9 |
| gpu | q4_k | hybrid(a=0.35) | none | 0.065 | 0.136 | 0.170 | 0.352 | 0.566 | 25.85 | 34.90 | 41.7 | 59.38 | 5449.5 |

## 4. Head-to-Head External Backend Comparison (Google Colab Tesla T4)

Captured via [`examples/benchmarks/colab_t4_vs_backends.ipynb`](examples/benchmarks/colab_t4_vs_backends.ipynb) on a single free Google Colab T4 GPU running the exact same checkpoint (`BAAI/bge-small-en-v1.5`) and HTTP workload (`examples/bench_vs_backends.py --batch-size 8 --requests 120 --concurrency 8`) sequentially with VRAM freed between backends.

| Metadata | Value |
| --- | --- |
| **GPU Adapter** | `NVIDIA Tesla T4` (`15,360 MiB`, `DiscreteGpu`, `supports_shader_f16=true`, `supports_pipeline_cache=true`) |
| **Driver / Vulkan** | NVIDIA driver `580.82.07`, CUDA `13.0`, Vulkan API `1.4.312` (`libnvidia-gl-580` + `/usr/share/vulkan/icd.d/nvidia_icd.json`) |
| **Commit SHA** | `3193d75` (`embedroute-server` release binary, `pipeline_cache_status="disabled"`) |
| **Workload** | `POST /v1/embeddings`, `model=BAAI/bge-small-en-v1.5`, `batch_size=8`, `requests=120`, `concurrency=8` |

| Backend | Runtime / Precision | Cold start (s) | OK | Err | req/s | vec/s | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `embedroute-f16_hw` | Vulkan `f16_hw` (zero CUDA) | **1.05** | 120 | 0 | **149.9** | **1,199.2** | **46.66** | **77.27** | **87.19** |
| `embedroute-i8` | Vulkan `i8_packed` (zero CUDA) | **1.04** | 120 | 0 | 133.4 | 1,067.0 | 53.73 | 80.07 | 115.59 |
| `embedroute-f32` | Vulkan `f32` (zero CUDA) | **1.04** | 120 | 0 | 126.9 | 1,015.6 | 55.98 | 91.61 | 105.49 |
| `embedroute-i4` | Vulkan `i4_packed` (zero CUDA) | **1.04** | 120 | 0 | 126.5 | 1,011.6 | 55.99 | 102.90 | 138.90 |
| `vllm-embed` | CUDA (`--runner pooling --dtype float16`) | 89.62 | 120 | 0 | 107.7 | 861.6 | 71.63 | 99.01 | 105.45 |
| `infinity` | CUDA/PyTorch (`v2 --url-prefix /v1`) | 15.22 (34.05 uncached) | 120 | 0 | 57.7 | 461.9 | 128.14 | 176.31 | 193.55 |

Key takeaways and caveats:

- **`embedroute-f16_hw` vs. `vllm-embed`:** `+39.2%` throughput (`1,199.2` vs `861.6 vec/s`), `34.9%` lower p50 (`46.66` vs `71.63 ms`), `17.3%` lower p99 (`87.19` vs `105.45 ms`), and `85x` faster cold start (`1.05s` vs `89.62s`).
- **`embedroute-f16_hw` vs. `infinity`:** `2.60x` throughput (`1,199.2` vs `461.9 vec/s`), `2.75x` lower p50 (`46.66` vs `128.14 ms`), `2.22x` lower p99 (`87.19` vs `193.55 ms`), and `14.5x`–`32x` faster cold start (`1.05s` vs `15.22s` cached / `34.05s` first-launch).
- **`q4_k` caveat on `384`-dim models (fixed after `3193d75`):** In the `3193d75` T4 run above, `embedroute-q4_k` returned `120 OK / 0 Err` at `1.1 req/s` (`9.0 vec/s`, `p50 7,167.42 ms`) because it silently fell back to `"adapter":"cpu-golden","backend":"cpu","precision":"f32"` when `Q4K` rejected `384 % 256 != 0`. On `main` (post-`22452cc`), GPU fallback emits `tracing::warn!`, `pack_q4_k_matrix_row_major` + `matmul_bias_q4_k.wgsl` zero-pad non-`256` inner dimensions (verified live on `MX450 Vulkan` `bge-small-en-v1.5`: `cosine_similarity=0.9855`, `max_abs_diff=0.0264`, vs. `i4_packed` `0.9826` / `0.0310`), and `PipelineCache` defaults to a per-user cache directory (`miss` -> `hit`, `97,599` bytes persisted).
- **Colab host notes:** Colab's built-in `node` process binds port `8080` (so EmbedRoute uses `18080`/`18051` in the updated notebook), and `infinity_emb v2` requires `--url-prefix /v1` to serve `/v1/embeddings` instead of returning `404`.
- **Hugging Face TEI:** `pending capture` (requires a Docker GPU host; Colab has no Docker daemon).

### 4.2 Larger Model & Long-Sequence Sweep (`BAAI/bge-base-en-v1.5`, `768`-dim, Colab Tesla T4)

Captured on `main` @ `0b81f7d` (same Tesla T4 GPU, driver `580.82.07`, CUDA `13.0`, Vulkan API `1.4.312`, `vllm==0.36.0`, `infinity-emb` v2) with **`EMBEDROUTE_MAX_SEQ_LEN=512`** for apples-to-apples sequence length across all three backends (`BATCH_SIZE=8`, `REQUESTS=120`, `CONCURRENCY=8`, all runs `120 OK / 0 Err`). Note: `/healthz` printed the default `EMBEDROUTE_MODEL_NAME` (`bge-small-en-v1.5`) while loading `/content/EmbedRoute/models/bge-base-en-v1.5` (`hidden_size: 768`, `num_hidden_layers: 12`, `418 MB`).

#### Short prompts (`--prompt-repeat 1`)

| Backend | Cold start (s) | OK | Err | req/s | vec/s | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `embedroute-f16_hw` (Vulkan) | **3.67** | 120 | 0 | 54.1 | 433.2 | 143.72 | 176.42 | 185.65 |
| `embedroute-i8` (Vulkan) | **3.13** | 120 | 0 | 42.9 | 343.4 | 184.37 | 191.67 | 202.82 |
| `embedroute-f32` (Vulkan) | **2.57** | 120 | 0 | 40.5 | 324.4 | 194.01 | 199.11 | 234.13 |
| `embedroute-i4` (Vulkan) | **2.56** | 120 | 0 | 41.1 | 328.9 | 192.10 | 195.56 | 232.08 |
| `embedroute-q4_k` (Vulkan) | **4.18** | 120 | 0 | 9.1 | 73.0 | 875.12 | 888.82 | 892.54 |
| `infinity` (CUDA/PyTorch) | 39.64 | 120 | 0 | 52.5 | 419.8 | 136.42 | 188.84 | 200.72 |
| `vllm-embed` (CUDA) | 92.08 | 120 | 0 | **71.1** | **569.1** | **109.77** | **150.70** | **157.40** |

#### Long prompts (`--prompt-repeat 20`, ~256–320 tokens)

| Backend | Cold start (s) | OK | Err | req/s | vec/s | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `embedroute-f16_hw` (Vulkan) | **3.67** | 120 | 0 | 1.8 | 14.5 | 4,370.00 | 4,654.79 | 4,683.44 |
| `embedroute-i8` (Vulkan) | **3.13** | 120 | 0 | 1.3 | 10.3 | 6,202.78 | 6,389.20 | 6,395.12 |
| `embedroute-f32` (Vulkan) | **2.57** | 120 | 0 | 1.3 | 10.0 | 6,364.78 | 6,531.37 | 6,539.08 |
| `embedroute-i4` (Vulkan) | **2.56** | 120 | 0 | 1.3 | 10.1 | 6,329.43 | 6,426.94 | 6,431.50 |
| `embedroute-q4_k` (Vulkan) | **4.18** | 120 | 0 | 0.4 | 3.4 | 18,994.18 | 19,110.11 | 19,335.03 |
| `infinity` (CUDA/PyTorch) | 39.64 | 120 | 0 | **5.0** | **39.9** | **1,603.04** | **1,641.25** | **1,648.26** |
| `vllm-embed` (CUDA) | 92.08 | 120 | 0 | 3.3 | 26.7 | 2,459.22 | 2,498.10 | 2,513.82 |

Honest takeaways from the `768`-dim sweep:

- **Cold start stays `10.8×–36×` faster:** `embedroute-f16_hw` starts in `3.67s` (`i4` in `2.56s`) vs `39.64s` for Infinity and `92.08s` for vLLM.
- **Short-prompt regime (`bge-base`, `--prompt-repeat 1`):** `embedroute-f16_hw` (`433.2 vec/s`) still edges out Infinity (`419.8 vec/s`, lower p95/p99), while CUDA vLLM leads by `~31%` (`569.1 vec/s`).
- **Compute-bound long-prompt regime (`bge-base`, `--prompt-repeat 20`):** On `0b81f7d`, Infinity (`39.9 vec/s`) and vLLM (`26.7 vec/s`) were `2.75×` and `1.84×` faster than `embedroute-f16_hw` (`14.5 vec/s`). Re-running on `68b5b21` (`v7.2.0`, §4.3) with `attention_fa2_d64.wgsl` + `BM=4, BN=64` `matmul_bias_q4_k.wgsl` lifted `f16_hw` long-prompt throughput by **`+44.1%` (`20.9 vec/s`)** and `q4_k` by **`2.97×` short / `2.21×` long** (`216.7` / `7.5 vec/s`).

### 4.3 Follow-Up Tesla T4 Capture: `FA2 d64` & `BM=4` `Q4_K` (`main` @ `68b5b21`, `v7.2.0`)

Re-captured on a fresh Google Colab `Tesla T4` (`15,360 MiB`, driver `580.82.07`, CUDA `13.0`, Vulkan API `1.4.312`) using the exact same `§4.2` config (`models/bge-base-en-v1.5`, `hidden_size: 768`, `num_hidden_layers: 12`, `EMBEDROUTE_MAX_SEQ_LEN=512`, `BATCH_SIZE=8`, `REQUESTS=120`, `CONCURRENCY=8`, all runs `120 OK / 0 Err`, zero warnings or CPU fallbacks). `embedroute-i8` served as an unchanged control (`342.5`/`10.3 vec/s` vs `343.4`/`10.3 vec/s` in `§4.2`, confirming apples-to-apples parity across sessions).

#### Short prompts (`--prompt-repeat 1`)

| Backend | Cold start (s) | OK | Err | req/s | vec/s | p50 (ms) | p95 (ms) | p99 (ms) | vs `§4.2` (`0b81f7d`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `embedroute-f16_hw` (Vulkan, `FA2 d64`) | **3.10** | 120 | 0 | **54.1** | **432.8** | **142.40** | **161.04** | **180.23** | parity (`-5.4 ms` p99, `-0.57 s` cold) |
| `embedroute-i8` (Vulkan, control) | **2.57** | 120 | 0 | 42.8 | 342.5 | 183.41 | 187.56 | 227.77 | parity (`343.4` in `§4.2`) |
| `embedroute-q4_k` (Vulkan, `BM=4, BN=64`) | **3.59** | 120 | 0 | 27.1 | **216.7** | **292.28** | **299.81** | **321.88** | **`2.97×`** (`73.0` → `216.7 vec/s`) |

#### Long prompts (`--prompt-repeat 20`, ~256–320 tokens)

| Backend | Cold start (s) | OK | Err | req/s | vec/s | p50 (ms) | p95 (ms) | p99 (ms) | vs `§4.2` (`0b81f7d`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `embedroute-f16_hw` (Vulkan, `FA2 d64`) | **3.10** | 120 | 0 | **2.6** | **20.9** | **3,057.17** | **3,133.93** | **3,148.85** | **`1.44×`** (`14.5` → `20.9 vec/s`, `-1,313 ms` p50) |
| `embedroute-i8` (Vulkan, control) | **2.57** | 120 | 0 | 1.3 | 10.3 | 6,189.17 | 6,326.14 | 6,337.39 | exact control (`10.3` in `§4.2`) |
| `embedroute-q4_k` (Vulkan, `BM=4, BN=64`) | **3.59** | 120 | 0 | 0.9 | **7.5** | **8,580.97** | **8,745.24** | **8,749.14** | **`2.21×`** (`3.4` → `7.5 vec/s`) |

Compared against the `§4.2` same-T4 CUDA baselines: `embedroute-f16_hw` narrows the long-prompt gap to **`1.28×` vs `vllm-embed`** (`20.9` vs `26.7 vec/s`, **`29.7×` faster cold start**) and **`1.91×` vs `infinity`** (`20.9` vs `39.9 vec/s`, **`12.8×` faster cold start** while beating Infinity on short prompts `432.8` vs `419.8 vec/s`).

### 4.4 FlashAttention-2 `d32`/`d64` Long-Prompt Optimization (`MX450 Vulkan`, `v7.2.0`)

Profiling `bge-small-en-v1.5` (`bs=8, seq=512`, `m=4096`, `12` layers) on `NVIDIA GeForce MX450 (Vulkan)` isolated `attention_hw_f16_varlen.wgsl` at `869.88 ms` (`64.4%` of total) vs `271.07 ms` for `matmul_bias_hw_f16.wgsl` (`4×HH + HI + IH`). Adding `16×32` FlashAttention-2 WGSL kernels (`attention_fa2_d64.wgsl` & `attention_fa2_d32.wgsl`, `16×` K/V reuse, register `vec4<f32>`/`vec2<f32>` output accumulators, 4-barrier row reductions):

- **Isolated 12-layer attention (`bs=8, seq=512`, `head_dim=64`, MX450 Vulkan):**
  - `attention_varlen.wgsl` (`f32`): `1,471.43 ms`
  - `attention_hw_f16_varlen.wgsl` (`v7.1.0`): `869.88 ms`
  - **`attention_fa2_d64.wgsl`:** **`256.34 ms`** (**`3.39×`** faster than `f16_hw`, **`5.74×`** faster than `f32`, `max_abs_diff = 0.000006`)
- **End-to-end HTTP `/v1/embeddings` (`bge-small-en-v1.5`, `f16_hw`, `head_dim=32`, MX450 Vulkan):**

| Workload | `v7.1.0` p50 (vec/s) | `FA2 d32` p50 (vec/s) | Speedup |
| --- | ---: | ---: | ---: |
| `short_bs64` (`35` tok/seq, `bs=64`) | `248.4 ms` (`257.7`) | **`224.1 ms` (`285.6`)** | **`1.11×`** |
| `long260_bs16` (`464` tok/seq, `bs=16`) | `2,321.6 ms` (`6.9`) | **`1,087.8 ms` (`14.7`)** | **`2.13×`** |
| `long450_bs8` (`512` tok/seq, `bs=8`) | `1,377.3 ms` (`5.8`) | **`631.9 ms` (`12.7`)** | **`2.18×`** |

*(Parity improved vs CPU golden: `bge-small` `f16_hw` `cos = 0.9999993` / `max_abs_diff = 5.81e-4`; `nomic-embed-text-v1.5` `f16_hw` `cos = 0.9999980` / `max_abs_diff = 2.28e-4`.)*

### 4.5 Real `Qwen2.5-0.5B-Instruct` Parity on 2 GB `MX450` (Vulkan, `--release`)

`real_qwen2_gqa_causal_decode_matches_cpu_golden` now honors `EMBEDROUTE_PRECISION` (defaulting to `F32`, which OOMs at layer 10 on 2 GB VRAM). Measured on `NVIDIA GeForce MX450 (Vulkan)` against prompt `"The capital of France is"` (`151,936`-vocab logits, `24` GQA layers, `head_dim=64`, `FA2 d64` active for `f16_hw`):

| Precision | Logits `max_abs_diff` | Logits Cosine | CPU Top-1 | GPU Top-1 | 4-Token Greedy Match |
| --- | ---: | ---: | --- | --- | --- |
| `f16_packed` | **`0.000155`** | **`1.000000`** | `(271, 16.76)` | `(271, 16.76)` | Exact (`4/4`: `[271, 785, 6722, 315]`) |
| `f16_hw` (`FA2 d64`) | `0.128828` | **`0.999966`** | `(271, 16.76)` | `(271, 16.76)` | Exact (`4/4`: `[271, 785, 6722, 315]`) |
| `i8_packed` | `2.707313` | `0.981589` | `(271, 16.76)` | `(198, 16.55)` | `[198, 785, 6722, 315]` |
| `q4_k` | `7.504916` | `0.825346` | `(271, 16.76)` | `(198, 14.62)` | `[198, 785, 6722, 315]` |
| `i4_packed` | `10.081794` | `0.691539` | `(271, 16.76)` | `(198, 14.76)` | `[198, 785, 6722, 315]` |

*Quantization note:* Verified both `pack_q4_k_matrix_row_major` (`crates/core/src/gguf.rs`) and `pack_i4_matrix_row_major` (`crates/core/src/ops.rs`) match their CPU references cleanly with no packing bug. `q4_k` beats `i4_packed` (`0.825` vs `0.692` cosine) due to 32-element sub-blocks and `dmin` asymmetric offsets (vs symmetric `group_size=128`), while naive round-to-nearest 4-bit quantization across all 24 layers plus the tied `lm_head` amplifies logit outliers on 0.5B models.

### 4.6 Chunked-Prefill ITL Under Concurrent Load (`Qwen2.5-0.5B-Instruct`, `MX450` Vulkan, `--release`)

Measured with `examples/bench_chunked_prefill.py` (`4` concurrent `32`-token streaming decodes + `1` long `320`-word prompt overlapping mid-decode, `i8_packed`, `EMBEDROUTE_MAX_CONTEXT=1024`, `3` rounds, `372` ITL samples / `408` tokens / `0` errors per config):

| `EMBEDROUTE_PREFILL_CHUNK_TOKENS` | `itl_p50_ms` | `itl_p95_ms` | `itl_p99_ms` | `itl_max_ms` | `long_ttft_p50_ms` | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`128`** (chunked) | `150.62 ms` | `300.80 ms` | **`389.49 ms`** | **`394.85 ms`** | `300.97 ms` | `0` |
| `512` (single-shot) | `149.24 ms` | `301.72 ms` | `1,224.58 ms` | `1,228.18 ms` | `302.16 ms` | `0` |
| `4096` (unchunked) | `148.95 ms` | `301.81 ms` | `1,236.54 ms` | `1,238.27 ms` | `302.68 ms` | `0` |

Chunking at `128` tokens cuts `p99` ITL by **`3.18×`** (`1,236.54 → 389.49 ms`) and `max` ITL by **`3.14×`** (`1,238.27 → 394.85 ms`) with `~1.1%` median ITL delta. Caveat: rounds 2–3 reuse the same long prompt text and hit `PrefixCache` (driving `long_ttft_p50_ms` ~`301 ms`), while round 1 executes the full uncached prefill that causes the `1.2 s` tail spike when unchunked.

*Shader note:* `attention_fa2_d128.wgsl` (`38` total `naga`-validated WGSL shaders, `10,240 B` shared memory, `16×16` tiles, causal/bidirectional GQA) is also wired across `bert`, `nomic`, `modernbert`, `decoder`, and `pipeline` and verified on MX450 Vulkan (`max_abs_diff <= 2e-3`).

## 5. Pending Bare-Metal Vendor Captures

These slots are intentionally empty until bare-metal captures are run on external hardware. Follow the **Reproducible Capture Protocol** at the top of this file and replace `pending capture` cells with exact tool output.

### 5.1 AMD RDNA (Linux RADV, Vulkan) — `pending capture`

| Metadata | Value |
| --- | --- |
| **GPU Adapter** | `pending capture` |
| **Driver Version** | `pending capture` (Mesa RADV) |
| **Backend / `f16`** | `wgpu` **Vulkan** (`supports_shader_f16=pending capture`) |
| **OS / Kernel** | `pending capture` (Linux) |
| **RAM** | `pending capture` |
| **Commit SHA / Toolchain** | `pending capture` |
| **Model / Corpus** | `pending capture` |

### 5.2 AMD RDNA (Windows DirectX 12) — `pending capture`

| Metadata | Value |
| --- | --- |
| **GPU Adapter** | `pending capture` |
| **Driver Version** | `pending capture` (AMD Adrenalin) |
| **Backend / `f16`** | `wgpu` **DirectX 12 (`Dx12`)** (`supports_shader_f16=pending capture`) |
| **OS / Build** | `pending capture` (Windows) |
| **RAM** | `pending capture` |
| **Commit SHA / Toolchain** | `pending capture` |
| **Model / Corpus** | `pending capture` |

### 5.3 Apple M1–M4 (macOS, Metal) — `pending capture`

*Functional verification note:* GitHub Actions `test-macos-metal` (`macos-latest`, `aarch64-apple-darwin`, `WGPU_BACKEND=metal`, run `51616668887`) passes the full workspace test suite (`cargo test --workspace`). Bare-metal M1–M4 throughput/latency numbers remain pending external hardware capture in [Issue #2](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/issues/2).

| Metadata | Value |
| --- | --- |
| **GPU Adapter** | `pending capture` |
| **Driver Version** | `pending capture` (macOS / Metal) |
| **Backend / `f16`** | `wgpu` **Metal** (`supports_shader_f16=pending capture`) |
| **OS / Build** | `pending capture` (macOS `arm64`) |
| **RAM (Unified)** | `pending capture` |
| **Commit SHA / Toolchain** | `pending capture` |
| **Model / Corpus** | `pending capture` |
