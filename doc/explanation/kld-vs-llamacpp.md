# fifi and llama.cpp next-token divergence

This report compares next-token probability distributions between `fifi` and `llama.cpp` on identical weights and token sequences.

## Setup

- **Weights**: `Qwen3.6-35B-A3B-Q4_K_M.gguf` on an RTX 3090 (24 GB).
- **Corpus**: 12 long-context documents (`2,402` to `32,768` tokens each, `768` scored positions per window, `9,216` scored positions total).
- **Builds**: `fifi` (`native-cuda`) vs `llama.cpp` (`acecd5603` for the 5-arm cache/batch matrix, and `55b2238be` for the `Q8_0` oracle check).
- **Metric**: `KL(A || B)` over the top 256 probabilities per position in `f64` (covering ~98.6% of probability mass), plus true-token negative log-likelihood (NLL) and top-1 argmax agreement.

| Arm | Description |
| --- | --- |
| `engine-q8` | `fifi` with 8-bit (`Int8G32`) KV cache (default CUDA Qwen3.6 format). |
| `engine-f16` | `fifi` with 16-bit FP16 KV cache (`kv_dtype: f32` on CUDA). |
| `llama-ub1` | `llama.cpp` with `f16` KV cache, 512-token prefix batches, and 1-token decode steps. |
| `llama-ub512` | `llama.cpp` scoring inside 512-token batches. |
| `llama-q8` | `llama.cpp` with `q8_0` KV cache and 1-token decode steps. |

## Results

Cross-engine comparisons (matched and mixed cache formats):

| Pair | KL (A \|\| B) | KL (B \|\| A) | Same argmax | NLL diff (A - B) | True-token hits |
| --- | ---: | ---: | ---: | ---: | --- |
| `fifi` int8 vs `llama.cpp` `q8_0` | 0.0345 | 0.0337 | 96.77% | +0.0093 | 66.96% vs 67.08% |
| `fifi` fp16 vs `llama.cpp` `f16` | 0.0366 | 0.0351 | 96.80% | +0.0108 | 67.12% vs 67.24% |
| `fifi` int8 vs `llama.cpp` `f16` | 0.0363 | 0.0364 | 96.65% | +0.0090 | 66.96% vs 67.24% |

Self-comparisons (cache format or batching path within one engine):

| Pair | KL (A \|\| B) | KL (B \|\| A) | Same argmax | NLL diff (A - B) | True-token hits |
| --- | ---: | ---: | ---: | ---: | --- |
| `llama.cpp` 512-batch vs 1-token | 0.0330 | — | 96.88% | +0.0033 | 67.05% vs 67.24% |
| `fifi` int8 vs `fifi` fp16 | — | 0.0377 | 96.69% | -0.0019 | 66.96% vs 67.12% |
| `llama.cpp` `q8_0` vs `f16` | 0.0232 | 0.0233 | 96.70% | -0.0003 | 67.08% vs 67.24% |

Mean NLL across all 9,216 positions: the `fifi` means are `1.5105` (`Int8G32`) and `1.5124` (FP16). The `llama.cpp` means are `1.5016` (`f16`) and `1.5012` (`q8_0`).

In a separate full-vocabulary comparison of `Q4_K_M` against a higher-precision `Q8_0` GGUF oracle checkpoint, `fifi` recorded `0.01595 nats` mean KL (`92.76%` top-1 agreement with `Q8_0`) vs `0.01604 nats` (`92.55%` top-1 agreement) for `llama.cpp`.

## Findings

- **Cross-engine distance matches internal batching noise.** `fifi` vs `llama.cpp` (`0.034–0.037 nats`, `96.8%` argmax agreement) is the same magnitude as `llama.cpp` against itself across batching sizes (`0.033 nats`, `96.9%`) and `fifi` across FP16 vs Q8 KV caches (`0.038 nats`).
- **Sparse MoE router boundary flips drive the mean.** Median KL across positions is `0.0006–0.001 nats`. Fewer than `0.55%` of positions exceed `1 nat`. Those positions account for `73%–83%` of total KL. Their exclusion drops mean KL to `0.006–0.007 nats` and NLL deltas to `0.0009–0.0025 nats`. Layer-by-layer traces on 45 outlier positions show uniform `0.2%` initial residual norm differences at layer 3. These differences swap the 8th and 9th routed experts at router logits within `0.02–0.05` of each other.
- **Identical 8-bit KV block layout.** Both `fifi` `Int8G32` and `llama.cpp` `q8_0` pack 32 signed `int8` values per FP16 scale (`max(abs) / 127`), differing only in tie-rounding and scale division order (`~1/16` quantization step).

## Limits

- The report scores only `Q4_K_M` (and the `Q8_0` oracle reference). No BF16 master checkpoint fits a single 24 GB GPU.
- Scoring runs used chunked prefill and 1-token decode up to 32,768 tokens without prefix reuse. See [Benchmarks](benchmarks.md) for 32K–256K Q8 perplexity and throughput sweeps.
