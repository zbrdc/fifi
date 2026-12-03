# Inkling 2 Partial-Fit CUDA Qualification Record

Hardware profile: **NVIDIA GeForce RTX 4050 Laptop GPU (6 GiB VRAM, `sm_89`)** serving Inkling 2 Mini GGUF checkpoints (`UD-IQ1_M` and the 3-bit `IQ3_S` variant) in constrained partial-fit CUDA configurations (`q8` KV, packed GGUF projections).

This record documents the hardware measurements supporting automatic default-on activation (with explicit `=0` rollback) of four coupled partial-fit CUDA switches on Inkling 2:

1. `FIFI_INKLING_CUDA_PARTIAL_RESIDENT_ATTENTION` (default-on on packed partial-fit loads)
2. `FIFI_INKLING_CUDA_BATCH_STREAMED_EXPERTS` (default-on on partial-fit or eviction-active loads)
3. `FIFI_PROGRESSIVE_KV` (default-on on partial-fit packed CUDA loads when `context > 16,384`, with `FIFI_PROGRESSIVE_KV_CONTRACT_ON_RESET=1`)
4. `FIFI_PHASE_RESIDENCY` (default-on on constrained partial-fit packed CUDA loads with elastic prefill workspace reclamation and residency-independent `q8_1` decode parity)

## 1. Progressive Physical KV Allocation (`ctx = 131,072`, `UD-IQ1_M`)

Comparing fixed 128K physical KV allocation (`FIFI_PROGRESSIVE_KV=0`) against progressive physical KV (`16K` initial rung, automatic growth and contraction on reset) on the 6 GiB RTX 4050 at the same `131,072`-token ceiling and identical `5,238 MiB` peak process VRAM:

| Metric | Fixed 128K KV | Progressive KV (`16K` initial) | Change |
| --- | --- | --- | --- |
| Physical KV allocation at startup | `2,263 MiB` | `359 MiB` | `-1,904 MiB` (`-1.86 GiB`) |
| Fully resident expert layers | `1/24` | `3/24` | `+2` layers |
| Adaptive expert cache slots | `620` | `1,263` | `+643` slots |
| Decode throughput | `3.24 tok/s` | `9.10 tok/s` | `2.81x` |
| GPU energy reduction | Reference | `-51.4%` | Lower energy |

### Lifecycle, Reversibility, and Live Growth Parity

- **3x grow/contract determinism**: Growth `50.8–82.9 ms`, contraction `49.1–49.3 ms`, restored cache slots `1,281 / 1,281 / 1,281`, post-contraction decode `9.14 / 9.33 / 9.30 tok/s`, **`0 bytes` allocation drift**, exact output parity across all three cycles.
- **Mid-generation live growth parity**: Fixed KV vs progressive live growth during active generation produced **160/160 exact greedy token parity**, `+3.9%` decode throughput (`7.76 → 8.06 tok/s`), `-14.0%` median ITL (`129.0 → 110.9 ms`), and `+16.1%` post-reset decode (`8.05 → 9.35 tok/s`).

## 2. Phase-Aware Expert Residency (`FIFI_PHASE_RESIDENCY`)

### Four-Turn Coding Session (`UD-IQ1_M`, `ctx = 16,384`, `prefix_reuse = true`)

| Configuration | Prefill Time | Decode Throughput | Total Wall Time | GPU Energy | Peak Process VRAM |
| --- | --- | --- | --- | --- | --- |
| Static decode-optimized (`FIFI_PHASE_RESIDENCY=0`) | `638.36 s` | `8.03 tok/s` | `693.76 s` | `29,404 J` | `5,276 MiB` |
| Static prefill-optimized (max whole layers) | `340.13 s` | `4.03 tok/s` | `450.23 s` | `17,596 J` | `5,276 MiB` |
| **Dynamic phase-aware residency (default-on)** | **`351.62 s`** | **`8.01 tok/s`** | **`407.24 s`** | **`16,852 J`** | **`5,278 MiB`** |

- Wall time: **`-41.30%`** vs static decode-optimized, **`-9.55%`** vs static prefill-optimized.
- GPU energy: **`-42.69%`** vs static decode-optimized.
- Elastic prefill workspace reclamation recovered **`146.69 MiB`** (`153,816,608 B`) on every prefill-to-decode transition (`40.7–52.1 ms`).
- Short-prompt breakeven guard (`39` tokens): `0` transitions.

### Multi-Quantization Verification (3-bit `IQ3_S`, `10.64 GiB` on 6 GiB GPU)

- 3-turn session (`ctx = 16,384`, `prefix_reuse = true`): total wall time **`303.31 s`** vs `402.81 s` (**`-24.70%`**), GPU energy **`11,698.5 J`** vs `16,166.7 J` (**`-27.64%`**), `5,278 MiB` peak process VRAM, `0` OOMs, `0` transitions on the `39`-token breakeven guard.
- **Residency-independent `q8_1` decode parity**:
  - `UD-IQ1_M` 2-turn live transitions (`4` `3 ↔ 12` transitions vs static `12/24`): **192/192 tokens bit-for-bit identical**, `7.87–8.27 tok/s` vs `4.08–4.11 tok/s`.
  - 3-bit `IQ3_S` live transition (`2/24 → 8/24 → 2/24` vs static `8/24`): **32/32 tokens bit-for-bit identical** (`sha = 3c18a54444f95576`), `4.57 tok/s` vs `1.86 tok/s` (**`2.46x`** faster decode).
  - Unit CUDA device test `residency_independent_q8_1_matches_stacks_and_separate_bit_for_bit`: `3/3` passing.

## 3. Genuinely Populated `16K → 32K → 64K → 124K → Reset 16K` Progression (`UD-IQ1_M`, `ctx = 131,072`, `device_only_kv = true`)

Single-session qualification climbing across every progressive KV rung with default-on Progressive KV, Partial Resident Attention, Batched Streamed Experts, and Phase-Aware Expert Residency (`19,497` NVML samples, `2.93 h` wall time, peak process VRAM **`5,240.0 MiB`**, `min_dev_free = 276.0 MiB`, **`0` OOMs**):

| Stage | Populated Tokens | Physical Global KV | Prefill Whole Layers | Prefill Rate | `I → H` Latency / Slots | Decode Throughput |
| --- | --- | --- | --- | --- | --- | --- |
| `16K` rung | `2,098` | `272 MiB` | `12/24` | `25.32 tok/s` | `52.1 ms` / `1,361` | `6.67 tok/s` |
| `32K` rung | `16,966` | `544 MiB` | `11/24` | `26.66 tok/s` | `45.1 ms` / `1,106` | `5.86 tok/s` |
| `64K` rung | `34,354` | `1,088 MiB` | `9/24` | `21.28 tok/s` | `40.7 ms` / `976` | `4.83 tok/s` |
| **`128K` rung (`124K` populated)** | **`123,817`** | **`2,176 MiB`** | **`5/24`** | **`14.09 tok/s`** | **`24.8 ms` / `467`** | **`2.49 tok/s`** |
| **Reset `128K → 16K`** | `39` | **`272 MiB`** | `0` transitions | — | Contraction **`65.4 ms` / `1,371`** | **`9.36 tok/s`** |

- Both `64K → 16K` (`56.5 ms`, `816 MiB` freed) and `128K → 16K` (`65.4 ms`, `1,904 MiB` freed) restored the identical `1,371` expert cache slots (`2,927.35 MiB`) and identical `free_after_bytes = 758,906,880 B` (`723.75 MiB`), confirming **`0 bytes` drift**.

## 4. Zero-Env Automatic Activation and Explicit Rollback Verification

- **Zero-env activation (`ctx = 131,072`, `UD-IQ1_M`, no `FIFI_*` tuning env vars)**: Verified all four switches activate automatically (`FIFI_PROGRESSIVE_KV` `"activation":"qualified-default"`, `PartialResidentAttention`, `"batched_streamed_experts":true`, `FIFI_PHASE_RESIDENCY` `"activation":"qualified-default"`), executing `2` live transitions on a `2K` prompt and `0` on a `39`-token prompt (`10.22 tok/s`, `sha = 556f612b0c1efde2`).
- **Explicit rollback (`FIFI_PHASE_RESIDENCY=0`)**: Verified phase residency is cleanly disabled (`0` arming, `0` transitions) while the other three defaults remain active, with exact output parity (`sha = 556f612b0c1efde2`, `10.39 tok/s`).
