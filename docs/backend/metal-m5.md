# llama.cpp Metal optimizations for Apple M5 (NAX): for every model and weight format

[English](#llamacpp-metal-optimizations-for-apple-m5-nax-for-every-model-and-weight-format) | [中文](#apple-m5nax上的-llamacpp-metal-优化面向各种模型与量化格式)

This project optimizes the Metal backend of llama.cpp on Apple M5, with the goal that every kind of model (dense, MoE, different attention structures) and every weight format runs close to the hardware limit of the machine. It covers prompt processing (prefill), decode, speculative decoding (MTP / DFlash), concurrency, short prompts, start-up and the multi-turn conversation cache. All changes are based on upstream `master` at `b13733+2` (`fd36a77cf9f29`, 956 commits after 28148b5f06): 26 code commits — 23 performance changes, one per change (H3, H5 and H3b are one commit), the zero-budget fallback of S1, two follow-up fixes for the b13728 rebase, and the Q8_0 mat-vec row block — each performance change can be switched off on its own.

The table compares all changes on with upstream and oMLX (M5 Max, full power, server end to end, streaming client, temperature 0; oMLX with its INT8 prefill on, KV quantization off on both sides):

| Model | 8k prefill t/s: ours / upstream / oMLX | vs upstream | 30k decode t/s: ours / up / oMLX | vs upstream | 30k speculative decode t/s: ours / up / oMLX |
|---|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 1086 / 642 / 1128 | 1.69x | 22.5 / 21.7 / 25.0 | 1.04x | 41.2 / 34.5 / 47.1 |
| gemma-4-26B-A4B Q4_0 | 4054 / 3313 / 4456 | 1.22x | 106.2 / 89.7 / 67.8 | 1.18x | 117.2 / 83.9 / 97.0 |

The "speculative decode" column: Qwen uses the MTP head inside the model file (`--spec-type draft-mtp --spec-draft-n-max 3`), gemma the DFlash draft model from the same ggml-org repository (`--spec-type draft-dflash`); oMLX uses the models' own MTP heads for both.

Scope: 26 code commits, 33 files, +3294 / -131. The 23 performance changes account for +3231 / -130, and the two b13728 follow-up fixes add +7 / -0. 24 are in the engine (mostly `ggml/src/ggml-metal/`, one line in `common/`, test cases added under `tests/test-backend-ops/`), 2 in the built-in Web UI (`tools/ui`, the interface of Llama.app; S1 and its zero-budget fallback, the latter also touching `common/chat` and the server). The NAX kernels are only used on devices with the Metal tensor API (by default M5 / A19 and newer); other devices keep the upstream paths. Except for formats that have no switch of their own (NVFP4 / TQ1_0), every engine change can be switched off with an environment variable for A/B testing.

Models measured end to end against upstream and oMLX: Qwen3.8-27B Q5_K_M (dense, GDN + full attention, q5_K / q6_K) and gemma-4-26B-A4B Q4_0 (MoE, 8 of 128 experts, with head size 512 global attention layers). Measured against upstream with llama-bench (section 3.3): Qwen3.6-35B-A3B Q4_K_M (MoE, 8 of 256 experts, GDN + full attention), Qwen3.8-Flash-Next UD-IQ4_XS (MoE, 10 of 512 experts, GDN + full attention, 12 query heads per KV head; iq3_xxs / iq4_xs / q5_0 / iq4_nl experts) and gemma-4-31B Q4_0 (dense, with head size 512 global attention layers). The other weight formats were checked numerically with `test-backend-ops` and timed at kernel level on synthetic weights (section 7).

Test machine: MacBook Pro (Mac17,6), Apple M5 Max: 18-core CPU (6 super + 12 performance cores), 40-core GPU, 128 GB unified memory; macOS 27.2 for the original measurements, 27.4 for the b13728 Qwen4 follow-up. Every number in this document was measured on this machine.

### About this work and the use of AI

This project started from an everyday observation: on my machine, llama.cpp (the engine of Llama.app) was clearly slower at prefill and decode than the MLX-based oMLX. The goals, the research direction, the test methodology and the decisions on which approaches to keep based on the measurements are my own. AI tools were used for the research, writing code, testing and writing this document, and their output was reviewed by me. The Chinese version of this document is the original; this English version was translated from it by AI.

Contents:

- [1. Why](#1-why)
- [2. Changes](#2-changes)
- [3. Outcome](#3-outcome)
- [4. Method](#4-method)
- [5. Candidates found by research](#5-candidates-found-by-research)
- [6. Per-change results and selection](#6-per-change-results-and-selection)
- [7. Weight formats](#7-weight-formats)
- [8. Implementation of the kept changes](#8-implementation-of-the-kept-changes)
- [9. Accuracy](#9-accuracy)
- [10. Remaining gaps](#10-remaining-gaps)
- [11. Reproducing](#11-reproducing)
- [About the code](#about-the-code)

## 1. Why

On an M5 Max, the Metal backend of stock llama.cpp processed prompts at only about 55-70% of the speed of oMLX (for example Qwen3.8-27B, 8k prompt, 653 vs 1187 t/s), and the gap was larger for MoE models and long contexts. In everyday use there were further clear losses: each speculative decoding step verifies several tokens and was much slower than a single-token step; the app's default of 4 concurrent streams gave far less than 4x the single-stream throughput; short prompts (follow-up questions, new chat turns) fell into a very slow range of batch sizes; the app needed more than 3 s to the first token after start-up and kept about 21 GB resident; and turning thinking off in the interface made the whole conversation be processed again.

The M5 generation adds matrix units to every GPU core (NAX, used through the `matmul2d` of the Metal tensor API / MetalPerformancePrimitives). MLX drives them with register-resident kernels; upstream llama.cpp used them only through a kernel that tiles through threadgroup memory and takes f32 activations, leaving most of the new compute unused.

Goals:
- get as close as possible to the hardware limits of the M5 Max, and match or beat oMLX wherever the comparison is fair;
- borrow from Apple Silicon engines such as MLX and oMLX where it fits, and also do optimizations none of them have;
- cost-effectiveness: no change whose final gain is below 1.5% (noise level) while needing complex validation or a lot of code; the kept changes are implemented with the minimum necessary code; large refactors are allowed for large gains;
- change only the Metal backend (plus the minimum necessary elsewhere); every change is switchable and numerically verified;
- cover every weight format the Metal mat-mul kernels support, and dense, MoE and the various attention structures, not just what the test models use.

Hardware limits measured on this machine (M5 Max, 40-core GPU, 128 GB):

| | Value |
|---|---|
| Memory bandwidth (Apple spec) | 614 GB/s |
| Measured sustainable bandwidth | 530-580 GB/s (varies with kernel, transfer size and state) |
| NAX f16 mat-mat, reachable | ~60 TFLOP/s (MLX dense f16 gemm 59-60; A3 below 59.7) |
| NAX int8 mat-mat | ~2.1x f16 (same register-resident kernel structure) |

Decode is bandwidth bound: for example Qwen3.8-27B Q5_K_M reads 18.34 GB of weights per token; in this branch the mat-muls of single-token decode read at 517-540 GB/s, within the sustainable bandwidth, and the rest is attention and small ops (section 10).

## 2. Changes

In branch order, one commit per change (H3, H5 and H3b are one commit). The "Formats" column says which weight formats a mat-mul change applies to; the other changes do not depend on the weight format. S1's zero-budget fallback is a separate follow-up commit, `5d1fbb1a9233`, and is not a performance change of its own, so it is not listed here.

| # | Commit | Change | Lines | Formats | Switch |
|---|---|---|---|---|---|
| A1 | `c9dc4bdc3627` | Register-resident NAX flash attention (prefill, head size 128 / 256 / 512) | +460 / -11 | - (F16 K/V) | `GGML_METAL_FA_NAX_DISABLE` |
| A2 | `e6ae6e8ebdf1` | f32 -> f16 activation conversion before the tensor mul_mm | +153 / -7 | F16 and quantized | `GGML_METAL_MM_F16_ACT_DISABLE` |
| A3 | `1ff527f7a0d8` | Dequant to f16 + register-resident NAX mat-mat, split-K for long K (>= 1024 rows) | +419 / -3 | F16 + 25 quantized formats | `GGML_METAL_MM_NAX_DISABLE` |
| A4 | `f486108c8dba` | Gated delta net with 4 lanes per state row (ordinary prefill and single-token decode; pending-token replay uses the upstream 32-lane kernel since `3183a8d`) | +214 / -2 | - | `GGML_METAL_GDN_R8_DISABLE` |
| I8 | `ab0a6ac3fab0` | int8 NAX mat-mat (one scale per 128 columns, Walsh-Hadamard transform before quantizing) | +276 / -7 | 25 quantized formats | `GGML_METAL_MM_I8_DISABLE` |
| A5 | `b6f5553fec73` | SWIGLU fused into the NAX mat-mat that consumes it | +233 / -7 | as A3 | `GGML_METAL_GLU_MM_DISABLE` |
| S1 | `c7c2838cf9fb` | Keep the conversation cache when thinking is turned off (Web UI) | +12 / -1 | - | UI setting |
| S2-a | `2473003ae44e` | Do not zero-fill fresh KV / recurrent-state buffers at load | +47 / -1 | - | `GGML_METAL_CLEAR_SKIP_DISABLE` |
| K3 | `7c15599740e3` | Cross-row mat-vec for 2-3 rows | +324 / -1 | q4_K (2-3 rows), q5_K (2 rows) | `GGML_METAL_MV_XR_DISABLE` |
| S2-c | `ed426d126fea` | First residency request of fresh buffers in the background | +46 / -5 | - | `GGML_METAL_RSET_ASYNC_DISABLE` |
| A2 gate | `ad7b3cc5e989` | f16 activation conversion only from 128 rows and 4 GFLOP | +16 / -1 | as A2 | `GGML_METAL_MM_F16_ACT_ROWS_128_DISABLE` |
| H4 | `9f84a1c285a1` | NAX few-row mat-mat for 2-64 rows | +427 / -10 | all formats of the few-row kernel, row ranges per format in section 7 | `GGML_METAL_MV_NAX_DISABLE` |
| M1 | `386abe1bda36` | MoE mat-mat (MUL_MAT_ID) from 16 tokens (was 32) | +11 / -8 | all formats | `GGML_METAL_MM_ID_MIN16_DISABLE` |
| M2 | `261214f72bc7` | MoE mat-mat tiles of 64 entries (when the experts get >= 32 entries on average) | +91 / -132 | all formats | `GGML_METAL_MM_ID_WIDE_DISABLE` |
| A6 | `a6d99b32edc3` | NAX flash attention for a BF16 K/V cache (prefill and GQA, converted to f16 in registers) | +40 / -17 | BF16 | `GGML_METAL_FA_NAX_BF16_DISABLE` |
| A8 | `02b959b61523` | NAX mat-mat for BF16 weights (from 1024 rows) | +48 / -24 | BF16 | `GGML_METAL_MM_NAX_BF16_DISABLE` |
| A7 | `04be995bf834` | NAX flash attention for the MLA head sizes 192/128 and 576/512 | +28 / -18 | MLA | `GGML_METAL_FA_NAX_MLA_DISABLE` |
| A9 | `cd7a3fff864e` | TQ1_0 in this branch's MMA / NAX / few-row kernels and Metal GET_ROWS, NVFP4 in its own NAX/few-row paths (standard TQ1_0 paths now come from upstream #35093, NVFP4 from #32825) | +12 / -4 | TQ1_0, NVFP4 | - (no switch of its own) |
| A3b | `588344d324bb` | int8 NAX mat-mat from 448 rows | +12 / -8 | the quantized formats of the int8 path | `GGML_METAL_MM_NAX_MIN_ROWS` |
| A5b | `9e548d899aec` | The fused GLU writes the activations into the mat-mat result (memory race fix) | +14 / -26 | as A3 | `GGML_METAL_GLU_MM_DISABLE` |
| A10 | `683ce8365b73` | BF16 prefill attention at head size 512 / 576 (more than 32 queries) yields to the tensor kernel | +5 / -2 | BF16 | `GGML_METAL_FA_NAX_BF16_DISABLE` |
| H3 / H5 / H3b | `63e30c7c2922` | One commit. H3: query heads that share a KV head packed into one NAX attention tile (decode, speculative verify; head size 128-512). H5: the same for quantized K/V caches. H3b: up to 8 tiles of 16 rows, row blocks, runtime KV split count. Also reads K/V through the `kv_rows` lists (section 6.5) | +536 / -56 | - (F16 / BF16 K/V); q4_0 / q4_1 / q5_0 / q5_1 / q8_0 / iq4_nl caches | `GGML_METAL_FA_GQA_DISABLE`, `GGML_METAL_FA_GQA_Q_DISABLE` |
| Q8-4R | `3ecbdd6e5ae6` | Four weight rows per threadgroup in the Q8_0 dense and `MUL_MAT_ID` mat-vec | +32 / -4 | Q8_0 | `GGML_METAL_MM_Q8_R4_DISABLE` |
| | | **Total (optimization commits)** | **+3287 / -131** | | |

The b13728 rebase also carries two correctness follow-ups that are not performance changes; together with them the then-25 code commits were +3262 / -127, and the Q8_0 row block adds +32 / -4:

- `6a11902ec0495` removes the unguarded duplicate explicit instantiation of `kernel_flash_attn_ext_nax_bf16_dk512_dv512`; the instance inside `#if defined(GGML_METAL_HAS_BF16)` remains.
- `3183a8df69424` makes `ggml_metal_op_gated_delta_net_use_lpr()` return false when pending-token replay is present (`op->src[6] != nullptr`), so replay after a rejected MTP draft uses the upstream 32-lane GDN kernel while A4 stays on ordinary prefill and single-token decode.

## 3. Outcome

Fairness towards oMLX: wherever a change in this branch has a counterpart option in oMLX, it is on in oMLX too: its INT8 activation prefill (the counterpart of I8) is on. The other changes (NAX attention, NAX mat-mat, GDN kernel, activation fusion) correspond to paths MLX/oMLX always use and cannot switch off. KV cache quantization is off on both sides; comparisons without speculative decoding have it off on both sides, comparisons with it have it on on both sides (oMLX MTP can be switched off in the model settings; it was toggled before the measurement and restored and checked afterwards). The oMLX settings were read before and restored and checked after the measurement. oMLX was measured in a separate session, so ratios against oMLX are across sessions.

End to end: this round the 8k / 30k prompts measured 8,020 / 29,686 tokens (oMLX tokenizes differently, so its token counts differ slightly), with 128 / 256 / 256 generated tokens; the older 2k / 16k, concurrency and start-up numbers are kept and marked as not re-measured. This branch and upstream, one forward and one reverse round, averaged. llama-bench: `-fa 1`, the 8k prefill this round with `-p 8192 -d 8192 -ub 2048` (llama-bench defaults to 512, below the 1024-row threshold of the NAX mat-mat), forward and reverse rounds.

### 3.1 Qwen3.8-27B Q5_K_M

`Qwen3.8-27B-Q5_K_M.gguf` (19.5 GB; 64 layers: 48 gated-delta-net + 16 full attention, 24 query heads sharing 4 KV heads, head size 256; weights q5_K and q6_K; MTP head in the same file). oMLX counterpart `Qwen3.8-27B-oQ5e-mtp`.

End to end (t/s):

| t/s | 2k prefill | 8k prefill | 30k prefill | 2k decode | 8k decode | 30k decode |
|---|---|---|---|---|---|---|
| this branch | 1062* | 1086 | 951* | 26.0* | 24.6* | 22.5 |
| upstream | 692* | 642 | 554* | 25.7* | 24.3* | 21.7 |
| oMLX (MTP off) | 1018* | 1128 | 974* | 26.5* | 25.8* | 25.0 |
| this branch, speculative | - | 1069* | 916* | - | 42.7* | 41.2 |
| upstream, speculative | - | 650* | 533* | - | 38.3* | 34.5 |
| oMLX, MTP | - | 1098 | 915* | - | 57.5* | 47.1 |

\* Only the 8k prefill, the 30k decode and the 30k speculative decode were re-measured this round; cells marked * keep the previous round's numbers. llama-bench `pp8192 @8k`: this branch 1008, upstream 569 t/s (1.77x).

Prefill and decode (llama-bench, t/s):

| t/s | pp2048 @0 | pp2048 @8k | pp2048 @32k | pp512 @0 | pp512 @8k | pp512 @32k | tg64 @0 | tg64 @8k | tg64 @32k |
|---|---|---|---|---|---|---|---|---|---|
| this branch | 1134 | 1018 | 790 | 809 | 723 | 613 | 25.9 | 24.6 | 23.0 |
| upstream | 650 | 585 | 451 | 719 | 608 | 469 | 25.9 | 24.3 | 22.0 |
| ratio | 1.75x | 1.74x | 1.75x | 1.12x | 1.19x | 1.31x | 1.00x | 1.01x | 1.05x |

Time per step (llama-bench, depth 0, ms per step; steps of 2-64 tokens are speculative verify, a few concurrent streams and short prompts):

| tokens per step | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|---|
| this branch | 38.9 | 42.5 | 51.2 | 51.0 | 56.0 | 74.4 | 82.1 | 132.2 | 145.2 | 220.9 |
| upstream | 38.8 | 55.8 | 56.8 | 56.2 | 90.4 | 195.9 | 195.6 | 201.7 | 207.3 | 223.9 |
| upstream / ours | 1.00x | 1.31x | 1.11x | 1.10x | 1.61x | 2.63x | 2.38x | 1.53x | 1.43x | 1.01x |

Concurrency (aggregate decode t/s):

| streams | 1 | 2 | 3 | 4 | 1, speculative | 4, speculative |
|---|---|---|---|---|---|---|
| this branch | 26.1 | 42.6 | 54.1 | 67.7 | 37.6 | 101.6 |
| upstream | 26.0 | 34.9 | 48.8 | 61.1 | 35.0 | 74.6 |
| ratio | 1.00x | 1.22x | 1.11x | 1.11x | 1.08x | 1.36x |

App start-up (the app's arguments: 262k context, mmproj, MTP, `--fit-target 1024`): this branch ready in 1.9 s with 0.24 s first-request TTFT, upstream 2.7 s / 0.33 s; resident memory after two requests (not counting the mmapped weights) 3.3 GB vs about 21 GB. The greedy outputs of both are byte-identical.

### 3.2 gemma-4-26B-A4B Q4_0

`gemma-4-26B-A4B-it-Q4_0.gguf` (ggml-org, 14.6 GB; 30 MoE layers, 8 of 128 experts per token plus a shared dense FFN; sliding-window layers with head size 256, global layers with head size 512). Speculative decoding uses `dflash-gemma-4-26B-A4B-it-Q8_0.gguf` from the same repository. oMLX counterpart `gemma-4-26B-A4B-it-oQ4e-mtp`.

| t/s | 2k prefill | 8k prefill | 30k prefill | 2k decode | 8k decode | 30k decode |
|---|---|---|---|---|---|---|
| this branch | 3869* | 4054 | 3354* | 121.4* | 114.9* | 106.2 |
| upstream | 3521* | 3313 | 2703* | 120.0* | 108.1* | 89.7 |
| oMLX (MTP off) | 3588* | 4456 | 3522* | 113.4* | 109.0* | 67.8 |
| this branch, speculative | - | 3893* | 3151* | - | 117.4* | 117.2 |
| upstream, speculative | - | 3439* | 2564* | - | 109.3* | 83.9 |
| oMLX, MTP | - | 4412 | 3534* | - | 107.0* | 97.0 |

\* Only the 8k prefill, the 30k decode and the 30k speculative decode were re-measured this round; cells marked * keep the previous round's numbers. llama-bench `pp8192 @8k`: this branch 3820, upstream 3144 t/s (1.21x). oMLX's `gemma-4-26B-A4B-it-oQ4e-mtp` decodes at 67.8 with MTP off and 97.0 with MTP on (30k).

| t/s | pp2048 @0 | pp2048 @8k | pp2048 @32k | pp512 @0 | pp512 @8k | pp512 @32k | tg64 @0 | tg64 @8k | tg64 @32k |
|---|---|---|---|---|---|---|---|---|---|
| this branch | 5218 | 4204 | 2613 | 4274 | 3359 | 2161 | 127.6 | 113.5 | 102.0 |
| upstream | 4567 | 3548 | 1958 | 4164 | 3220 | 1913 | 126.9 | 108.5 | 86.3 |
| ratio | 1.14x | 1.18x | 1.33x | 1.03x | 1.04x | 1.13x | 1.01x | 1.05x | 1.18x |

| tokens per step | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|---|
| this branch | 8.1 | 10.1 | 12.2 | 15.7 | 22.4 | 24.1 | 26.2 | 33.7 | 35.5 | 54.9 |
| upstream | 8.2 | 10.1 | 12.2 | 15.5 | 24.9 | 45.6 | 41.9 | 46.0 | 48.2 | 53.9 |
| upstream / ours | 1.00x | 1.00x | 1.00x | 0.99x | 1.11x | 1.89x | 1.60x | 1.36x | 1.36x | 0.98x |

| streams | 1 | 2 | 3 | 4 | 1, speculative | 4, speculative |
|---|---|---|---|---|---|---|
| this branch | 122.9 | 190.7 | 261.9 | 321.2 | 98.9 | 202.6 |
| upstream | 122.4 | 189.9 | 262.3 | 311.3 | 102.3 | 171.0 |
| ratio | 1.00x | 1.00x | 1.00x | 1.03x | 0.97x | 1.18x |

App start-up: this branch ready in 2.2 s, upstream 2.3 s.

### 3.3 Qwen3.6-35B-A3B, Qwen3.8-Flash-Next and gemma-4-31B

Three more models, measured against upstream with llama-bench only (`-fa 1 -ub 2048`, full power, two rounds forward and reverse, 2 minutes between tests, the median of 5 repetitions per test, mean over the rounds); there is no oMLX or server end-to-end comparison for them.

- `Qwen3.6-35B-A3B-Q4_K_M.gguf` (ggml-org, 20.4 GB; 40 layers: 30 gated-delta-net + 10 full attention, 16 query heads sharing 2 KV heads, head size 256; 8 of 256 experts of width 512 plus a shared expert; q4_K experts, q8_0 attention).
- `Qwen3.8-Flash-Next-UD-IQ4_XS` (unsloth, 4 files, 93.7 GB; 48 layers: 36 gated-delta-net + 12 full attention, 24 query heads sharing 2 KV heads, head size 256; 10 of 512 experts of width 640 plus a shared expert; gate / up experts iq3_xxs / iq4_xs / iq2_s, down experts q5_0 / iq4_nl / q2_0).
- `gemma-4-31B-it-Q4_0.gguf` (ggml-org, 18.0 GB; 60 dense layers; sliding-window layers with head size 256 and 2 query heads per KV head, global layers with head size 512 and 8; q4_0 throughout).

| t/s | pp16 @0 | pp24 @0 | pp2048 @0 | tg64 @0 | pp16 @8k | pp24 @8k | pp2048 @8k | tg64 @8k |
|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B, this branch | 616 | 741 | 4538 | 103.5 | 589 | 711 | 3892 | 99.0 |
| Qwen3.6-35B-A3B, upstream | 613 | 504 | 3777 | 106.2 | 495 | 466 | 2769 | 100.5 |
| ratio | 1.00x | 1.47x | 1.20x | 0.97x | 1.19x | 1.52x | 1.41x | 0.99x |
| Qwen3.8-Flash-Next, this branch | 281 | 328 | 1544 | 51.2 | 278 | 319 | 1260 | 49.8 |
| Qwen3.8-Flash-Next, upstream | 233 | 128 | 1244 | 48.1 | 221 | 134 | 1006 | 46.9 |
| ratio | 1.21x | 2.57x | 1.24x | 1.06x | 1.26x | 2.38x | 1.25x | 1.06x |
| gemma-4-31B, this branch | 285 | 338 | 1011 | 25.1 | 243 | 284 | 807 | 23.6 |
| gemma-4-31B, upstream | 190 | 124 | 650 | 25.7 | 128 | 115 | 540 | 23.3 |
| ratio | 1.50x | 2.73x | 1.56x | 0.98x | 1.91x | 2.47x | 1.49x | 1.01x |

pp16 / pp24 are steps of the size of a speculative verify or a short prompt. Decode is on par with upstream: the 0.97-1.06x are within the spread of about +/-5% that the decode cells of this run showed between configurations that do not differ on the decode path.

### 3.4 Summary

- Prefill: at 8k end to end, Qwen 1.69x, gemma 1.22x; llama-bench `pp8192 @8k` 1.77 / 1.21x (the previous `pp2048` round was 1.5-2.0x).
- Decode: on par with upstream at short context (0.99-1.01x), faster at long context: at 30k Qwen +4%, gemma +18% (H3, the GQA-packed attention). Measured before upstream #29510; the GQA gain through the `kv_rows` lists is in section 6.5.
- Speculative decoding and small batches: steps of 16-64 tokens are 1.0-2.7x upstream (H4 / M1); at 30k, Qwen MTP 41.2 vs 34.5 t/s, gemma DFlash 117.2 vs 83.9 t/s.
- Concurrency (the app's 4-slot layout): 2-4 streams 1.0-1.22x in total, 4 speculative streams Qwen 1.36x, gemma 1.18x. The 0.97x for a single speculative gemma stream is a difference in acceptance on this one prompt (0.206 vs 0.227 with the A2 gate off, slightly different prompt numerics lead to different generated text), not a slower kernel: the only work the gate touches there is the 342-token prompt prefill.
- Against oMLX: 8k prefill Qwen 4% slower, gemma 10% slower; 30k decode (oMLX with MTP off) Qwen 10% slower, gemma 57% faster; speculative MTP vs MTP: Qwen 13% slower (41.2 vs 47.1), gemma 21% faster (117.2 vs 97.0).
- Start-up and memory (previous round): Qwen ready in 1.9 vs 2.7 s, resident memory 3.3 vs about 21 GB; turning thinking off no longer reprocesses the whole conversation.
- Three more models (section 3.3, llama-bench against upstream): pp2048 Qwen3.6-35B-A3B 1.20 / 1.41x (depth 0 / 8k), Qwen3.8-Flash-Next 1.24 / 1.25x, gemma-4-31B 1.56 / 1.49x; steps of 16-24 tokens 1.0-2.7x; decode on par.
- Accuracy: the changes other than I8 match upstream to the order of the reference; I8 has a visible cost on gemma and can be switched off alone (section 9).

## 4. Method

- **Account for the gap first.** Before any change, op classes were skipped one at a time with a debug switch to measure their time and compare it with the hardware limit; only parts with a limit clearly above 1.5% were worked on. The same applies to gemma: most of its MoE prefill is in the expert mat-muls (MUL_MAT_ID), which ran at half the throughput of the dense path; M1 / M2 came from that.
- **Screen, then confirm.** Compute-bound candidates were first A/B tested at kernel level on synthetic weights (interleaved in one process); only a gain above 1.5% in a consistent direction over several rounds went on to real-model measurements. Every kept change was confirmed at full power (`powermode 0`), and every number in this document is a full-power number.
- **Interleaved measurements.** Absolute values drift 5-15% between sessions with the thermal state. Every comparison runs the configurations forward and then in reverse within one session, and only ratios within a session are compared. Tests are 2 minutes apart; test blocks with too much drift were discarded and repeated.
- **Leave-one-out selection.** A change is judged by its contribution to the final combination (all on minus this one), not only by its effect alone.
- **Per format and per shape.** Mat-mul changes were A/B tested at kernel level for every weight format separately on synthetic weights (dense: 17408x5120 and 5120x17408; MoE: the expert shapes of gemma-4, gpt-oss, Qwen3.6-35B-A3B and Qwen3.8-Flash-Next), and enabled only for the formats and row ranges that are actually faster; the output checksums of both paths were compared.
- **Per model structure.** Attention changes were measured on the Qwen and gemma structures: 6 / 8 query heads per KV head, head sizes 128 / 256 / 512. Cases that get slower on some structure are excluded by a threshold (for example H3 for single-token decode with 4 query heads per KV head).
- **MoE thresholds on real routing.** Synthetic MoE weights use uniform random routing, which spreads the entries evenly over the experts; real routing does not. The format coverage of M1 / M2 comes from the synthetic sweeps, but their thresholds are confirmed on real models: on the Qwen expert shapes M1 looks slower with uniform routing at 16-24 tokens, while on both Qwen MoE models it is faster (section 6.2).
- **Accuracy gate.** For every model the KL divergence to the full upstream logits is measured (paired per token, far more sensitive than perplexity), with the difference between upstream's own `-fa on` and `-fa off` as the reference for an ordinary numerical difference; a lossy change is either brought close to that reference or its cost is stated and it can be switched off on its own (section 9).
- **Fixed prompts.** Speculative decoding speed depends on how many drafts the generated text accepts; end-to-end comparisons of single changes use fixed prompts and compare times only after checking that the output text is identical.
- **Upstream check.** Earlier rounds were rebuilt and re-measured on upstream `master`; this document is based on `b13733+2` (`fd36a77cf9f29`, 956 commits after 28148b5f06); the latest 7 upstream commits do not touch `ggml/src/ggml-metal/`. Sections 3.1, 3.2 and 6.1-6.5 were measured on `67107ac34f`, section 3.3 and the M2 threshold data on `18ab62a8ec`; no upstream commit since those measurements changes a kernel measured here (the Metal changes in between are a GROUP_NORM fix, a Top-K determinism change, an out-of-bounds guard in the vector FA path, a TRI select fix, an out-of-bounds guard in the SOLVE_TRI kernel, and the MUL_MAT src1 precision gating (a support check only, the kernels are unchanged), and a new CONV_2D implicit-GEMM kernel, then a tensor-API CONV_2D kernel with split-K and an `NSMakeRange` fix in the buffer clear path; the CONV_2D work is a different op and the blit fix changes no measured kernel). Since then #32300 changes only which norm-chain MUL/ADD fusions are emitted, not a measured kernel. In the 91 commits up to `28148b5f06`, #33034 spreads the short mat-vec lanes (K < 32) over src1 rows, #32942 reserves the top-k scratch only for short rows, #32947 commits the graph in chunks from one command buffer thread and #33050 reverts the iPhone command-buffer increase; none of them changes a kernel measured here. In the 61 commits up to `115deee8ec`, #28898 adds the weight-scale epilogue of MUL_MAT / MUL_MAT_ID (a separate pass on the f32 result, so it keeps the GLU fusion off scaled weights), #33175 makes the concurrency check of a fused group cover every node, #33217 makes the ADD-chain fusion independent of the batch size and #32533 adds a BF16 src1 support check; no measured kernel changes.

**Rebase check (b12257).** The branch was rebased from b12229 to `17701e48d7` (b12257, 28 upstream commits) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 changes, and none makes one unnecessary, so no change was removed. The 28 commits contain no Metal change; the only overlap is in the Web UI settings lists (both sides add keys/entries) and `tests/test-backend-ops.cpp` (both sides add cases), where the merge keeps both. The benchmark numbers below were not re-run for this rebase.

**Rebase check (b8abe41a50).** The branch was rebased from b12257 to `b8abe41a50` (42 upstream commits, past b12283) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 changes, and none makes one unnecessary, so no change was removed. The only Metal change, the MUL_MAT src1 precision gating (#31896), requires the backend not to narrow src1 to F16 when a graph pins F32 or BF16 precision; the f16-activation and NAX paths now fall back to the F32 activation path for those ops, folded into the existing f16-activation commit. The other overlap is in the Web UI settings lists (both sides add keys/entries) and `tests/test-backend-ops.cpp` (both sides add cases), where the merge keeps both. The benchmark numbers below were not re-run for this rebase.

**Rebase check (0fb8f15770).** The branch was rebased from `b8abe41a50` to `0fb8f15770` (44 upstream commits, past b12318) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 changes, and none makes one unnecessary, so no change was removed. The only Metal change is an out-of-bounds guard in the SOLVE_TRI kernel (#32103), which touches no kernel measured here. Upstream also removed the non-fused Gated Delta Net graph, which leaves the fused `GATED_DELTA_NET` op - the one this branch's kernel optimizes - as the only path. The remaining conflicts are in the Web UI settings (upstream removed the JS sandbox key while this branch adds the thinking-cache key, so the removed key is dropped and the new one kept) and in `tests/test-backend-ops.cpp` (upstream renamed the MUL_MAT fusion test cases; both sides add cases, so the rename is kept and both sets of cases remain). The benchmark numbers below were not re-run for this rebase.

**Rebase check (8c2c4c39c5).** The branch was rebased from `0fb8f15770` to `8c2c4c39c5` (21 upstream commits, past b12361) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 changes, and none makes one unnecessary, so no change was removed. The new commits contain no Metal change: the llama and ggml prunes (deprecated API, `GGML_OP_ADD1` / `DIAG_MASK_*`) remove code this branch does not touch, and the 1.0.0 bump only changes the reported version string. The merged `moe-cache` move and the server / grammar / CUDA / Vulkan / Hexagon / examples changes do not overlap. No source conflict occurred; only the base version in this document needed to be updated. The benchmark numbers below were not re-run for this rebase.

**Rebase check (b12377).** The branch was rebased from `8c2c4c39c5` to `32bdc3a89e` (14 upstream commits, past b12377) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 changes, and none makes one unnecessary, so no change was removed. The only Metal change is a 64-bit cast for the destination offset in `mul_vec_q_n_f32_impl` (#32221); this branch does not modify that kernel, and its own new mat-vec kernels already index the destination with 64-bit arithmetic. The BF16 RMS_NORM support (#32135) only narrows the Metal support check for that op and leaves every kernel unchanged. The remaining commits are Hexagon, CUDA, Vulkan, CI, requirements, the chat-template cleanup, a speculative-decoding warning and a Web UI `.npmrc` change, none of which overlaps. The last commit is a move-only refactor of the DFlash / DSpark speculative decoding (`common/` and `src/models/`), with no kernel change and no file this branch modifies. No source conflict occurred; only the base version in this document needed to be updated. The benchmark numbers below were not re-run for this rebase.

**Rebase check (b12384).** The branch was rebased from `32bdc3a89e` to `3549c274dc` (7 upstream commits, past b12384) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 changes, and none makes one unnecessary, so no change was removed. The new commits contain no Metal change and touch no file this branch modifies: the MoE-cache scheduler split fix (#31775, `ggml/src/ggml-backend.cpp` and `src/llama-moe-cache.cpp`), the jinja rendering optimization (#32023, `common/jinja/`), the mtmd custom video decoder and its pixel-aspect / rotation fix (#32188, #32267), the Whisper audio padding fix (#30403), and two conversion registrations (#32156, #32237). No source conflict occurred; only the base version in this document needed to be updated. The benchmark numbers below were not re-run for this rebase.

**Rebase check (b12631).** The branch was rebased from `9d6f04fa99` to `e300919cc7` (58 upstream commits, to b12631) and checked commit by commit, all 58: none of the upstream changes duplicates or replaces one of the 22 changes, and none makes one unnecessary, so no change was removed. Only one commit in the range touches `ggml/src/ggml-metal/`: `a83d68b562` lets the fused MUL/ADD of the norm chain read the previous node as either operand (#32300). That is the NORM / RMS_NORM + MUL + ADD fusion in `ggml-metal-fusion.cpp` and `ggml_metal_op_norm`, not the SWIGLU -> mat-mat fusion of A5 and A5b, and it touches neither mat-vec / mat-mat, attention, MoE or residency nor the buffer clear path; the branch's hunks are in different functions, so the merge keeps both sides. `tests/test-backend-ops.cpp` is shared: upstream adds the swapped-operand `RMS_NORM+MUL/ADD` case of #32300 and one case each from the Vulkan / SYCL work (#32735, #31109, #31998, #32456, #31753), while this branch adds `MUL_MAT`, `GLU_MUL_MAT`, `MUL_MAT_ID` and `FLASH_ATTN_EXT` cases, with no duplicated cases. `tools/server/server-context.cpp` is shared with #32713 (non-causal batches fit in one ubatch, in the scheduler), #32491 (the Hibiki realtime routes) and #32578 (the decision tests), all in different functions from the zero-budget fallback this branch adds to `get_meta`; `common/chat.cpp` has no upstream change in the range, and the chat store is shared with #32531 (voice input, which leaves the thinking-off path alone). #32763 makes `reasoning_effort = none` a supported level where the template lists it, which changes the level-based off switch, not the zero-budget path of S1 or its fallback, so both are unchanged. The rest of the range is CUDA / SYCL / Vulkan / OpenCL / WebGPU / OpenVINO work, new model backends, the automatic `.scale` tensors, the unified CLI and the Web UI; none of it uses code this branch modifies. The engine installed for Llama.app still pins the b12375 build that Llama.app 0.48.0 expects and embeds its prebuilt UI, so the setting only appears in a UI built from this tree with `LLAMA_BUILD_UI=ON`. No source conflict occurred; only the base version, the commit hashes in this document and the app / engine pin needed to be updated. The benchmark numbers below were not re-run for this rebase.

**Rebase check (212c547fe9).** The branch was rebased from `e300919cc7` to `212c547fe9` (21 upstream commits after b12631) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed. The range contains no `ggml/src/ggml-metal/` change and touches no kernel measured here; the backend work is OpenCL (`xielu`, a q4_k cooperative GEMM), HIP (the NVFP4 scale fix), WebGPU (ROLL, the nonzero clear) and the generic `ggml_backend_tensor_memset` fallback (#32574). That fallback only makes `memset` work on backends without one; it does not skip clears of fresh buffers, so S2-a (the untouched-buffer skip and the warm-up reset) stays necessary and complementary. The only shared files are `tests/test-backend-ops.cpp` (upstream adds SIGMOID-back, GDN-snapshot and ROLL cases; this branch adds `MUL_MAT`, `GLU_MUL_MAT`, `MUL_MAT_ID` and `FLASH_ATTN_EXT` cases, with no duplicates), `common/chat.h` / `common/chat.cpp` (upstream #29307 adds token-aware parsing: PEG `specials` and a test `tokenize` callback; this branch's `supports_reasoning_budget` is a different addition and the zero-budget condition it reports is unchanged), and `tools/server/server-context.cpp` (upstream #32398 moves the model-name fallback into `server_get_model_name`; this branch's addition is in `get_meta`), all in different functions, so the merge keeps both sides. #32398 also refactors the models / SSE routes, but leaves `/models`, `/models/load`, `/models/unload` and the `/models` response shape in place, which is what Llama.app uses. The Llama-macOS repository is at upstream 0.48.0 (`4e975ae3e7`) with no local commits and a clean tree, so there is no app rebase. The engine build keeps the app's existing `LLAMA_BUILD_NUMBER=12375` pin (`build-app` already sets it), which is at `targetVersion` b12375 and above the app's floor b11930; without the pin this shallow clone reports its commit count (486), below the floor, so the pin must stay. It keeps `serve` / `fit-params` / `version`, every flag the app passes and the routes it calls, so the app needs no source change. No source conflict occurred; only the base version and the commit hashes in this document needed to be updated. The benchmark numbers below were not re-run for this rebase.

**Rebase check (ae6a7ad2c5).** The branch was rebased from `212c547fe9` to `ae6a7ad2c5` (36 upstream commits) and checked commit by commit. Three upstream changes touch this work. #32677 splits the Metal mul_mm kernels into a legacy `mul_mm.metal` and a tensor-API `mul_mm_tensor.metal` that is compiled into its own metallib; A2, A3, I8, H4, M2 and A8 are tensor-path kernels, so their code moved to `mul_mm_tensor.metal` (same kernels, different file and library kind; the NAX probe moved with them). #32825 adds NVFP4 to every Metal path, which duplicates the NVFP4 half of A9: the NVFP4 dequantizers, mat-vec and mat-mat kernels, type-list entries and GET_ROWS registration of A9 were deleted, A9 stays as the TQ1_0 change, and TQ1_0 gained the `_prec_bf16` / `_prec_f32` registrations that #32677 introduced for the other formats. #31669 replaces the GDN rollback with a kernel replay. Pending-token replay is routed to the upstream 32-lane kernel since `3183a8d`; A4's 4-lane path had been wrong for replay after MTP rejected drafts (see the b13728 rebase check), while ordinary prefill and single-token decode keep A4. #32740 (indexed FA bias) is declined by the Metal backend in `ggml_metal_device_supports_op`, so it does not touch the attention kernels; #32824 (concat rows), #31815 (iPhone GPU timeout) and the bf16/f32 value-type refactor are independent. No other change was removed, and the 22 performance changes plus the S1 fallback stay separate, switchable commits. The benchmark numbers were not re-run for this rebase. Llama-macOS was fast-forwarded to 0.49.0 (`6cb625b`) with no local commits; its engine target is now b12652, so the `build-app` pin was raised from 12375 to 12688 (`LLAMA_BUILD_NUMBER`, `LLAMA_BUILD_COMMIT` = this branch's head) to satisfy the app's `isInstalled` check and catalog gate. Every flag, route and subcommand the app uses still exists, so the app needs no source change.

**Rebase check (28148b5f06).** The branch was rebased from `ae6a7ad2c5` to `28148b5f06` (91 upstream commits, past b12776) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed. Five commits touch `ggml/src/ggml-metal/`. #33034 spreads the lanes of the short mat-vec kernel (K < 32, the weighted sum of Inkling 2 since #32855) over src1 rows; that kernel and row range differ from K3 (2-3 src1 rows of q4_K / q5_K with a full K) and H4 (2-64 rows of the NAX mat-mat), and both paths stay. K3 needed one adaptation: it named its kernels from `nr1 > 1`, and #33034 now makes `nr1 > 1` in the short path too, which would look for a `..._short_xr32` kernel that does not exist; the suffix is now built from `ggml_metal_op_mul_mat_xr_rows` only. #32942 reserves the top-k scratch only for short rows, #32947 commits the graph in chunks from one command buffer thread, and #33050 reverts the iPhone command-buffer increase (#31815); none of them touches the mat-mat, attention, MoE, residency or clear paths, so A1-A10, H3-H5 and S2 stay as they are. #30685 adds `fast_async_host_input` to the device caps and leaves it false for Metal, so `set_tensor` still goes through the path that marks a fresh buffer written and S2-a's skip stays correct. The remaining backend work is other backends, plus the scratch-reservation API for `graph_optimize` (#31898), which reserves scheduler compute buffers and does not replace the Metal-private extra buffers of A2 / A3 / I8 or the residency handling of S2-c. The shared non-Metal files are `common/chat.h` / `common/chat.cpp` (upstream #31564 changes the tool-choice parser and #32908 accepts boolean schema values; only the context line of this branch's `supports_reasoning_budget` moved), `tools/server/server-context.cpp` (#30997 retries the prompt cache restore in the scheduler; this branch's addition is in `get_meta`), `tests/test-backend-ops.cpp` (both sides add cases, no duplicates) and the Web UI, whose new commits (#32945, #32949, #33004, #33036 and the rest) do not touch the thinking-off path or `keepCacheThinkingOff`. No other source conflict occurred; only the base version and the commit hashes in this document needed to be updated. The benchmark numbers were not re-run for this rebase. Llama-macOS is already at upstream 0.49.0 (`6cb625b`) with no local commits and upstream has not moved since, so there is no app rebase; its engine target is b12652, so the `build-app` pin is raised from 12688 to 12779 (`LLAMA_BUILD_NUMBER`, `LLAMA_BUILD_COMMIT` = this branch's head) so the next build reports the new base. Every flag, preset key, route, subcommand, model status value and the `version` output format the app uses still exists, and the preset error message it parses is unchanged, so the app needs no source change.

**Rebase check (115deee8ec).** The branch was rebased from `28148b5f06` to `115deee8ec` (61 upstream commits, past b12839) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed. Four commits touch `ggml/src/ggml-metal/`. #28898 adds weight scales for FP8 / NVFP4 and applies them to the f32 result of MUL_MAT / MUL_MAT_ID in a separate pass; any fused path skips that pass, so the GLU -> mat-mat fusion of A5 now declines when the mat-mat carries a weight scale, the same guard #28898 adds to the MUL_MAT_ADD fusion (unscaled mat-mats, the measured case, still fuse). #33175 checks every node of a fused group for concurrency instead of only the last one, so the GLU group now also checks its gate / up sources; the check is stricter and needs no change here. #33217 makes the ADD-chain fusion independent of the batch size, and #32533 adds a BF16 src1 support check in `ggml_metal_supports_op`; neither touches a kernel measured here (A8 is BF16 weights with f32 activations, A6 is the BF16 K / V cache). The other 57 commits are server tests, chat parsing, the other backends (CUDA, HIP, SYCL, Vulkan, OpenCL, WebGPU, OpenVINO, Hexagon, zDNN), new model support (Inkling 2, DFlash2, bailingmoe3 and nvfp4 pass-through), the Web UI and CI; the only graph-level change that reaches this work is #30139 (recurrent states read in place), which passes the cache as the state tensor and changes no kernel of A4. The shared files are `tests/test-backend-ops.cpp` (both sides add cases, no duplicates), `common/chat.*` (no upstream change in the range) and `tools/server` (only its tests and README changed), and the Web UI settings lists and chat store (both sides add entries, in different functions), so the merge keeps both sides. The benchmark numbers were not re-run for this rebase. Llama-macOS was fast-forwarded from 0.49.0 (`6cb625b`) to `7d029fc` (8 upstream commits: downloads, GGUF metadata, Sentry hang reporting and catalog changes, none of which touches the engine), with no local commits; its engine target stays b12652 and its floor b11930, so the `build-app` pin is raised from 12779 to 12830, the newest build with prebuilt UI assets — the base build `b12840` and this branch's head build `b12885` are not in the HF bucket yet, and a pin above `b12830` would fail the UI download and embed the previous dist. Every flag, preset key, route, subcommand, model status value and the `version` output format the app uses still exists, and the preset error message it parses is unchanged, so the app needs no source change; as before, the UI-side changes of S1 only appear in a UI built from this tree with `LLAMA_BUILD_UI=ON`, which `build-app` does not do.

**Rebase check (f727eab9af).** The branch was rebased from `115deee8ec` to `f727eab9af` (125 upstream commits, past b12840) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed and the branch still has the same 23 code commits. Seven commits touch `ggml/src/ggml-metal/`. #33430 turns the weight scale of MUL_MAT / MUL_MAT_ID into a tail step of `ggml_metal_op_mul_mat` / `ggml_metal_op_mul_mat_id`, which both grew a wrapper around a new `_impl`; every hunk of ours inside the two functions moved into `_impl`, and that collides with A5b, which had introduced its own `ggml_metal_op_mul_mat_impl(ctx, idx, act_ready)`. A5b keeps its parameter as a third argument of the new `_impl`, the public wrapper passes `false`, and the GLU fusion keeps declining scaled matmuls (the guard already existed for #28898's pass), so the new `n_fuse == 1` assert of a scaled matmul holds. #33272 replaces the chip-name check of the tensor API with a Metal 4 / Apple10 family check; our separate `has_nax` probe (`kernel_nax_ok` in the library) is computed on top of it and needs no change, and future Apple10 silicon now enables the tensor path by default. #33534 removes the quantized FA kernel instantiations for head sizes that are not multiples of 32; H5 only instantiates 128/256/512 and its `kv_rows` path is unaffected. #32977 (a second pipeline cache lookup), #33226 (Taylor series for ELU / EXPM1 / XIELU), #33189 (soft_max and sum_rows with one thread per row for short rows) and #33178 (the FA bias API cleanup, whose only Metal touch is a `supports_op` rename) change no kernel of ours. The shared files are `tests/test-backend-ops.cpp` (both sides add `kv_rows` cases, no duplicates, so all four sets are kept), `common/chat.*` and `tools/server/server-context.cpp` (clean merges) and the Web UI (both sides add settings in different places). The benchmark numbers were not re-run for this rebase. Llama-macOS was fast-forwarded from `7d029fc` to `db73a59` (8 upstream commits; the only engine-facing one raises the pinned engine from b12652 to b12826, floor b11930 unchanged) with no local commits, so there is nothing to rebase on the app side; every flag, preset key, route, subcommand, model status value and the `version` output format it uses still exists, and the preset error message it parses is unchanged, so the app needs no source change. The `build-app` pin stays at 12830 (>= the app's b12826 target, and the newest build with prebuilt UI assets).

**Rebase check (a274a3948f).** The branch was rebased from `f727eab9af` to `a274a3948f` (27 upstream commits, to b12992) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed and the branch still has the same 23 code commits. One commit touches `ggml/src/ggml-metal/`: #33608 supports BF16 K/V in the flash attention kernels and fixes the `kv_rows` partial chunks. It changes `fa_aux.metal`, `fa_common.metal`, the `fa_vec_*` kernels and the flash attention dispatch, but not the NAX tensor kernel of A1 or the NAX mat-mat kernels, so A1-A3, A5, A5b, A7-A10 and I8 keep their kernels. It overlaps A6 and H3/H5 in the dispatcher: upstream replaced the `use_kv_f16` helper with a single K/V type (`ggml_metal_op_flash_attn_ext_kv_type`, `_dequant_kv`) that a BF16 cache keeps through the row gather, and sizes the pad buffer per q slice instead of per cache stream. A6's BF16 pipeline name still follows the type the kernel actually reads (the cache type for the packed GQA kernel, F16 for a dequantized copy), and H3/H5 turn `dequant_kv` off for the GQA path so the packed kernel reads the cache as stored; the gather path that the GQA kernel does not take is upstream's, unchanged. A10 keeps its rule: #33608 moves the O accumulator of the BF16 prefill kernels to bfloat in the 8x8 / vec path, not in the tensor-API kernel that A10 defers to for head size 512. The other 26 commits are server, Web UI, model, Hexagon, OpenCL, CUDA, gguf-py and version-bump work; the only shared non-Metal file is `ui/apps/chat/src/lib/stores/chat/index.svelte.ts`, where #33328 adds the archive-on-write lines and S1 adds the zero-budget branch in a different function, so the merge keeps both and the thinking-off path itself is untouched. Two source conflicts occurred, both in `ggml-metal-ops.cpp`: A1's NAX pipeline selection against the new `kv_type` argument of the tensor pipeline, and H3/H5's `use_kv_f16` against `kv_type`; both were resolved by keeping upstream's `kv_type` semantics and layering the NAX / GQA selection on top. The benchmark numbers were not re-run for this rebase. Llama-macOS was fast-forwarded from `db73a59` to `57b0e43` (2 upstream commits: the engine pin raised from b12826 to b12970, and a Delete-confirmation fix), with no local commits, so there is nothing to rebase on the app side; every flag, preset key, route, subcommand, model status value and the `version` output format it uses still exists, so the app needs no source change. The `build-app` pin is raised from 12830 to 12970, the app's new target.

**Rebase check (6e782a1e67).** The branch was rebased from `a274a3948f` to `6e782a1e67` (101 upstream commits, to b13085) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed and the branch still has the same 23 code commits. Ten commits touch `ggml/src/ggml-metal/`. #33533 adds native F8_E4M3 support to MUL_MAT, MUL_MAT_ID, GET_ROWS, CPY, ADD and FLASH_ATTN_EXT, and its follow-ups (#33999 dequant tuning, #33990 sparse FA, #34025 `kv_rows` FA and #33911 the lightning indexer) only extend that F8 path; none of our NAX kernels gains an F8 variant, so this is a new type next to our work, not a duplicate of it. It does touch the same type lists and support checks as A9 (NVFP4 / TQ1_0), and the merge keeps upstream's F8 entries next to our TQ1_0 entries in every list; `GET_ROWS` now accepts both. It also refactors the MMA support predicate into `ggml_metal_op_mul_mat_mma_type_supported(op)` with an added source alignment check; H4's NAX few-row routing keeps working on the stricter helper. #33917 adds a direct tensor `mul_mm` path for F16/BF16 src0 that wraps src0 in a device tensor and drops the threadgroup staging, which is a different row/type range from A2 (f32 activations converted for quantized weights) and from A8 (BF16 weights dequantized to f16 for the NAX kernel from 1024 rows), so both stay; the one interaction is that F16 weights now use upstream's direct kernel, while A2 still converts their activations below the NAX threshold, and that is left to a future A/B instead of being removed unmeasured. #33887 fixes the `kv_rows` extra buffer sizing (`ggml_row_size` instead of `ggml_type_size`) and skips the gathered rows on the vec path; #33915 and #33978 skip the F16 dequant scratch for non-quantized and for sparse KV. H3/H5 already turn `dequant_kv` off on the sparse and GQA paths and the GQA kernel reads the rows as stored, so the dispatcher stays layered on upstream's helpers and needs no change. Three source conflicts occurred: M1 (`ggml-metal-device.m`, upstream moved `GGML_OP_SET` after `CPY/DUP/CONT` while M1 adds the `has_tensor` argument to `ggml_metal_op_mul_mat_id_use_mm`), M2 (`mul_mm_tensor.metal`, our redundant `#ifdef GGML_METAL_HAS_TENSOR` cleanup against upstream's new F8 BF16 instantiation) and A9 (`ggml-metal-common.cpp`, `ggml-metal-device.m` and `mul_mm.metal`, both sides add types to the same lists). All were resolved by keeping both sides. The non-Metal overlap is the Web UI settings constants (upstream #34000 renames a constant, S1's added key stays) and a clean merge in `common/chat.*` / `server-context.cpp`; `common/arg.cpp` is untouched. Patch-id comparison: 16 of the 23 code commits are byte-identical, A2, I8, S1 and H4 differ only in a context line, and M1, M2 and A9 carry the conflict resolutions. The benchmark numbers were not re-run for this rebase. Llama-macOS is already at its upstream HEAD (`57b0e43`, 0 commits behind, no local commits), so there is nothing to rebase there: every flag the app passes, the `/models` routes and status values, the preset keys and the `version` output it parses are unchanged, so the app needs no source change. The branch is based on b13085, while `build-app` builds with 12970 (the app's target, and the newest build with prebuilt UI assets), so the app accepts the local binary without a source change.

**Rebase check (d264076740).** The branch was rebased from `6e782a1e67` to `d264076740` (26 upstream commits; no release tag points at it yet, the newest b13093 still points at `6e782a1e67`) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed and the branch still has the same 23 code commits. All 26 patches re-applied byte-identically (range-diff: 26 of 26 equal), with no conflict. Two commits touch `ggml/src/ggml-metal/`: #34108 requires each elided intermediate of a fused NORM chain to have exactly one use, a guard inside `ggml_metal_fusion_check_norm` for the NORM fusions only; our GLU_MUL_MAT fusion (A5b's SWIGLU) has its own check and is unaffected. #33974 fixes ARGMAX returning -1 on all-neg-inf rows in `misc.metal` and notes the tie-breaking in `ggml.h`; it is not a kernel measured here. The one interaction worth noting is #34106 (common): freed state blobs are allocated with mmap on Apple platforms so munmap returns the pages at once — that complements the no-zero-fill change (ours skips the pages touched at load, upstream returns the pages after a free), so both stay. The other 23 commits are OpenVINO, Hexagon, SYCL, CUDA (GDN prolog fusion, MMQ stream-k, fusion overlap checks), Vulkan (rope alignment, PowerVR, mul_mat_vec dequant), server (#34101 checkpoint thinning, #33948 Anthropic text-block normalization), Web UI (#34107 browser tools with `--agent`, #34091 MCP built-in, #34112 tools extension point, #33750 chained tool results), model (qwen2vl RMS epsilon, qwen4exp fused QKV), RPC, gguf-py, convert and labels work; none touches a measured kernel. The benchmark numbers were not re-run for this rebase; a smoke build of `llama-server` with Metal on passes. Llama-macOS is already at its upstream HEAD (`57b0e43`, 0 commits behind, no local commits) and upstream has no new app commits, so there is nothing to rebase there: the app does not read `/props` at all, the `--agent` flag it passes still exists (#34107 keeps it and demotes `--ui-agent` to a deprecated no-op, which the app never used), and every other flag, route, preset key and status value is unchanged, so the app needs no source change.

**Rebase check (afb8137653).** The branch was rebased from `d264076740` to `afb8137653` (3 upstream commits, to b13119; no release tag points at `afb8137653` yet, the newest b13119 still points at `d264076740`) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed and the branch still has the same 23 code commits. All 27 patches re-applied byte-identically (range-diff: 27 of 27 equal), with no conflict. The three commits are Vulkan only — #33170 (expert selection in topk_moe), #33784 (the large tile for the i-quant and K-quant matmul on GCN) and #33710 (the SIGMOID -> SCALE -> hc_post chain of qwen4exp) — and no file under `ggml/src/ggml-metal/` is touched, so no kernel measured here changes and the Metal-side switches stay valid. The only shared file is `tests/test-backend-ops.cpp`: upstream adds the `gate_prescaled` variants to `test_dsv4_hc_post`, while this branch adds `test_glu_mul_mat` and the `MUL_MAT` / `MUL_MAT_ID` / `FLASH_ATTN_EXT` cases, in different structs, so the merge keeps both. The benchmark numbers were not re-run for this rebase. Llama-macOS is already at its upstream HEAD (`57b0e43`, 0 commits behind, no local commits) and upstream has no new app commits, so there is nothing to rebase there: its engine target is still b12970 and the `build-app` pin already reports 12970, so the app needs no source change.

**Rebase check (c09e86b49d).** The branch was rebased from `afb8137653` to `c09e86b49d` (4 upstream commits, to b13119; no release tag points at `c09e86b49d` yet, the newest b13119 still points at `d264076740`) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed and the branch still has the same 23 code commits. All 28 patches re-applied byte-identically (range-diff: 28 of 28 equal), with no conflict. The four commits touch no file under `ggml/src/ggml-metal/`: #33146 attaches the images, audio, video and PDF picked with an @ mention in the Web UI, #34052 fuses the hyper-connection pre and post weights in CUDA for deepseek4 and glm5-next, #34178 includes Hugging Face sharing in every UI build (Docker, CI and the build flag), and #34182 keeps the new chat greeting from being selected; none of them changes a kernel measured here or a server interface. The only shared file is `tests/test-backend-ops.cpp`: #34052 adds the hyper-connection weight-fusion cases (`test_dsv4_hc_weights`) next to `test_dsv4_hc_post`, while this branch adds `test_glu_mul_mat` and the `MUL_MAT` / `MUL_MAT_ID` / `FLASH_ATTN_EXT` cases, in different structs, so the merge keeps both. The benchmark numbers were not re-run for this rebase. Llama-macOS is already at its upstream HEAD (`57b0e43`, 0 commits behind, no local commits) and upstream has no new app commits, so there is nothing to rebase there: every flag the app passes, the `/models` routes and status values, the preset keys, the `version` output it parses and the preset error message it reads are unchanged, so the app needs no source change.

**Rebase check (c0c90515ab).** The branch was rebased from `c09e86b49d` to `c0c90515ab` (108 upstream commits, to b13234, past the b13177 / b13178 / b13186 / b13190 and b13209 release tags) and checked commit by commit: none of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, and none makes one unnecessary, so no change was removed and the branch still has the same 23 code commits. All 29 patches re-applied byte-identically (range-diff: 29 of 29 equal), with no conflict, but one of them had to be rewritten: H4's row gate asks `ggml_metal_mul_mv_mma_type_supported()`, which upstream #33533 (already in the previous base) had extended with F8_E4M3, while the few-row kernels are instantiated through `NAX_QTYPES`, which has no F8_E4M3 entry — an F8_E4M3 matrix with 9 to 64 src1 rows asked for a kernel that does not exist and aborted in `ggml_metal_encoder_set_pipeline()`. H4 now keeps F8_E4M3 on the MMA path (one guard in `ggml_metal_op_mul_mat_mv_nax_mr()`); the other 28 patches are unchanged. The 108 commits touch `ggml/src/ggml-metal/` in one place only — #34164 (the qwen4exp PLE conv moves to `ggml_conv_2d_dw_direct`, and Metal gains BF16 for CONV_2D_DW in `conv.metal`, its `supports_op` and two assertions) — a different op, so no kernel measured here changes; the rest is OpenCL / Vulkan / CUDA / Hexagon / SYCL / ZenDNN work, model, vocab, mtmd and Web UI changes, and two allocation changes that keep the memory accounting (#34398 grows the scheduler in place, #33256 gives every split its own host weight copy). Also in range: #33007 builds the qwen4exp QSA selection as K/V row lists, but probes it with `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` and therefore leaves Metal on the mask path — the per-sequence row lists H3/H5 use are unchanged — and #31489 / #34328 / #34351 move the service mode into `server-models.cpp`, away from the `/props` meta that carries the zero-budget capability. The shared files keep both sides: `tests/test-backend-ops.cpp` (13 upstream commits add CUDA, Vulkan, SYCL and qwen4exp cases; this branch adds `test_glu_mul_mat`, the MUL_MAT / MUL_MAT_ID / FLASH_ATTN_EXT cases and its kv_rows case in different structs), the Web UI settings registry (three upstream commits touch other entries; the `keepCacheThinkingOff` entry and its key are untouched) and `common/chat.cpp` (#34034 adds the ASR prompt helper and #32033 the continuation marking, neither on the `common_chat_templates_apply` path the capability probe walks; `common/chat.h` is unchanged). The incremental `build-app` build of `llama-cli` and `llama-server` passes; the benchmark numbers were not re-run. Llama-macOS was fast-forwarded from `57b0e43` to `a369335` (14 upstream commits: Menu / ItemView / Settings / notification refactors, the exact `llama` name in `reclaimPort`, and the loopback plus version-resolution cleanup; no local commits), so there is nothing to rebase on the app side: the app only compares the engine against a lower bound, so a newer build is used as-is, and every flag, route, preset key, version format, environment variable and the preset error message the app uses is unchanged, so it needs no source change.

**Rebase check (60b2c97401).** The branch was rebased from `c0c90515ab` to `60b2c97401` (195 upstream commits; 650 after `28148b5f06`) and checked commit by commit. None of the upstream changes duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, so no optimization commit was removed and the branch still has the same 23 code commits. All code commits keep their added and removed lines except A9; A5 only moved its test helper into upstream's rewritten test layout (H4 registers it), and S1's UI change and H3/H5 appear in range-diff because their upstream context changed, not because their changes changed. The last two of the 195 commits, #33281 (WebGPU RWKV_WKV7) and #35002 (CI worker counts), touch no file in our paths.

Two commits needed adaptation:

- **A9 (rewritten).** Upstream #29672 adds `PTQ1_0`, another ternary type at group 128, and explicitly rejects it in the Metal `MUL_MAT`/`GET_ROWS` gates. TQ1_0 is still unsupported upstream, so A9 keeps its native Metal support but now rejects `PTQ1_0` in the same two gates. The old A9 also put NVFP4 back into the legacy small-batch mat-vec path; upstream #32825 deliberately skips that path for NVFP4 because it is 17-59% slower than the generic kernel there, so that line is removed. NVFP4's base Metal paths remain upstream-owned; the remaining NVFP4 lines only put it into this branch's own NAX mat-mat/few-row paths. The commit message now describes this instead of claiming that upstream still lacks NVFP4.
- **A5 (test replay only).** Upstream replaced the old `test_mul_mat_add` region with generic epilogue and branch tests. A5's `test_glu_mul_mat` helper, later registered by H4, is kept next to the new tests; the production diff is unchanged.

The 195 upstream commits touch `ggml/src/ggml-metal/` in seven commits, none of which duplicates our kernels:

- `77e37107f8` #33024 allows MUL_MAT/MUL_MAT_ID to write BF16 results on CPU/CUDA, and makes Metal reject non-F32 results; A2/A3/H4 keep their F32 output contract.
- `dc93509adb` #29672 adds PTQ1_0 (handled above).
- `1c67757a49` #33624 fixes circular PAD wrap-around in `misc.metal`, a different op.
- `c873d177e1` #34789 fixes the upstream `kv_rows` gather for head sizes that are not multiples of 16. H3/H5's own NAX GQA read path uses head sizes 128-512 and remains independent; both changes are kept.
- `3f4c934b95` #34215 adds BF16 SSM_CONV and GDN inputs on CPU/CUDA and makes Metal accept only F32 inputs; A4's 4-lane GDN stays F32-only.
- `3f380df209` #34283 adds BF16 destination support to im2col, a different op.
- `b8d32bd4fb` #34985 changes the Metal dependency check to treat touching half-open memory ranges as non-overlapping; it does not change the byte overlap that guards A5's in-place fusion.

Also in range: #34973 (`4fd791031e`) enables Gate/Up/Swiglu fusion in `llama-moe-cache` by ordering the expert lookups; it complements A5's Metal NAX SWIGLU-to-down-projection fusion rather than replacing it. The Web UI settings refactors (#34115, #34924) leave `keepCacheThinkingOff` and its entry intact, and the chat-store changes (#34024, #33891) still leave S1's zero-budget branch reading `currentConfig` and setting `thinkingBudgetTokens = 0`. Server/common changes (#31638, #34560, #32303, #33987, #34579) do not touch S1's `/props` capability probe or its fallback path. All shared files merge without losing our additions.

Llama-macOS was rebased from `a3693358f4` to `2906a403ef` (5 upstream commits, 0 local commits). Its only engine-facing change, #166, authenticates the app's own HTTP requests with launch credentials from `--api-key`/`--api-key-file` or the matching environment variables; llama.cpp already supports `Authorization: Bearer` for these routes and the range changes no auth middleware. The app still calls system `llama serve` and `llama fit-params -m ... -c ... -fitp on`; all flags it passes, the 11 preset keys, `/models` routes and `status.value`/`status.failed` fields, the `version: ... (build N, commit ...)` format, and the preset rejection message are unchanged. No app source change is required. The other four app commits (#163-#165, #167) only fix cache/download concurrency and scan ownership. Two non-blocking notes: the app's quant-name table predates upstream's new PTQ1_0 and its unanchored regex would display a PTQ1_0 filename as TQ1_0; #166 also does not add auth to the HTML request builder's fetch calls. Both are follow-ups for new formats/auxiliary surfaces, not regressions in existing engine compatibility. The benchmark numbers and tests were not re-run for this rebase.

**Rebase check (80d05b1e63).** The branch was rebased from `60b2c97401` to `80d05b1e63` (117 upstream commits; 767 after `28148b5f06`, 9 commits past the b13537 tag) and checked commit by commit. Five commits touch `ggml/src/ggml-metal/`:

- `8f504eec6c` #35093 adds TQ1_0 ternary matmul support across Metal: `dequantize_tq1_0`, the generic `mul_mv` / `mul_mv_id` kernels, legacy and tensor `mul_mm` / `mul_mm_id` instantiations (including the `prec_bf16` id variants) and the TQ1_0 support gate. Those paths are now upstream-owned, so A9 was rewritten into commit `09735e2f7c4d` (`+12 / -4`): its duplicate local `dequantize_tq1_0`, `N_R0_TQ1_0` (now upstream's 4), generic `mul_mv` implementation and generic `mul_mm` / `mul_mm_tensor` registrations were deleted. A9 keeps only what upstream still does not cover: TQ1_0 in this branch's few-row MMA/NAX kernels, the NAX mat-mat and Metal `GET_ROWS`, plus NVFP4 in the branch's own NAX mat-mat and few-row routing. Upstream #35093 does not touch `GET_ROWS` (it still rejects TQ1_0), so that local support remains necessary. The commit message was updated to say this.
- `5ceda6dfc4` #33989 adds BF16 support to elementwise, RMS_NORM, ROPE, SET_ROWS and copy operators and allows BF16 in the norm-chain fusion. It does not change `mul_mm*`, the flash attention kernels or the GDN kernel, so A1-A10, I8, H4, H3/H5 and K3 stay. A5's GLU fusion still requires F32 input/output and does not take BF16.
- `e3f4539a85` #34822 speeds up k-quant `MUL_MAT_ID` mat-vec by giving each simdgroup more rows and adding a two-row-group q5_K path for K = 512. That is the MoE/id dispatch, not K3's dense q4_K/q5_K cross-row mat-vec, so both stay; the one adjacent hunk in `mul_mv.metal` was merged keeping upstream's `kernel_mul_mv_q5_K_f32_rg_impl` and RG=1 wrapper next to K3's `_xr` kernels, with no change to K3's algorithm. M1 and M2 are complementary to this speed-up, and their thresholds may be worth re-measuring later.
- `fae5626b73` #34426 copies transposed sources in 32x32 tiles for CPY and adds F16<->BF16 copy support; it is a different op. The new CPY path goes through the same buffer-id function that marks an S2-a buffer written, so the skip remains safe.
- `15a95b76b1` #35121 tightens the `CONV_TRANSPOSE_1D` support check for contiguous inputs; it does not affect our ops.

The test suite was split by `ef5421c58d` #35075: `tests/test-backend-ops.cpp` became `tests/test-backend-ops/{main,common,gemm,conv,attention,recurrent,fusion,other,example}.cpp` plus `common.h`. This branch's test additions were replayed into the new layout: `test_glu_mul_mat` (from A5, registered by H4) is in `fusion.cpp`, H4's large-batch and few-row `test_mul_mat` cases are in `gemm.cpp`, M1's token-tile comment is in `gemm.cpp`, and H3/H5's two `kv_rows` cases are in `attention.cpp`. No test was duplicated or dropped and the old file was not restored.

The remaining 111 upstream commits are other backends, model/vocab/mtmd support, server/CLI, UI and CI; none duplicates or makes unnecessary any of the other retained optimizations. In particular, #26460 (re-create the KV cache when flash attention resolves to disabled) is an internal layout fix and is complementary to S2-a, not a replacement; #34318 (`--moe-cache-fit`) is opt-in and does not touch our flags. #35112 retires four display settings (`alwaysShowMessageStats`, `fullHeightBlocks`, `renderThinkingAsMarkdown`, `renderUserContentAsMarkdown`) but keeps `keepCacheThinkingOff` and its registry entry; the retired-keys migration does not touch it. `common/chat.*` is unchanged in this range and the `/props` `chat_template_caps.supports_reasoning_budget` probe of S1-fallback still works: server code still requires thinking end tags for a reasoning budget, and `server_context::get_meta()` remains the `/props` path. `tests/test-backend-ops` was not run; the incremental Metal build of `llama-cli` and `llama-server` passes and the split `test-backend-ops` target compiles (compile only).

Llama-macOS is already at its upstream `main` HEAD `2906a403ef` (0 behind, no local commits, clean), so there is nothing to rebase or push there. Its engine contract still holds: `llama serve`, `llama fit-params` and `llama version`, every flag it passes, the 11 preset keys, `/models` routes and `status.value`/`status.failed` fields, the `version` output format and the preset rejection message are unchanged. #34350 (`llama serve` service mode) keeps the foreground preset-router path when no model argument is passed, which is how the app launches it; #166's launch-credential authentication remains. No app source change is required. The pre-existing non-blocking note remains: the app's quant-name table does not know PTQ1_0 and displays it as TQ1_0; TQ1_0 itself is already in the table and this round does not support PTQ1_0 in Metal, so this is left as a follow-up.

**Rebase check (525dba5653).** The branch was rebased from `80d05b1e63` to `525dba5653` (173 upstream commits, to tag b13719; 940 commits after `28148b5f06`) and checked commit by commit. No upstream change duplicates or replaces one of the 22 performance changes or the zero-budget fallback of S1, so no optimization was removed and the branch still has the same 23 code commits (33 commits with the 10 documentation commits). Four upstream changes required adapting our code, all folded into the relevant optimization commits:

- #35659 (`0dc183905788`) turns misaligned `mul_mm` / `mul_mm_id` matrix loads into a guarded element-wise fallback (`ggml_metal_mul_mm_is_aligned`, `bc_inp`). A2 (`e6ae6e8ebdf1`) and M1 keep the upstream alignment condition and drop the comments upstream deleted. A3 (`1ff527f7a0d8a`) and H4 (`9f84a1c285a1`) now also require `ggml_metal_mul_mm_is_aligned(src0)` before taking their custom NAX mat-mat / few-row kernels, because those bypass the generic pipeline; unaligned views stay on the generic element-wise path. The helper is exported from `ggml-metal-device.h` for the shared selection code. M2 uses the generic `mul_mm_id` pipeline and inherits the guard. The same audit covers the internal buffers: the extra f16 / int8 buffers now start at `GGML_PAD(ggml_nbytes(op), 32)` through `ggml_metal_op_mul_mat_extra_offset` (the F32 result can have an odd element count and leave them only 4-byte aligned); A2 allocates the padding, and A3 and I8 (`ab0a6ac3fab0`) offset the dequantized weights and the int8 operands from it. A5 (`b6f5553fec73`) also requires both gate and up data pointers to be 16-byte aligned for its int8 fused reads, and H4 requires `src1->data` to be 16-byte aligned for its float4 activation loads.
- #35077 (`4aec11771dac`) wraps the upstream BF16 tensor FA instances in `#if defined(GGML_METAL_HAS_BF16)`. A6 (`a6d99b32edc3`) and H3 (`63e30c7c2922`) now guard the bfloat `fa_nax_kv4` overload, the `fa_nax_kv_is_q` trait and every NAX / GQA bfloat instance the same way, so `fa_tensor.metal` compiles and the Metal backend initializes where BF16 is disabled (Llama-macOS sets `GGML_METAL_BF16_DISABLE=1` on macOS older than 26). H3 still adds the GQA bfloat dk512 / dk576 instances back after A10, now inside the guard; A10 still keeps BF16 head size >= 512 prefill on the tensor kernel.
- #34944 (`fea8bb72b5dc`) makes `GGML_OP_GLU` eligible for in-place allocation. The existing Metal alloc dep keeps gate and up alive until the fused GLU + MUL_MAT, so the fused fast path still has its own result buffer; in addition A5 now checks in FULL mode that the GLU result does not alias either input, and otherwise falls back to the generic GLU and matmul. A5b's placement of the activations in the GLU result buffer is unchanged.
- #34174 (`20dfac56581d`) adds the opt-in mapped-file sparse KV cache (`--kv-offload-dir`), whose clear truncates the file to zero. S2-a (`2473003ae44e`) keeps `llama_memory_clear(..., true)` when `params.kv_offload_dir` is set and only skips the wipe (`false`) for the other caches, so the warmup K/V of the mapped file follow the upstream zero-fill contract.

The replay stopped on A2 and M1 (both next to #35659's deleted comments and alignment helper), and the folded guards and offset helper met adjacent conflicts in device.h, ops.h, ops.cpp, ggml-metal.cpp and fa_tensor.metal (A3, A8, A3b, A7, A10 and H3); all were resolved keeping both the upstream semantics and our guards. A7, A8 and A10 keep their own logic; only the placement around the BF16 guard changed. The remaining overlaps do not require a change: the #35332 (`12e4ac331a5de`) chat parser refactor keeps `thinking_end_tags` and the `common_chat_templates_apply` probe used by S1's `/props` fallback; #35675 removes the Default reasoning option from the UI, but `resolveReasoningEffort` still returns OFF for OFF and the `keepCacheThinkingOff` path and zero-budget fallback remain applicable; #35777 only resets the completion id in the chat store; #34944's CUDA part only changes fusion allocation and #26468 (softmax sweeps) is CPU-only, so neither changes a measured Metal kernel. The other upstream commits are other backends, models / vocab / mtmd, server / UI / CI and do not overlap our paths. A white-box `GGML_METAL_MM_F16_ACT_DISABLE=1` / `GGML_METAL_MM_NAX_DISABLE=1` test was not run; the incremental `build-app` build of `llama-cli` and `llama-server` passes, and no test suite, benchmark or Metal shader run was repeated.

Llama-macOS was fast-forwarded from `2906a403ef` to `bfeef47117` (8 upstream commits, 0 local commits, clean), with no rebase needed. The eight commits are the port-owned-service fix, the engine pin raised to b13499, 512k / 1M context tiers, ignore-rule cleanup, accepting extra `fit-params` columns, reporting failed downloads only when unrecoverable, pausing the app-hang check during the launch scan and defaulting chat models to 32k context. Its engine pin is b13499 (already an ancestor of `525dba5653`) and its floor is b11930; the rebased engine is b13719 and the app only compares against the target and floor lower bounds. Every flag it passes (`--models-preset`, `--models-max`, `--models-memory-margin`, `--fit-target`, `--sleep-idle-seconds`, `--spec-default`, `--agent`, `--host`, `--port`, `--path`, `--log-file`), its subcommands (`serve`, `fit-params`, `version`), the `/models` routes and `status.value` / `status.failed` fields, the 11 preset keys, the `version` output format and the preset error message still exist and are unchanged, so the app needs no source change and has nothing to push.


**Rebase check (b13733+2, fd36a77cf9f29).** The branch was rebased from `3aac6b7107c80` to `fd36a77cf9f29` (7 upstream commits, 956 after `28148b5f06`) and checked commit by commit: all 36 earlier commits re-applied with equivalent patches (range-diff 36/36 identical). None of the seven upstream commits touches `ggml/src/ggml-metal/`. The range contains Vulkan IQ mat-vec formats (#34121), SYCL DPAS decode K/V staging (#34832), CUDA strided batched GEMM / skinny-matrix / nvcc workaround changes (#35989, #36014, #36042), opt-in BF16 activations (#33975) and the sampling top-k fast path (#32458). #33975 adds `--act-type bf16` (default F32); on Metal the existing `supports_op` contract requires an F32 `MUL_MAT` output, so the activation-type resolver falls back to F32 and does not replace or alter A2/A3/A8/A10 on the default path. The only overlapping paths are `common/common.cpp` and `tests/test-backend-ops/attention.cpp` / `gemm.cpp`, with disjoint hunks; no local optimization was removed or rewritten. Llama-macOS stayed at `bfeef47117` (`origin/main`, 0 local commits); its `serve` / `fit-params` / `version` contract, flags, 11 preset keys, `/models` routes and status fields, version format and preset error message are unchanged, and the app does not pass the new opt-in flag, so it needs no source change and has nothing to push. Tests, benchmarks and a Metal shader run were not repeated.

**Rebase check (b13728).** The branch was rebased from `525dba5653` to `b13728` (`3aac6b7107c80`, 9 upstream commits, 949 after `28148b5f06`) and checked commit by commit: all 33 earlier commits re-applied with equivalent patches (range-diff 33/33 equivalent). None of the nine upstream commits touches `ggml/src/ggml-metal/`; the range contains SYCL and OpenCL work, the Vulkan GATED_DELTA_NET reduction, granite model changes, one `--moe-cache-fit` fix in `common`, an attention test and a SYCL documentation line. Two follow-up fixes were added. `6a11902ec0495` removes the unguarded duplicate explicit instantiation of the BF16 dk512 NAX flash-attention kernel; the instance inside `GGML_METAL_HAS_BF16` remains. `3183a8df69424` routes **pending-token replay** of GATED_DELTA_NET to the upstream 32-lane kernel (`ggml_metal_op_gated_delta_net_use_lpr()` returns false when `op->src[6] != nullptr`); A4's 4-lane kernel had produced wrong recurrent state when MTP rejected drafts and the pending tokens were replayed.

The MTP regression was measured on Qwen4-35B-A3B Q8_0 with the external Qwen4 MTP sidecar and mmproj, 4×16K server, MTP on (macOS 27.4). Before the fix, after the first request, draft acceptance fell to 0/507 and novel/echo decode to 42.2/42.3 t/s (8K TTFT 3.905 s, 4-way 102.8 t/s). With the fix, a full run measured novel/echo 86.0/123.7 t/s, 8K TTFT 3.909 s and 4-way 152.8 t/s; draft acceptance was about 127/255 for novel and 166/177 for echo. Direct prefill with the same build and model (single-slot 128K ladder) was 2,216/2,038/1,830/1,741 t/s at 2K/8K/32K/64K, +8.3% / +10.8% / +5.1% / +8.8% over clean b13728. These are service-level measurements and replace none of the older tables below, which were not re-run on b13728; `test-backend-ops` and perplexity/KL were not run for this follow-up. On this machine the branch's unified `llama` executable (build number 13728) was installed for Llama.app 0.52.0 as its external engine; the app's managed engine remains b13499. The `llama-server` and unified `llama` builds pass.

## 5. Candidates found by research

Sources: MLX (steel attention / gemm NAX kernels, the `gated_delta` kernels, `gather_qmm`), oMLX 0.7.1, uzu, BaseRT, MTPLX, dflash-mlx, mlx-dspark, vllm-mlx, mlx-vlm, FastVLM, llama.cpp's own CUDA backend (MMQ), and llama.cpp's server and Web UI code.

| Area | Candidate | Source | Outcome |
|---|---|---|---|
| Prefill attention | Register-resident NAX flash attention | MLX `steel_attention_nax` | kept (A1) |
| Prefill mat-mul | Half activations for the tensor mat-mat | own | kept (A2) |
| Prefill mat-mul | Register-resident NAX mat-mat, split-K for long K | MLX `steel_gemm_fused_nax` / split-K | kept (A3) |
| Prefill GDN | Fewer lanes per state row in the recurrence | oMLX `gated_delta_pipelined` | kept (A4) |
| Prefill mat-mul | INT8 activation mat-mat | CUDA MMQ, uzu, oMLX oq_a8 | kept (I8) |
| Prefill | Activations written directly in the input format of the next mat-mat | own | kept (A5) |
| Multi-turn cache | Turning thinking off does not change the rendered prompt | own | kept (S1) |
| Start-up | No zero-fill of fresh KV / recurrent state at load | own | kept (S2-a) |
| Start-up | First residency request in the background | own | kept (S2-c) |
| Concurrency / speculative | Cross-row mat-vec for 2-3 rows | own | kept (K3) |
| Short prompts | No f16 activation conversion for small batches | follow-up of A2 | kept (A2 gate) |
| Speculative / long context | Query heads sharing a KV head packed into one NAX attention tile | idea of MLX multi-row attention, own | kept (H3) |
| Concurrency / speculative / short prompts | Mat-mul on NAX for 2-64 rows, one kernel for every format | own, on top of upstream few-row MMA | kept (H4) |
| MoE small batches | Threshold of the MoE mat-mat | own | kept (M1) |
| MoE prefill | More entries per tile, fewer dequantizations of the expert weights | idea of MLX `gather_qmm`'s per-expert segments | kept (M2) |

Out of scope: KV quantization (turboquant), GPU sampling, MTL4 command encoding, media caching.

## 6. Per-change results and selection

The per-change and kernel figures of sections 6.1-6.5 were measured on Qwen3.8-27B and gemma-4-26B-A4B before the end-to-end numbers of sections 3.1 / 3.2; the rows of the Qwen MoE models in section 6.2 were measured together with section 3.3.

Selection rule: a single-change gain above 1.5% in a consistent direction over several rounds, except for changes that are a prerequisite of another significant optimization.

### 6.1 Prefill, dense model (Qwen3.8-27B Q5_K_M, llama-bench `-fa 1 -ub 2048`, pp2048 at 8k context)

"Alone" = only this change on, everything else off (A3 needs A2; I8 needs A2 and A3; A5 needs A3). "Leave-one-out" = all on except this one. Forward and reverse rounds, mean of the per-round ratios.

| # | Alone (vs all off) | Leave-one-out |
|---|---|---|
| A1 | +4.5% | +3.5% |
| A2 | +12.1% | (prerequisite of A3/I8) |
| A3 | +10.9% on top of A2 | (prerequisite of I8) |
| A4 | +1.8% | +3.4% |
| I8 | +26.2% on top of A2+A3 | +32.2% |
| A5 | +0.4% on top of A2+A3 | +2.7% |
| **All on** | **1.73x upstream** | |

A4 alone gives only +1.8% but +3.4% in the full combination: once everything else is faster, GDN takes a larger share of the time. Likewise A5.

Kernel level (interleaved A/B in one process, 2048 rows):
- A1: flash attention q2048 x kv8192 21.6 -> 11.8 ms, kv32768 100 -> 55 ms (vs the upstream tensor-API kernel).
- A3: f16 GEMM 17408x5120 7.1 -> 6.1 ms (59.7 TFLOP/s, on par with MLX's dense f16 NAX gemm); quantized formats +8-17% on gate/up shapes, +15-22% on the down shape (K = 17408, split-K).
- A4: GDN per 2048 tokens 192 -> 97 ms.
- I8: per mat-mat the int8 path is 1.3x the f16 NAX path (raw int8 NAX throughput is 2.1x f16).

### 6.2 Attention structures and MoE (the extensions of A1 / H3, M1, M2)

| Change | Model | Effect (on vs off) |
|---|---|---|
| A1 extended to head size 512 | gemma-4-26B-A4B | pp2048 @0 / @8k / @32k: +0.4% / +3.4% / +12% |
| H3 (decode, 2k / 8k / 16k / 32k) | Qwen3.8-27B (6 query heads per KV head) | +5% / +3% / +6% / +8% |
| | gemma-4-26B-A4B (8) | +1.5% / +6% / +9% / +18% |
| H3 (a step of 4 tokens, i.e. speculative verify) | Qwen / gemma | +6% to +55% (2k-32k), 1.2-2.0x at 32k |
| M1 (a step of 16 / 20 / 24 / 28 tokens) | gemma-4-26B-A4B | +6% / +14% / +23% / +30% |
| M2 (pp1024 / pp2048 / pp4096 / pp2048 @8k, `-ub 2048`, tiles of 64 vs 32) | gemma-4-26B-A4B | 0 / +4.5% / +5-9% / +3-4% |
| | gpt-oss-20b MXFP4 | +24% / +29% / +37% / +18% |
| M1 (a step of 16 / 24 tokens, depth 0 / 8k) | Qwen3.6-35B-A3B | 16: -1% / +1%; 24: +10% / +14% |
| | Qwen3.8-Flash-Next | 16: +8% / +14%; 24: +26% / +28% |
| M2 threshold of 32 instead of 128 entries per expert (pp2048 / pp4096, `-ub 2048`) | Qwen3.6-35B-A3B | +5.3% / +4.4% |
| | Qwen3.8-Flash-Next | +3.3% / +3.0% |
| | gemma-4-26B-A4B | pp2048 / pp4096 at `-ub 512`: +1.2% / +1.2%; pp512 at `-ub 2048`: +2.5%; pp2048 / pp4096 at `-ub 2048`: 0 (already >= 128 entries) |

- H3: measured before upstream #29510, on the dense cache path (section 6.5).
- M1: below 32 tokens upstream reads the weights of an expert once per (token, expert) entry; with the mat-mat, up to 32 entries of a tile share one read. At 12 tokens the two models disagree (-3% / +7%), so the threshold is 16. The M1 rows of the Qwen MoE models compare against M1 off at the same build; at 16-24 tokens no expert reaches 32 entries, so M2 is not involved.
- M2: the upstream MoE mat-mat has tiles of up to 32 entries, and every tile dequantizes the expert weights once. From 32 entries per expert on average, tiles of 64 entries are faster for all 25 formats on all three expert shapes (+1-26%, section 7.3); at 16 entries the half-empty tiles cost more than they save (0-13% slower), so they are used from 32. The Qwen MoE models have many narrow experts (8 of 256, 10 of 512) and reach only 40-64 entries per expert at 2048 tokens, so a higher threshold left them out. With its real routing Qwen3.6-35B-A3B is +2.3% even at 16 entries, but uniform routing loses there, so the threshold stays at 32.

### 6.3 Decode and serving (Qwen3.8-27B Q5_K_M)

| # | Effect (on vs off) | How |
|---|---|---|
| S1 | Tokens processed again after turning thinking off in a 7k-token conversation: 7330 -> 4 (prefill 38.3 s -> 0.37 s) | Qwen3.8 chat template, functional change |
| S2-a | Ready 2.96 -> 2.03 s (-31%); resident memory 21 GB -> 3.3 GB | app arguments, 2 runs each |
| S2-c | Ready 2.24 -> 2.01 s (-10%) | same |
| K3 | Time per step: 2 rows 57.7 -> 42.5 ms (+36%), 3-32 rows +3-5% | llama-bench, forward + reverse |
| H4 | Time per step: 12 / 16 / 24 / 32 / 48 / 64 rows 90.9 / 93.5 / 200.3 / 199.3 / 201 / 207 -> 52.8 / 56.0 / 74.3 / 82.0 / 132 / 145 ms; 2-8 rows +5-16% | same |
| H3 | Decode with MTP: 30k 27.9 -> 31.2 t/s (+11.9%), 8k 26.3 -> 27.5 (+4.8%); output text byte-identical | fixed prompts, 2 rounds each way, before #29510 |
| A2 gate | f32 activations below 128 rows, avoiding the extra conversion dispatch; time per step 2-6% faster for 12-96 rows | llama-bench |
| Concurrency (K3: 2 streams; H4: 4 streams with MTP) | 2 streams +18% (K3), 4 streams with MTP +42% (H4 and H3) | ratios within a round |

S2-c depends on S2-a: zero-filling touches the pages, so the buffer is no longer "fresh" and S2-c has no effect when only S2-a is off. K3 and H4 split the work by format and row count (section 7): q5_K takes K3 at 2 rows and H4 from 3 rows.

### 6.4 Data for the remaining changes

The numbers for the following changes come from their commit messages, measured on the same machine.

- **A6 NAX attention for a BF16 K/V cache**: the prefill and GQA kernels read the BF16 cache as stored and convert it to f16 in registers (clamped to the f16 range); KL divergence to the F16-cache logits: Qwen 0.00054, gemma 0.056, the same order as the tensor kernel on the same BF16 cache.
- **A8 NAX mat-mat for BF16 weights**: from 1024 rows the weights are converted to f16 once and take the NAX path; the int8 variant is not used for them.
- **A7 NAX attention for the MLA shapes 192/128 and 576/512**: the K and V head dims are split separately; the GQA kernel still handles equal head sizes only.
- **A9 TQ1_0 / NVFP4 weight formats**: upstream now owns the standard Metal TQ1_0 paths (#35093) and NVFP4 paths (#32825); this branch adds TQ1_0 to its MMA / NAX few-row kernels and Metal GET_ROWS, and puts NVFP4 into its own NAX mat-mat / few-row paths.
- **H5 GQA attention for quantized K/V caches**: a q4_0 / q4_1 / q5_0 / q5_1 / q8_0 / iq4_nl cache is read as stored and dequantized in registers; with a q8_0 cache at tg64 @32k: gemma 93.3 vs 73.0 for the vec kernel (before #29510).
- **H3b GQA kernel rewrite**: up to 8 tiles of 16 rows per threadgroup (4 for head size 512), dispatched in blocks along the grid, with the number of KV splits taken at run time as min(32, 1024/ne01); a step of 16 tokens at 32k: gemma 188 -> 427 t/s (before #29510).
- **A3b int8 threshold lowered to 448 rows**: 448-896 rows, +12-47% per mat-mul.
- **A5b the fused GLU writes in place**: the activations go into the mat-mat's own f32 result, which removes the race with the released gate/up buffers.
- **A10 BF16 + head size 512 / 576 + more than 32 queries** yields the prefill to the tensor kernel: gemma pp2048 at 8k / 32k context is 6% / 16% faster upstream.

### 6.5 GQA attention after upstream kv_rows

Upstream #29510 (`1b6935b227`, "flash_attn_ext_rows", merged 2026-11-03) gives FLASH_ATTN_EXT a list of K/V rows (`kv_rows`) for every ubatch of a unified KV cache when flash attention is on. llama-server uses a unified KV cache by default, so this is the path of Llama.app and the server. A kernel that reads the cache by position cannot run there. Upstream has no GQA kernel of its own (PRs #30645 and #30728 are still open).

So the kernel reads the lists: each lane looks up the cache row of its K/V columns per block. It takes the small batches the vec kernel would take; larger batches keep upstream's gather to F16 and the dense kernel (A1 on the gathered rows). The decode numbers of section 3 and the H3 / H5 / H3b numbers of sections 6.2-6.4 were measured before #29510, on the dense cache path.

Through `kv_rows` (Qwen3.8-27B Q5_K_M, `llama-batched-bench -fa on -kvu -ntg 64`, M5 Max, Automatic power mode, GQA on vs `GGML_METAL_FA_GQA_DISABLE=1`, 4 runs each, on and off alternated, medians, decode t/s):

| Depth | Sequences | GQA on | GQA off | Gain |
|---|---|---|---|---|
| 8192 | 1 | 21.9 | 20.4 | +7% |
| 8192 | 4 | 59.0 | 49.8 | +18% |
| 32768 | 1 | 21.2 | 16.8 | +27% |
| 32768 | 4 | 43.8 | 38.5 | +14% |

These runs are noisy: Spotlight indexing and another app ran in the background, and the absolute values spread widely. 14 of the 16 on/off pairs favoured on. Speculative verify (one sequence, steps of 4 tokens) through `kv_rows` was not measured. `test-backend-ops -o FLASH_ATTN_EXT` passes 5100/5100 on Metal, with two new `kv_rows` cases (head size 256, 2 KV heads, 6 query heads per KV head, the Qwen3.8-27B shape; F16 and Q8_0) that run the GQA kernel.

## 7. Weight formats

### 7.1 Formats covered by each change

- **Independent of the weight format**: A1, H3 (attention, F16 K/V; H5 adds q4_0 / q4_1 / q5_0 / q5_1 / q8_0 / iq4_nl caches, through `kv_rows` without iq4_nl and BF16), A4 (GDN), A2 and the A2 gate (activation conversion), S1, S2-a, S2-c.
- **A3 / I8 / A5 (prefill, >= 1024 rows)**: F16 and 25 quantized formats: q4_0, q4_1, q5_0, q5_1, q8_0, q1_0, q2_0, mxfp4, nvfp4, q2_K, q3_K, q4_K, q5_K, q6_K, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_nl, iq4_xs, tq1_0, tq2_0 (nvfp4 and tq1_0 through A9; I8 without F16); BF16 through A8 (without I8). The weights go through the dequantize function of each format into f16 first, so each format needs only one dequantize instance.
- **M1 / M2 (MoE)**: every format of the upstream MoE mat-mat; M2 was measured on 25 formats one by one (section 7.3).
- **H4 (2-64 rows)**: all 28 formats of the few-row kernel (the 25 above plus f32, f16, bf16), enabled per format and row count:

| Rows | Formats enabled |
|---|---|
| 33-64 | up to a per-format limit: 64 (q4_0, q4_1, q5_0, q5_1, q8_0, q2_K, q4_K, q5_K, q6_K, f16, bf16, tq1_0, tq2_0, q1_0, q2_0), 56 (mxfp4, nvfp4, iq4_nl, iq4_xs, iq2_xxs, iq2_s), 48 (q3_K, iq3_xxs, iq3_s, iq1_s), 40 (iq2_xs, iq1_m); not f32 |
| 17-32 | all 28 |
| 9-16 | all quantized formats (f32 / f16 / bf16 are not faster and keep the old path) |
| 2-8 | the iq formats, q1_0, q2_0 (from 2 rows); q2_K, tq1_0, tq2_0, q5_K (from 3 rows); q6_K (2-4 rows) |

- **K3 (2-3 rows)**: q4_K (2-3 rows), q5_K (2 rows).

### 7.2 Kernel-level data, dense mat-mul (synthetic weights, M5 Max, full power, speed relative to the old path)

| Format | 2-8 rows: H4 / old | 9-16 rows: H4 / MMA | 17-32 rows: H4 / mat-mat | 33-64 rows: H4 / mat-mat | 2048 rows: A3+I8 / mat-mat |
|---|---|---|---|---|---|
| f32 | 0.99-1.01x | 1.01-1.02x | 1.10-1.14x | - | - |
| f16 | 0.97-0.99x | 0.98x | 1.60-1.62x | 1.11-1.38x | already covered |
| bf16 | 0.99-1.00x | 0.97-0.99x | 1.63-1.68x | 1.19-1.50x | - |
| q1_0 | 1.01-1.56x | 2.13-2.41x | 2.67-3.32x | 1.42-1.96x | 1.42x |
| q2_0 | 1.16-1.49x | 2.17-2.28x | 2.65-3.06x | 1.43-1.79x | 1.44x |
| q4_0 | 1.00-1.17x | 1.64-1.74x | 2.35-3.11x | 1.35-1.74x | already covered |
| q4_1 | 0.99-1.22x | 1.58-1.62x | 2.27-2.89x | 1.27-1.77x | already covered |
| q5_0 | 0.92-1.00x | 1.71-1.72x | 2.27-2.56x | 1.23-1.48x | already covered |
| q5_1 | 0.94-1.02x | 1.62-1.66x | 2.17-2.44x | 1.17-1.42x | already covered |
| q8_0 | 0.92-0.93x | 1.09-1.13x | 1.90-2.16x | 1.21-1.46x | already covered |
| mxfp4 | 0.94-1.02x | 1.56-1.58x | 1.88-2.23x | 1.07-1.26x | 1.41x |
| q2_K | 0.93-1.40x | 1.77-2.04x | 2.38-2.91x | 1.35-1.63x | 1.46x |
| q3_K | 0.91-1.12x | 1.69-1.73x | 1.63-1.93x | 1.01-1.09x | 1.49x |
| q4_K | 0.80-1.04x | 1.48-1.49x | 2.13-2.52x | 1.23-1.45x | already covered |
| q5_K | 0.88-1.22x | 1.62-1.74x | 1.92-2.37x | 1.14-1.37x | already covered |
| q6_K | 0.99-1.68x | 1.55-1.56x | 1.73-2.08x | 1.11-1.20x | already covered |
| iq1_s | 1.10-1.44x | 1.94x | 1.75-2.13x | 1.00-1.23x | 1.45x |
| iq1_m | 1.00-1.31x | 1.92-2.00x | 1.71-2.07x | 1.01-1.16x | 1.43x |
| iq2_xxs | 0.96-1.25x | 1.86x | 1.65-2.24x | 1.11-1.23x | 1.41x |
| iq2_xs | 1.02-1.42x | 1.93-2.06x | 1.65-1.98x | 0.99-1.14x | 1.41x |
| iq2_s | 1.08-1.32x | 1.71-1.94x | 1.97-2.29x | 1.04-1.27x | 1.42x |
| iq3_xxs | 1.05-1.25x | 1.83-1.87x | 1.75-2.21x | 1.00-1.19x | 1.45x |
| iq3_s | 1.06-1.23x | 1.87-1.91x | 1.63-2.10x | 1.01-1.18x | 1.43x |
| iq4_nl | 0.98-1.15x | 1.57-1.65x | 1.84-2.34x | 1.06-1.27x | 1.45x |
| iq4_xs | 0.99-1.17x | 1.68-1.71x | 1.83-2.23x | 1.07-1.16x | 1.44x |
| tq2_0 | 0.65-1.25x | 2.06-2.09x | 2.51-2.95x | 1.41-1.71x | 1.43x |

- Shapes 17408x5120 and 5120x17408, mean of two rounds; ranges are the minimum and maximum over the row counts. The 2-8 rows column is measured for every format; only the formats and row counts listed in 7.1 are actually enabled. The 33-64 rows column covers the enabled range.
- "Already covered" means the format was supported by A3/I8 from the start; see section 6.1. nvfp4 and tq1_0 (A9) take the same kernels and are checked by `test-backend-ops` but not timed in this table.
- Cross-row mat-vec (K3) for 2-3 rows: q5_K 21% faster than the old path at 2 rows, 6% at 3 rows (H4 is faster at 3 rows, so 3 rows use H4).

### 7.3 Kernel-level data, MoE mat-mul (M2: tiles of 64 entries vs 32, synthetic weights, uniform random routing)

Shapes: gemma-4 gate_up (8 of 128 experts, K = 2816, N = 1408) and down (K = 704, N = 2816), gpt-oss (4 of 32 experts, K = N = 2880). Shapes whose K is not a multiple of 256 cannot hold the K-quant and most IQ formats, which are therefore measured on gemma gate_up only. Each cell is 16 / 32 / 64 / 125 entries per expert on average (gemma T = 256 / 512 / 1024 / 2000 tokens, gpt-oss T = 128 / 256 / 512 / 1000). Each process runs the mat-mul for 1 s before timing, so that the GPU clock has settled; median of 30 runs, median of two rounds (forward and reverse), full power. The output checksums of both tile sizes are identical.

| Format | gemma gate_up | gemma down | gpt-oss |
|---|---|---|---|
| q4_0 | -9%/+6%/+5%/+9% | -7%/+5%/+6%/+10% | -5%/+6%/+6%/+8% |
| q4_1 | -7%/+5%/+9%/+9% | -4%/+4%/+7%/+9% | -6%/+5%/+7%/+8% |
| q5_0 | -0%/+15%/+17%/+19% | -1%/+11%/+19%/+21% | -5%/+15%/+18%/+21% |
| q5_1 | -1%/+13%/+13%/+19% | -2%/+13%/+20%/+21% | -2%/+12%/+15%/+21% |
| q8_0 | -3%/+3%/+8%/+13% | -2%/+1%/+6%/+13% | -3%/+1%/+10%/+15% |
| mxfp4 | -8%/+16%/+19%/+25% | -5%/+11%/+17%/+21% | -6%/+13%/+19%/+26% |
| q2_K | -3%/+11%/+12%/+14% | - | - |
| q3_K | -1%/+18%/+21%/+26% | - | - |
| q4_K | -6%/+10%/+13%/+19% | - | - |
| q5_K | -2%/+16%/+23%/+25% | - | - |
| q6_K | -3%/+8%/+15%/+20% | - | - |
| iq1_s | -6%/+11%/+13%/+16% | - | - |
| iq1_m | -5%/+13%/+15%/+18% | - | - |
| iq2_xxs | -7%/+7%/+15%/+17% | - | - |
| iq2_xs | -2%/+12%/+14%/+17% | - | - |
| iq2_s | -4%/+12%/+14%/+17% | - | - |
| iq3_xxs | -5%/+12%/+14%/+17% | - | - |
| iq3_s | -3%/+13%/+15%/+18% | - | - |
| iq4_nl | -12%/+8%/+16%/+21% | -5%/+7%/+16%/+19% | -9%/+8%/+14%/+20% |
| iq4_xs | -13%/+8%/+16%/+21% | - | - |
| q1_0 | -5%/+5%/+3%/+5% | - | - |
| q2_0 | -8%/+7%/+6%/+8% | -9%/+5%/+7%/+9% | -7%/+7%/+3%/+10% |
| tq2_0 | -1%/+14%/+13%/+16% | - | - |
| f16 | +0%/+4%/+8%/+15% | +1%/+1%/+6%/+10% | +1%/+5%/+8%/+16% |
| bf16 | -0%/+3%/+5%/+11% | +0%/+1%/+4%/+9% | -0%/+4%/+3%/+11% |

### 7.4 Bandwidth of the decode mat-vec (single token)

The mat-muls of single-token decode are bandwidth bound, and the existing mat-vec kernels are already close to the sustainable bandwidth for each format: f16 about 545 GB/s, q4_K 528, q8_0 524, q5_K 501-531, q6_K 507-520 (same session, synthetic weights). Tuning the q5_K / q6_K kernel parameters gave at most +0.9%, so the single-token path was left unchanged in that round; the later Q8_0 row-block change is measured in section 7.5.

### 7.5 Qwen4-35B-A3B Q8_0: row-block mat-vec and launch tuning (2026-12-28)

Measured on the same M5 Max with `/Users/li/models/Qwen4-35B-A3B-GGUF` (Q8_0 main shards + `mtp-Qwen4-35B-A3B-Q8_0.gguf`), `-fa on`, at `3ecbdd6e5a` (the Q8_0 row-block commit). GPU clocks drift by up to about 25% between idle and sustained runs, so every A/B below alternated old/new or ubatch sizes at least three times and uses the median.

- **Q8_0 mat-vec row block.** The dense and `MUL_MAT_ID` Q8_0 mat-vecs now process four weight rows per threadgroup (`N_R0_ID_Q8_0 = 4`; previously two). This reuses each activation load and reduction across four rows instead of two. `GGML_METAL_MM_Q8_R4_DISABLE=1` restores the two-row kernel. In three alternating runs, plain decode (`-p 0 -n 128 -b 2048 -ub 512/2048`) went **82.72 → 84.29 t/s (+1.9%)**. In the MTP server (`-np 1 -c 8192 -b 2048 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 3`), old/new alternated twice with identical acceptance (novel 0.27711, mean length 1.83; echo 0.684, mean length 3.04): **novel 70.3 → 74.3 t/s (+5.7%)**, **echo 117.2 → 121.7 t/s (+3.9%)**.
- **Prefill ubatch.** `llama-bench -p 2048 -n 0 -b 2048` improved from **2342.8 t/s at `-ub 512` to 2972.5 t/s at `-ub 2048` (+26.9%)**. With `-p 8192 -b 4096`, `-ub 2048` vs `-ub 4096` gave 2210.8/2437.3 vs 2372.4/2496.3 t/s in the two test orders (+2.4% to +7.3%). `common`'s default fit already raises an unset ubatch up to 2048 when memory allows; `llama-bench` defaults to 512 and needs the flag explicitly. Use `-b 4096 -ub 4096` only for long prompts where unified memory has room.
- **MTP draft length.** With the same server and two standard prompts, decode was **novel 89.5 / 82.0 / 74.3 t/s** and **echo 105.2 / 112.8 / 121.7 t/s** for `--spec-draft-n-max 1/2/3`. Creative text favors one draft; exact copying favors three. `--spec-draft-p-min` 0.1 / 0.5 / 0.8 did not beat those points, and the default `n_max=3` was kept. Choose per workload, or use `2` as the compromise.
- **Checks.** Targeted `test-backend-ops -b MTL0` Q8_0 cases: `MUL_MAT` 256/256 and `MUL_MAT_ID` 151/151 passed. The full `MUL_MAT_ID` run also reports 33 `f8_e4m3` failures in paths not touched by this change.

### 7.6 Splash-inspired follow-up: speculative lookup and Qwen4 findings (2026-12-28)

Splash 1.9.2 is a separate runtime, not a drop-in `ggml-metal` kernel. Its matched-weight local Q8_0 report measured about 9.2k prefill, 153.7 novel decode and 582 echo decode; the README's 7.5k prefill table uses UD-Q4_K_M, so only the matched-weight report is a like-for-like reference. Source review attributes the remaining gap mainly to persistent int8 weight planes read directly by int8 MMA (no per-call Q8_0 dequant, WHT or temporary copy), int8 MoE gate/up, block GDN prefill, and a DFlash2 tree with prompt lookup. ANE prefill does not apply to Qwen4's MoE, and ubatch 2048 is already used on the llama.cpp side. These kernel rewrites were not attempted in this round.

The portable part was tested. llama.cpp already implements `draft-dflash2`, so the local `incoai/Qwen4-35B-A3B-DFlash2` checkpoint was converted without changing existing files to `/Users/li/models/Qwen4-35B-A3B-GGUF/dflash2-Qwen4-35B-A3B-BF16.gguf` (`81` tensors, BF16; target layers 20/24/28/32/36, `attn_input`). With the same server flags (`-np 1 -c 8192 -b 2048 -ub 2048 -fa on`) and the standard novel/echo prompts:

| speculative configuration | novel t/s | echo t/s |
|---|---:|---:|
| MTP `n_max=3` (previous best) | 74.3 | 121.7 |
| MTP `n_max=1` + `ngram-simple` `size_n=3`, `size_m=20` | **91.2** | **283.6** |
| DFlash2 `n_max=4` | 79.1 | 140.2 |
| DFlash2 `n_max=4` + `ngram-simple` `size_n=3`, `size_m=16` | 81.3 | 165.5 |
| DFlash2 `n_max=4` + `ngram-simple` `size_n=3`, `size_m=20` | 81.3 | 264.6 |
| MTP `n_max=3` + `ngram-simple` `size_n=3`, `size_m=20` | 74.6 | 185.7 |

The best tested recipe is `--spec-type draft-mtp,ngram-simple --spec-draft-n-max 1 --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 20 --spec-ngram-simple-min-hits 1`. `ngram-simple` supplies the prompt-lookup chain when the prompt repeats, which is why echo gains so much; this is more sensitive to the prompt than the other rows and should not be read as a universal rate. MTP `n_max=1` without lookup keeps the earlier novel/echo trade-off (about 89.5/105.2 t/s), while DFlash2's `n_max` 3/4/5/7 sweep gave novel 79.2/79.1/75.3/67.3 and echo 131.7/140.2/141.9/140.9 t/s, with 3 or 4 the useful range. No source change or default was made in this round; the converted draft and the hybrid flags are local runtime assets. The Splash-style direct-Q8_0 int8 dense/MoE kernels and tree verification remain the main candidates for a future code round.

### 7.7 Follow-up implementation round: MTP auto-cap and Q4_0 shadow head (2026-12-28)

The direct-Q8_0 int8 dense prototype was implemented and measured, then reverted. It read the stored int8 weight codes as the int8 MMA operand and quantized activations in 32-value blocks, with no Walsh-Hadamard transform; all `MUL_MAT` Q8_0 tests passed (256/256 with `GGML_METAL_MM_NAX_MIN_ROWS=1`). On Qwen4, however, pp2048 was about 2,857 t/s with the direct kernel versus 3,173 t/s with `GGML_METAL_MM_Q8_DIRECT_DISABLE` (fallback) and 3,169 t/s with the previous binary, a regression of about 10%. At M = 2048 the old weight conversion is amortized, while folding scales every 32 values instead of every 128 dominated. No direct kernel or environment switch remains in the tree.

The single-head MoE MTP default is now capped at one draft token (`d53c8e959c`). The cap only applies when a single MTP head is present, the draft model is MoE, and `--spec-draft-n-max` was not given explicitly; the explicit option still wins. On the standard prompts, the new default gave novel 86.0 t/s and echo 101.7 t/s versus explicit `n_max=3` at 69.7 / 114.0 t/s: novel +23%, echo -11% without lookup. With `ngram-simple` the previously measured `n_max=1` hybrid is better on both prompts (91.2 / 283.6 versus 74.6 / 185.7), so this default targets the common single-head MoE case. `test-arg-parser` passes.

A Q4_0 shadow output head was also tested offline, without source changes. A new sidecar `/Users/li/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0-head-Q4_0.gguf` keeps the MTP weights at Q8_0 but changes `output.weight` to Q4_0 (1.6 GB versus 1.9 GB). It was made with `llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q8_0 mtp-Qwen4-35B-A3B-Q8_0.gguf <new> Q8_0`. The target model remains Q8_0. At default MTP `n_max=1`, the shadow-head runs gave a median of 89.7/103.4 t/s versus 87.0/101.4 t/s without it (novel +2.7-4.1%, echo +2.4-4.0% in the three consistent old/new pairs); a fourth run had a 52.4 t/s novel outlier with the same acceptance count, treated as system/clock noise. Draft acceptance rose slightly (novel 0.5875 to 0.6076, echo 0.8613 to 0.8750). This is an optional local artifact, not a default.

The MoE Q8_0 int8 kernel and Metal `ggml_internal_top_k_rows` were investigated in this round and not implemented then. The dense experiment shows that removing the weight transform alone is not a win at large M; MoE int8 is more plausible because each expert has only about 64 entries at ubatch 2048, but its expected end-to-end gain is uncertain. The top_k_rows part was implemented in the next round, see section 7.8.

### 7.8 Metal `top_k_rows` and Qwen4 KV row lists (2026-12-28)

The Metal backend now implements the internal `ggml_internal_top_k_rows` op used by Qwen4's QSA selection. The implementation mirrors the CPU/CUDA semantics: `n_group == 1` produces the pick-sorted list or mask with pick slots preserved, while `n_group > 1` groups rows, builds a per-pick row bitmap and emits each live pick once in pick-index order, followed by each row's extra cells and padding. It supports I32 lists and F16/F32 masks, all optional `score`/`blocks`/`extra` inputs, arbitrary output row strides, and `n_group` values 1 to 32. Temporary storage is appended to the op allocation (the backend allocator now allows custom ops to expand); the grouped path uses a per-group bitmap and the single-row path a per-row pick buffer.

`test-backend-ops -b MTL0 -o ggml_internal_top_k_rows` passes all 57 cases, including the Qwen4 QSA shapes at 4K/32K/128K, duplicate and dead picks, partial groups, optional inputs, and F16/F32 masks. Qwen4 startup with `-fa on` now logs `Flash Attention over K/V rows enabled` instead of falling back to the dense mask.

The measurable benefit depends on context length. On the same model and configuration (`-b 2048 -ub 2048 -fa on`, llama-bench, two repetitions, two orderings), prefill medians were:

| context | row-list enabled | `LLAMA_KV_ROWS_DISABLE=1` (dense mask) | change |
|---:|---:|---:|---:|
| 4K | 2,227.1 t/s | 2,311.9 t/s | -3.7% |
| 8K | 2,624.1 t/s | 2,579.9 t/s | +1.7% |
| 32K | 2,090.5 t/s | 1,999.6 t/s | +4.5% |

The 4K regression follows the row-list mask shape: for `n_group = 8` the list is 18,432 cells wide against a 4K dense mask, so the row-list path is a clear win for long contexts but not for short prefill. `LLAMA_KV_ROWS_DISABLE=1` remains the switch for dense-mask behavior. The 8K difference is noisy; the 32K result is consistent across all four comparisons.

## 8. Implementation of the kept changes

**A1: NAX flash attention** (`kernels/fa_tensor.metal`, dispatch in `ggml-metal-ops.cpp`). Prefill attention with F16 K/V keeps the scores, the probabilities and O in registers (16x32x16 `matmul2d` fragments, BQ = 64, BK = 32), following MLX's `steel_attention_nax`; the head dim is split over WN simdgroups (1 for head size 128, 2 for 256, 4 for 512), whose partial scores are added through threadgroup memory in a fixed order. The mask flag of each block is prefetched one block ahead: otherwise the branch that skips fully-masked blocks waits for a device memory load every iteration (+4-8% end to end from this alone). ALiBi and softcap fall back to the existing tensor kernel.

**A2: f16 activations** (`kernels/mul_mm.metal`, `ggml-metal-ops.cpp`, `ggml-metal.cpp`). The tensor `mul_mm` kernels are about 1.25x faster with half activations than with f32, so the f32 activations are converted first (saturating at +/-65504) into an extra buffer. Dense mat-mat only (the MoE variant was evaluated separately).

**A3: NAX mat-mat** (`kernels/mul_mm.metal`, `ggml-metal-impl.h`, `ggml-metal-ops.cpp`). For batches of at least 1024 rows (`GGML_METAL_MM_NAX_MIN_ROWS`, a test parameter), each mat-mat first dequantizes the weights to f16 once through the dequantize function of the format, then multiplies on a kernel without threadgroup memory: operands are loaded straight into fragments, each 64x128 tile is computed by 2x4 simdgroups, threadgroups are swizzled, one barrier per 256 K. Not unrolling the K loop is what makes it fast (0% -> 15%). When K >= 3*max(M, N), K is split into 4096-wide partitions dispatched one after another and accumulated into dst, so that the operand slices stay in the cache (MLX does the same for long K).

**A4: GDN with 4 lanes per row** (`kernels/gated_delta_net.metal`, `ggml-metal-ops.cpp`). With 32 lanes per state row, the recurrence was instruction bound (two 5-step reductions per token). With 4 lanes per row (8 for state size 256, otherwise each lane would need 64 registers) each lane holds 32 state values and a reduction takes 2 steps (8 lanes: 1.87x, 4 lanes: 1.98x). Other shapes, non-scalar gates and unaligned inputs keep the existing kernel.

**I8: int8 mat-mat** (`kernels/mul_mm.metal`: `kernel_mul_mm_q8a_f32`, `kernel_mul_mm_dq_<type>_i8`, `kernel_mul_mm_nax_i8`). Activations and dequantized weights are quantized to symmetric int8 with one scale per (row, 128 columns); before quantizing, each group of 128 values goes through an unnormalized Walsh-Hadamard transform (`i8_wht128`, 4 values in each of 32 lanes, 2 in-lane add/subtract stages + 5 `simd_shuffle_xor` stages). Both sides use the same transform, so the dot product is kept (the 1/128 is folded into the activation scale), while outliers are spread over the group instead of inflating its scale. `matmul2d<int8, int8, int32>` accumulates a 128-wide group of K, which is then folded into the f32 accumulators (`c += s_a*s_w*ci`). Same tiling and split-K as A3; it reuses the buffer reserved by A3 and needs no extra memory. One scale per 32 columns is also more accurate, but folds 4x as often and makes Qwen pp2048 25% slower, so the groups stay at 128 columns and the transform recovers the accuracy: KL divergence Qwen 0.0023 -> 0.0007, Llama 0.0009 -> 0.0004, gemma 0.112 -> 0.067, at a speed cost of 0-2%. This is the same kind of lossy shortcut as the q8_1 activations of the CUDA MMQ path and oMLX's oq_a8 (accuracy in section 9).

**A5: SWIGLU -> down projection** (`ggml-metal-fusion.cpp`, `kernels/unary.metal`). When the output of SWIGLU feeds a NAX mat-mat, the GLU kernel writes the f16 or int8 activations (with scales) that mat-mat needs directly; the f32 GLU output and the separate conversion pass are gone. Results are bit-identical to the unfused path.

**S1: keep the conversation cache when thinking is turned off** (`tools/ui`). The interface's thinking levels low / medium / high were already sent as `thinking_budget_tokens` and switching between them keeps the cache; only "off" sent `chat_template_kwargs.enable_thinking=false`, which makes the Qwen3.8 template drop a paragraph at the start of the system part, so the whole conversation was processed again from about the 5th token. "Off" now sends `thinking_budget_tokens: 0`, which gives the same output as the template's empty thinking block with an unchanged prompt prefix. A new setting "Keep the conversation cache when thinking is off" (Settings -> Developer, on by default).

**S2-a: no zero-fill at load** (`ggml-metal-device.cpp`, `common/common.cpp`). Metal shared buffers come from `vm_allocate` and are already zero, but the KV cache was cleared once after allocation and again after warm-up, touching and committing every page (about 16 GiB of KV and 2.4 GiB of recurrent state at 262k context). The Metal side records whether a buffer has been touched since allocation and skips the clear if not; the `common` side only resets the KV cells after warm-up instead of wiping the data.

**K3: cross-row mat-vec for 2-3 rows** (`kernels/mul_mv.metal`). Same lane layout as the single-row mat-vec, but the quants and scales of a block are unpacked once and dotted with the 2-3 activation rows; the unpacked values are kept in half to limit register use. q4_K for 2-3 rows, q5_K for 2 rows.

**S2-c: first residency request in the background** (`ggml-metal-device.cpp`). The first `requestResidency` of a residency set maps every page for the GPU, about 0.4 s for the KV of a 262k context. For shared buffers untouched since allocation the request runs on a background queue, after which the set joins the keep-alive set; freeing the buffer waits for it.

**A2 gate** (`ggml-metal-ops.cpp`). A2 converts the f32 activations to f16 before the tensor mul_mm, one more dispatch with two barriers per mul_mm, a fixed cost; below 128 rows it costs more than half activations save, and so it does at 128-512 rows for small products (K/V projections, the small recurrent-state projections). The conversion now starts at 128 rows and 4 GFLOP per product (the NAX mat-mat takes f16 only and still converts), and the extra buffer is reserved under the same condition. Thresholds of 2 / 4 / 8 / 16 GFLOP were swept: 4 is the one that is not slower on Qwen and gemma at pp128 / 256 / 512.

**H3 / H3b: GQA-packed NAX attention** (`kernels/fa_tensor.metal`: `kernel_flash_attn_ext_nax_gqa`; `ggml-metal-ops.cpp`). In decode and speculative verify the vec kernel reads K/V once per query head. The new kernel packs the G query heads that share a KV head and the ne01 tokens into the rows of one NAX tile (p = g*ne01 + i), so each K/V block is read once; each threadgroup packs up to 8 tiles of 16 rows (4 for head size 512), dispatched in blocks along the grid, and the KV range is split over them as min(32, 1024/ne01); the results are written in the temp-buffer layout of the vec kernels and combined by the existing `kernel_flash_attn_ext_vec_reduce`. Conditions: head size 128-512, F16 K/V, a mask, no ALiBi / softcap, at least 2 query heads per KV head; with fewer than 5 packed rows (single-token decode with 4 query heads per KV head) most of the tile would be empty rows, and the vec kernel stays: on an F16 cache below 16k of KV, on BF16 and quantized caches at any length. With `kv_rows` (section 6.5) each lane looks up the cache row of its K/V columns per block; padding rows (< 0) are clamped and masked, and all q slices share one K/V stream. Larger batches keep upstream's gather to F16 and the dense kernel.

**H4: NAX few-row mat-mat for 2-64 rows** (`kernels/mul_mm.metal`: `kernel_mul_mv_nax_f32`; `ggml-metal-common.cpp`, `ggml-metal-ops.cpp`). The src1 rows are the M = 16 rows of a 16x32x16 matmul2d (one or two 16-row tiles per pass, more rows as further passes along the second grid dimension), the 32 weight rows its N; each lane dequantizes 16 weights straight into a half fragment through the dequantize function of the format, without threadgroup memory; 4 simdgroups split K and are summed in threadgroup memory at the end. So that each lane dequantizes a whole 16-weight group at once (the unit of the dequantize functions), K is permuted within each 64-weight chunk, identically for src0 and src1. q5_K has its own dequantize function with 16-byte loads and bit operations instead of per-weight branches. One function decides which row counts are enabled for each format (section 7.1). The residual ADD fuses into its store (MUL_MAT + ADD).

**M1: MoE mat-mat from 16 tokens** (`ggml-metal-common.cpp`). `ggml_metal_op_mul_mat_id_use_mm` lowers the threshold from 32 to 16 on devices with tensor units; others keep 32.

**M2: MoE mat-mat tiles of 64 entries** (`kernels/mul_mm.metal`: `kernel_mul_mm_id_map0`, `kernel_mul_mm_id`; `ggml-metal-device.cpp`, `ggml-metal-ops.cpp`). The routing prepass cuts the entries of each expert into tiles, and the main kernel dequantizes 64 weight rows once per tile and multiplies them with the entries of the tile. A function constant switches the tile size from 32 to 64 in the prepass and the kernel together: a tile of 64 entries is multiplied in quarters of 16 rows with `matmul2d`, and quarters without entries are skipped; each thread loads one more activation row; threadgroup memory grows from 8 KB to 16 KB. Used only on devices with tensor units and when the experts get at least 32 entries on average.

**A6 / A7 / A8 / A10: BF16 and MLA** (`kernels/fa_tensor.metal`, `kernels/mul_mm.metal`, `ggml-metal-ops.cpp`). A BF16 cache is read as stored, clamped to f16 in registers and fed to the MMA; the MLA shapes 192/128 and 576/512 split the K and V head dims separately (K over 1 simdgroup, V over 4 for 576/512); BF16 weights are converted to f16 once from 1024 rows and then take the NAX path. A BF16 prefill with head size 512 / 576 and more than 32 queries (the GQA batch limit) still yields to the tensor kernel.

**A9 / A3b: more weight formats** (`kernels/mul_mm_tensor.metal`, `kernels/mul_mv_mma.metal`, `kernels/quantize.metal`, `ggml-metal-common.cpp`, `ggml-metal-ops.cpp`). Standard Metal NVFP4 and TQ1_0 dequantization / mat-vec / mat-mat paths now come from upstream (#32825, #35093); this branch registers TQ1_0 in its few-row MMA/NAX kernels, NAX mat-mat and Metal GET_ROWS, and adds NVFP4 to its own NAX mat-mat / few-row routing. The int8 NAX threshold drops from 1024 to 448 rows.

**H3b / H5: the GQA kernel** (`kernels/fa_tensor.metal`, `ggml-metal-ops.cpp`). Up to 8 tiles of 16 rows per threadgroup (4 for head size 512), dispatched in blocks along the grid; a quantized cache is read as stored with 4 values dequantized per load; the number of KV splits is min(32, 1024/ne01). H3, H5 and H3b are one commit. With `kv_rows` the q4_0 / q4_1 / q5_0 / q5_1 / q8_0 caches go through it too; upstream does not accept iq4_nl or BF16 with `kv_rows`.

**A5b: the fused GLU writes in place** (`ggml-metal-fusion.cpp`). The activations go into the mat-mat's own f32 result, which removes the race with the released gate/up buffers. The environment variable of every change is listed in the switch column of section 2.

## 9. Accuracy

- `test-backend-ops -b MTL0`: MUL_MAT 4099/4099 (the few-row cases cover 2-64 rows for every format; also passes with `GGML_METAL_MM_NAX_MIN_ROWS=1`, which sends every eligible case through the NAX / int8 kernels), MUL_MAT_ADD 384/384, MUL_MAT_ID 1109/1109 (with tiles of 32 and of 64 entries), FLASH_ATTN_EXT 5100/5100 (including the NAX paths for head sizes 128 / 256 / 512 and MLA, and two `kv_rows` cases that run the GQA kernel), GATED_DELTA_NET 37/37. Every commit builds on its own and passes the tests relevant to it.
- KL divergence (the main measure): against the full upstream logits (`llama-perplexity --kl-divergence-base`, 8 x 2048 tokens, `-c 2048 -b 2048 -ub 2048 -fa on`, the llama.cpp repository docs as text), comparing this branch's output distribution token by token. Each cell is mean KL divergence / top-1 agreement. The reference columns are upstream against itself with an equivalent setting (`-fa off`, or `-ub 512`), i.e. an ordinary numerical difference:

| Model | this branch, all on | this branch, I8 off | reference: upstream -fa off | reference: upstream -ub 512 |
|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 0.0007 / 99.00% | <0.0001 / 99.96% | <0.0001 / 99.96% | <0.0001 / 100.00% |
| gemma-4-26B-A4B Q4_0 | 0.0670 / 90.20% | 0.0236 / 94.89% | 0.0244 / 94.92% | 0.0042 / 98.90% |

  - The changes other than I8 are practically bit-identical to upstream on Qwen (KL divergence < 0.0001) and of the same order as the reference on gemma. gemma is more sensitive to any numerical difference: upstream's own `-fa on` vs `-fa off` already differ by 0.024. Switching the changes on one at a time (all off, then one on) attributes this to A1 (NAX attention) and A2/A3 (the f16 path), about 0.02 each; the other changes (H3, H4, K3, M1, M2, A5) are bit-identical to upstream. The results are deterministic: repeated runs and runs with concurrency off give exactly the same numbers.
  - I8 is the only change with a real cost: int8 activations add about 0.0007 on Qwen and about +0.043 on gemma (top-1 agreement 94.9% -> 90.2%), about 3x the reference. The Walsh-Hadamard transform before quantizing cut this error to a third (Qwen) to three fifths (gemma) of what it was, see section 8. I8 stays on by default because it is the largest single prefill gain on dense models (Qwen leave-one-out +32%, gemma +7%); where accuracy matters, `GGML_METAL_MM_I8_DISABLE=1` turns it off alone and leaves the other changes in place.
- Perplexity (same text and settings), all changes on vs upstream, as a complement:

| Model | this branch | upstream | difference | error |
|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 3.4648 | 3.4652 | -0.01% | +/-0.08 |
| gemma-4-26B-A4B Q4_0 | 65.5324 | 64.6739 | +1.33% | +/-3.42 |

  The statistical error of perplexity is far larger than the KL divergence differences above, so it only rules out gross errors. Note that for gemma the `--kl-divergence-base` run reports a perplexity (62.71) different from a normal run of the same upstream binary (64.67) while the logits of the two runs are identical (KL divergence 0), so the gemma perplexity ratio is not reliable; the KL divergence is what counts.
- Greedy outputs: byte-identical between this branch and upstream in the start-up test; byte-identical with H3 on and off; A5 with the same KL divergence as the unfused path (Qwen 0.00070 vs 0.00073, within the error; the compiler contracts the multiply-add differently in the fused kernel, so it is no longer bit-identical); M1 and M2 bit-identical to the existing MoE path.

## 10. Remaining gaps

1. **MoE prefill.** gemma's 8k prompt is 9% slower than oMLX (the 30k prefill was not re-measured this round). Before M2, most of gemma prefill was MUL_MAT_ID at about half the throughput of the dense path; M2 made it 24-37% faster, but the per-expert mat-mat is still clearly below the dense path. The next step is a register-resident NAX kernel like A3 for the per-expert mat-mat (the per-expert few-row approach is slower at large batches). The Qwen MoE models of section 3.3 were not compared with oMLX.
2. **Qwen MTP.** At 8k, oMLX decodes with MTP at 57.5 t/s against 42.7 here (previous round; the 8k speculative decode was not re-measured this round); at 30k it is 47.1 vs 41.2. Without speculative decoding the two are 10% apart (25.0 vs 22.5), so the gap is mostly in the speculative layer (draft length, acceptance, the cost of the draft head itself). This project changed only the Metal backend and did not break that down.
3. **Decode bandwidth.** Short-context decode is on par with upstream but still short of the bandwidth limit: Qwen 2k decode 26.0 t/s x 19.5 GB ≈ 507 GB/s, i.e. 83% of the nominal 614 GB/s. oMLX is 10% faster on Qwen.
4. **I8 accuracy.** On gemma, I8 brings the KL divergence to about 3x the reference of upstream's `-fa on`/`-fa off` (section 9). Finer groups are too slow (one scale per 32 columns: Qwen -25%), the Walsh-Hadamard transform recovered part of it; a full fix needs a way to tell per matrix how the activations are distributed, for now it can only be switched off as a whole.
5. **Speculative verify through `kv_rows`.** Steps of 4 tokens on one sequence through the `kv_rows` lists are not measured yet (section 6.5).

## 11. Reproducing

```sh
# build (macOS, Metal)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target llama-bench llama-server llama-perplexity test-backend-ops

# numerical checks
build/bin/test-backend-ops -o MUL_MAT -b MTL0
GGML_METAL_MM_NAX_MIN_ROWS=1 build/bin/test-backend-ops -o MUL_MAT -b MTL0
build/bin/test-backend-ops -o MUL_MAT_ADD -b MTL0
build/bin/test-backend-ops -o MUL_MAT_ID -b MTL0
build/bin/test-backend-ops -o FLASH_ATTN_EXT -b MTL0
build/bin/test-backend-ops -o GATED_DELTA_NET -b MTL0

# prefill A/B: llama-bench defaults to -ub 512; the NAX mat-mat needs at least 1024 rows
build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 2048 -n 0 -d 8192
GGML_METAL_MM_I8_DISABLE=1 build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 2048 -n 0 -d 8192
GGML_METAL_MM_ID_WIDE_DISABLE=1 build/bin/llama-bench -m moe-model.gguf -fa 1 -ub 2048 -p 2048 -n 0

# time per step (2-64 tokens: K3, H4, M1) and long-context decode (H3)
build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 1,2,4,16,24,32,48,64 -n 0
GGML_METAL_MV_NAX_DISABLE=1 GGML_METAL_MV_XR_DISABLE=1 GGML_METAL_MM_ID_MIN16_DISABLE=1 build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 1,2,4,16,24,32,48,64 -n 0
build/bin/llama-bench -m model.gguf -fa 1 -p 4 -n 64 -d 32768
GGML_METAL_FA_GQA_DISABLE=1 build/bin/llama-bench -m model.gguf -fa 1 -p 4 -n 64 -d 32768
build/bin/llama-batched-bench -m model.gguf -fa on -kvu -npp 8192,32768 -ntg 64 -npl 1,4
GGML_METAL_FA_GQA_DISABLE=1 build/bin/llama-batched-bench -m model.gguf -fa on -kvu -npp 8192,32768 -ntg 64 -npl 1,4

# server with speculative decoding (no separate draft model needed when the model file has a built-in MTP head)
build/bin/llama-server -m model.gguf -fa on -np 4 -kvu --spec-type draft-mtp --spec-draft-n-max 3
build/bin/llama-server -m gemma-4-26B-A4B-it-Q4_0.gguf -fa on -np 4 -kvu --spec-type draft-dflash -md dflash-gemma-4-26B-A4B-it-Q8_0.gguf
```

## About the code

This document describes every change but does not explain the source line by line; the code is on the `metal-m5` branch of `LXD-8/llama.cpp`, based on upstream `master` at `b13733+2` (`fd36a77cf9f29`, 956 commits after 28148b5f06), 26 code commits (23 performance changes, the zero-budget fallback of S1, two b13728 follow-up fixes, and the Q8_0 mat-vec row block), one commit per performance change (H3, H5 and H3b are one commit), each of which can be switched off on its own. If you are considering adopting any of these optimizations, I am happy to submit a PR or to provide the code in any other form that suits you. English is not my native language; for a long text like this one, the Chinese version is the original and AI translated it into English.

---

# Apple M5（NAX）上的 llama.cpp Metal 优化：面向各种模型与量化格式

[English](#llamacpp-metal-optimizations-for-apple-m5-nax-for-every-model-and-weight-format) | [中文](#apple-m5nax上的-llamacpp-metal-优化面向各种模型与量化格式)

中文为原文，英文版由 AI 基于中文版翻译。/ The Chinese version is the original; the English version is an AI translation of it.

本项目优化 llama.cpp 的 Metal 后端在 Apple M5 上的性能，目标是让各种模型（稠密、MoE、不同注意力结构）和各种量化格式都基本达到这台机器的硬件上限。范围包括提示处理（预填充）、解码、投机解码（MTP / DFlash）、并发、短提示、启动和多轮对话缓存。全部改动基于上游 `master` 的 `b13733+2`（`fd36a77cf9f29`，即 `28148b5f06` 之后 956 个提交）：26 个代码提交——23 项性能改动，每项改动一个提交（H3、H5 与 H3b 合为一个提交），加上 S1 的零预算回退、为 b13728 rebase 补的两处后续修复，以及 Q8_0 mat-vec 的行块优化——每项性能改动都可以单独关闭。

下表是全部改动开启时、与上游和 oMLX 的对比（M5 Max，满功率，服务器端到端，流式客户端，temperature 0；oMLX 开启其 INT8 预填充，两边都关闭 KV 量化）：

| 模型 | 8k 预填充 t/s：本分支 / 上游 / oMLX | 对上游 | 30k 解码 t/s：本 / 上 / oMLX | 对上游 | 30k 投机解码 t/s：本 / 上 / oMLX |
|---|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 1086 / 642 / 1128 | 1.69x | 22.5 / 21.7 / 25.0 | 1.04x | 41.2 / 34.5 / 47.1 |
| gemma-4-26B-A4B Q4_0 | 4054 / 3313 / 4456 | 1.22x | 106.2 / 89.7 / 67.8 | 1.18x | 117.2 / 83.9 / 97.0 |

"投机解码"一列：Qwen 用模型内置的 MTP 头（`--spec-type draft-mtp --spec-draft-n-max 3`），gemma 用 ggml-org 同一仓库提供的 DFlash 草稿模型（`--spec-type draft-dflash`）；oMLX 两者都用模型自带的 MTP 头。

范围：26 个代码提交，33 个文件，+3294 / -131。其中 23 项性能改动为 +3231 / -130，b13728 的两处后续修复净增 7 行。24 个在引擎（以 `ggml/src/ggml-metal/` 为主，`common/` 一行，测试用例加在 `tests/test-backend-ops/` 下），2 个在内置 Web UI（`tools/ui`，即 Llama.app 的界面；S1 及其零预算回退，后者还改动 `common/chat` 与服务器）。NAX 内核只在支持 Metal tensor API 的设备上生效（默认为 M5 / A19 及更新的芯片），其他设备保持上游路径。除 NVFP4 / TQ1_0 这类格式本身没有单独开关外，每项引擎改动都可以用环境变量关闭，便于 A/B 测试。

与上游及 oMLX 做了端到端对比的模型：Qwen3.8-27B Q5_K_M（稠密，GDN + 全注意力，q5_K / q6_K）、gemma-4-26B-A4B Q4_0（MoE，128 专家选 8，含 head size 512 的全局注意力层）。用 llama-bench 与上游对比的模型（第 3.3 节）：Qwen3.6-35B-A3B Q4_K_M（MoE，256 专家选 8，GDN + 全注意力）、Qwen3.8-Flash-Next UD-IQ4_XS（MoE，512 专家选 10，GDN + 全注意力，每 KV 头 12 个 query 头；专家为 iq3_xxs / iq4_xs / q5_0 / iq4_nl）、gemma-4-31B Q4_0（稠密，含 head size 512 的全局注意力层）。其余量化格式用 `test-backend-ops` 做了数值校验，并在合成权重上做了内核级计时（第 7 节）。

测试设备：MacBook Pro（Mac17,6），Apple M5 Max：18 核 CPU（6 个超大核 + 12 个性能核）、40 核 GPU、128 GB 统一内存；原有测量在 macOS 27.2，b13728 的 Qwen4 复测在 macOS 27.4。本文所有数据均在这台机器上测得。

### 关于本项目与 AI 的使用

本项目源于日常使用中的发现：在我的设备上，llama.cpp（Llama.app 的引擎）的预填充和解码明显慢于基于 MLX 的 oMLX。项目目标、调研思路、测试方法以及依据测试结果对方案的取舍，均由我本人决定。调研、编写代码、测试和撰写本文档的过程中使用了 AI 工具，其产出都经过我人工检查。本文档的中文版为原文，英文版由 AI 基于中文版翻译。

目录：

- [1. 为什么做](#1-为什么做)
- [2. 改动一览](#2-改动一览)
- [3. 效果](#3-效果)
- [4. 方法](#4-方法)
- [5. 调研到的候选方案](#5-调研到的候选方案)
- [6. 各项结果与取舍](#6-各项结果与取舍)
- [7. 量化格式](#7-量化格式)
- [8. 保留项的实现](#8-保留项的实现)
- [9. 数值精度](#9-数值精度)
- [10. 剩余差距](#10-剩余差距)
- [11. 复现](#11-复现)
- [关于代码](#关于代码)

## 1. 为什么做

在 M5 Max 上，原版 llama.cpp 的 Metal 后端处理提示的速度只有 oMLX 的约 55-70%（例如 Qwen3.8-27B 8k 提示 653 对 1187 t/s），MoE 模型和长上下文下差距更大。实际使用中还有几处明显的损失：投机解码每一步要验证几个 token，这一步比单 token 慢很多；App 默认的 4 路并发，合计吞吐远低于单路的 4 倍；追问、新一轮对话这类短提示落在一段很慢的批次大小上；App 启动后要 3 秒多才出第一个 token，并占用约 21 GB 内存；在界面里关闭思考会让整段对话被重新处理。

M5 这一代在每个 GPU 核心里加入了矩阵单元（NAX，通过 Metal tensor API / MetalPerformancePrimitives 的 `matmul2d` 调用）。MLX 用寄存器常驻的内核驱动它；上游 llama.cpp 只通过一个用 threadgroup 内存分块、以 f32 激活为输入的内核来用它，大部分新增算力没有用上。

目标：
- 尽可能接近 M5 Max 的硬件上限，在可公平对比的项目上追平或超过 oMLX；
- 合适的地方借鉴 MLX、oMLX 等 Apple Silicon 引擎的做法，也做出它们都没有的优化；
- 讲究性价比：单项最终增幅低于 1.5%（噪声级）、却需要复杂验证或大量改动的方案不做；保留的方案用必要最小的改动实现；收益大时允许较大的重构；
- 只改 Metal 后端（以及外面必要的最少几处），每项改动都可开关、都经过数值验证；
- 覆盖 Metal 矩阵乘内核支持的全部权重格式，以及稠密、MoE 和各种注意力结构，而不只是测试模型用到的情形。

在本机实测的硬件上限（M5 Max，40 核 GPU，128 GB）：

| | 数值 |
|---|---|
| 内存带宽（Apple 规格） | 614 GB/s |
| 实测可持续带宽 | 530-580 GB/s（随测试内核、传输大小和运行状态浮动） |
| NAX f16 mat-mat，可达 | ~60 TFLOP/s（MLX 稠密 f16 gemm 59-60；下文 A3 为 59.7） |
| NAX int8 mat-mat | ~2.1x f16（同样的寄存器常驻内核结构） |

解码受带宽限制：例如 Qwen3.8-27B Q5_K_M 每个 token 读 18.34 GB 权重；本分支单 token 解码中矩阵乘部分的读取速度为 517-540 GB/s，已在可持续带宽范围内，剩下的是注意力和小算子（第 10 节）。

## 2. 改动一览

按分支中的顺序，每项一个提交（H3、H5 与 H3b 是一个提交）。"格式"一栏说明矩阵乘类改动作用于哪些权重格式；其余改动与权重格式无关。S1 的零预算回退是一个单独的后续提交 `5d1fbb1a9233`，本身不是一项性能改动，因此不列入此表。

| # | 提交 | 改动 | 行数 | 格式 | 开关 |
|---|---|---|---|---|---|
| A1 | `c9dc4bdc3627` | 寄存器常驻的 NAX flash attention（预填充，head size 128 / 256 / 512） | +460 / -11 | -（F16 K/V） | `GGML_METAL_FA_NAX_DISABLE` |
| A2 | `e6ae6e8ebdf1` | tensor mul_mm 前的 f32 -> f16 激活转换 | +153 / -7 | F16 与量化格式 | `GGML_METAL_MM_F16_ACT_DISABLE` |
| A3 | `1ff527f7a0d8` | 反量化到 f16 + 寄存器常驻的 NAX mat-mat，长 K 用 split-K（>= 1024 行） | +419 / -3 | F16 + 25 种量化格式 | `GGML_METAL_MM_NAX_DISABLE` |
| A4 | `f486108c8dba` | gated delta net 每状态行 4 个 lane（普通预填充与单 token 解码；pending-token replay 自 `3183a8d` 起走上游 32-lane 内核） | +214 / -2 | - | `GGML_METAL_GDN_R8_DISABLE` |
| I8 | `ab0a6ac3fab0` | int8 NAX mat-mat（每 128 列一个 scale，量化前做 Walsh-Hadamard 变换） | +276 / -7 | 25 种量化格式 | `GGML_METAL_MM_I8_DISABLE` |
| A5 | `b6f5553fec73` | SWIGLU 融合进使用它的 NAX mat-mat | +233 / -7 | 同 A3 | `GGML_METAL_GLU_MM_DISABLE` |
| S1 | `c7c2838cf9fb` | 关闭思考时保留对话缓存（Web UI） | +12 / -1 | - | 界面设置 |
| S2-a | `2473003ae44e` | 加载时不对新分配的 KV / 递推状态缓冲区清零 | +47 / -1 | - | `GGML_METAL_CLEAR_SKIP_DISABLE` |
| K3 | `7c15599740e3` | 2-3 行的跨行 mat-vec | +324 / -1 | q4_K（2-3 行）、q5_K（2 行） | `GGML_METAL_MV_XR_DISABLE` |
| S2-c | `ed426d126fea` | 新缓冲区的首次驻留请求放到后台 | +46 / -5 | - | `GGML_METAL_RSET_ASYNC_DISABLE` |
| A2 门槛 | `ad7b3cc5e989` | 128 行且 4 GFLOP 起才做 f16 激活转换 | +16 / -1 | 同 A2 | `GGML_METAL_MM_F16_ACT_ROWS_128_DISABLE` |
| H4 | `9f84a1c285a1` | 2-64 行的 NAX few-row mat-mat | +427 / -10 | few-row 内核支持的全部格式，行数范围见第 7 节 | `GGML_METAL_MV_NAX_DISABLE` |
| M1 | `386abe1bda36` | MoE mat-mat（MUL_MAT_ID）从 16 个 token 起使用（原为 32） | +11 / -8 | 全部格式 | `GGML_METAL_MM_ID_MIN16_DISABLE` |
| M2 | `261214f72bc7` | MoE mat-mat 每块 64 个条目（专家平均 >= 32 个条目时） | +91 / -132 | 全部格式 | `GGML_METAL_MM_ID_WIDE_DISABLE` |
| A6 | `a6d99b32edc3` | BF16 K/V 缓存的 NAX flash attention（预填充与 GQA，寄存器内转 f16） | +40 / -17 | BF16 | `GGML_METAL_FA_NAX_BF16_DISABLE` |
| A8 | `02b959b61523` | BF16 权重的 NAX mat-mat（1024 行起） | +48 / -24 | BF16 | `GGML_METAL_MM_NAX_BF16_DISABLE` |
| A7 | `04be995bf834` | MLA 头尺寸 192/128、576/512 的 NAX flash attention | +28 / -18 | MLA | `GGML_METAL_FA_NAX_MLA_DISABLE` |
| A9 | `cd7a3fff864e` | 本分支 MMA / NAX / few-row 内核与 Metal GET_ROWS 的 TQ1_0，以及自身 NAX/few-row 路径的 NVFP4（标准 TQ1_0 路径现由上游 #35093 提供，NVFP4 由 #32825 提供） | +12 / -4 | TQ1_0, NVFP4 | -（格式本身无开关） |
| A3b | `588344d324bb` | int8 的 NAX mat-mat 门槛降到 448 行 | +12 / -8 | int8 路径的量化格式 | `GGML_METAL_MM_NAX_MIN_ROWS` |
| A5b | `9e548d899aec` | 融合 GLU 把激活写进 mat-mat 自己的结果（修内存竞争） | +14 / -26 | 同 A3 | `GGML_METAL_GLU_MM_DISABLE` |
| A10 | `683ce8365b73` | BF16 + head size 512 / 576 的大 batch 预填充让回 tensor 内核 | +5 / -2 | BF16 | `GGML_METAL_FA_NAX_BF16_DISABLE` |
| H3 / H5 / H3b | `63e30c7c2922` | 一个提交。H3：共享 KV 头的 query 头打包进一个 NAX 注意力 tile（解码、投机解码验证；head size 128-512）。H5：同样用于量化 K/V 缓存。H3b：最多 8 个 16 行 tile、行块、运行期 KV 份数。也能通过 `kv_rows` 列表读 K/V（第 6.5 节） | +536 / -56 | -（F16 / BF16 K/V）；q4_0 / q4_1 / q5_0 / q5_1 / q8_0 / iq4_nl 缓存 | `GGML_METAL_FA_GQA_DISABLE`、`GGML_METAL_FA_GQA_Q_DISABLE` |
| Q8-4R | `3ecbdd6e5ae6` | 稠密与 `MUL_MAT_ID` 的 Q8_0 mat-vec 每线程组处理 4 行权重 | +32 / -4 | Q8_0 | `GGML_METAL_MM_Q8_R4_DISABLE` |
| | | **合计（优化提交）** | **+3287 / -131** | | |

b13728 rebase 还包含两处不属于性能改动的正确性修复；连同它们，当时的 25 个代码提交共 +3262 / -127，Q8_0 行块优化另增加 +32 / -4：

- `6a11902ec0495` 删除未加守卫的重复 `kernel_flash_attn_ext_nax_bf16_dk512_dv512` 显式实例化，保留 `#if defined(GGML_METAL_HAS_BF16)` 内的那一份。
- `3183a8df69424` 让 `ggml_metal_op_gated_delta_net_use_lpr()` 在存在 pending-token replay 输入（`op->src[6] != nullptr`）时返回 false；MTP 拒绝草稿后的 replay 因此走上游 32-lane GDN 内核，A4 仍用于普通预填充与单 token 解码。

## 3. 效果

对 oMLX 的公平原则：凡是本分支的改动在 oMLX 里有同类选项的，oMLX 也打开：其 INT8 激活预填充（与 I8 对应）开启。其余改动（NAX 注意力、NAX mat-mat、GDN 内核、激活融合）对应的是 MLX/oMLX 一直在用、没有开关的路径。KV 缓存量化两边都关闭；不开投机解码的对比两边都关，开的对比两边都开（oMLX 的 MTP 可在模型设置里关闭，测量前切换、测量后恢复并核对）。oMLX 的设置在测量前读出、测量后恢复并核对。oMLX 在单独的时间段测量，所以对 oMLX 的比值是跨时间段的。

端到端：本轮 8k / 30k 提示实测 8,020 / 29,686 token（oMLX 分词不同，token 数略有出入），生成 128 / 256 / 256 token；2k / 16k 与并发、启动的旧数字保留并标注未复测。本分支与上游正序、反序各一轮取均值。llama-bench：`-fa 1`，本轮 8k 预填充用 `-p 8192 -d 8192 -ub 2048`（llama-bench 默认的 512 低于 NAX mat-mat 1024 行的门槛），正反序各一轮。

### 3.1 Qwen3.8-27B Q5_K_M

`Qwen3.8-27B-Q5_K_M.gguf`（19.5 GB；64 层：48 层 gated-delta-net + 16 层全注意力，24 个 query 头共享 4 个 KV 头，head size 256；权重 q5_K 与 q6_K；MTP 头内置在同一文件中）。oMLX 对照 `Qwen3.8-27B-oQ5e-mtp`。

端到端（t/s）：

| t/s | 2k 预填充 | 8k 预填充 | 30k 预填充 | 2k 解码 | 8k 解码 | 30k 解码 |
|---|---|---|---|---|---|---|
| 本分支 | 1062* | 1086 | 951* | 26.0* | 24.6* | 22.5 |
| 上游 | 692* | 642 | 554* | 25.7* | 24.3* | 21.7 |
| oMLX（关 MTP） | 1018* | 1128 | 974* | 26.5* | 25.8* | 25.0 |
| 本分支，投机解码 | - | 1069* | 916* | - | 42.7* | 41.2 |
| 上游，投机解码 | - | 650* | 533* | - | 38.3* | 34.5 |
| oMLX，MTP | - | 1098 | 915* | - | 57.5* | 47.1 |

\* 本轮只复测 8k 预填充、30k 解码与 30k 投机解码，带 * 的单元格保留上一轮数字。llama-bench `pp8192 @8k`：本分支 1008、上游 569 t/s（1.77 倍）。

预填充与解码（llama-bench，t/s）：

| t/s | pp2048 @0 | pp2048 @8k | pp2048 @32k | pp512 @0 | pp512 @8k | pp512 @32k | tg64 @0 | tg64 @8k | tg64 @32k |
|---|---|---|---|---|---|---|---|---|---|
| 本分支 | 1134 | 1018 | 790 | 809 | 723 | 613 | 25.9 | 24.6 | 23.0 |
| 上游 | 650 | 585 | 451 | 719 | 608 | 469 | 25.9 | 24.3 | 22.0 |
| 本分支 / 上游 | 1.75x | 1.74x | 1.75x | 1.12x | 1.19x | 1.31x | 1.00x | 1.01x | 1.05x |

每步耗时（llama-bench，深度 0，ms/步；一步 2-64 个 token 对应投机解码验证、几路并发和短提示）：

| 每步 token | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|---|
| 本分支 | 38.9 | 42.5 | 51.2 | 51.0 | 56.0 | 74.4 | 82.1 | 132.2 | 145.2 | 220.9 |
| 上游 | 38.8 | 55.8 | 56.8 | 56.2 | 90.4 | 195.9 | 195.6 | 201.7 | 207.3 | 223.9 |
| 上游 / 本分支 | 1.00x | 1.31x | 1.11x | 1.10x | 1.61x | 2.63x | 2.38x | 1.53x | 1.43x | 1.01x |

并发（合计解码 t/s）：

| 并发路数 | 1 | 2 | 3 | 4 | 1，投机解码 | 4，投机解码 |
|---|---|---|---|---|---|---|
| 本分支 | 26.1 | 42.6 | 54.1 | 67.7 | 37.6 | 101.6 |
| 上游 | 26.0 | 34.9 | 48.8 | 61.1 | 35.0 | 74.6 |
| 本分支 / 上游 | 1.00x | 1.22x | 1.11x | 1.11x | 1.08x | 1.36x |

App 启动（App 的参数：262k 上下文、mmproj、MTP、`--fit-target 1024`）：本分支就绪 1.9 s、首个请求 TTFT 0.24 s，上游 2.7 s / 0.33 s；两个请求后的常驻内存（不含 mmap 的权重文件）本分支 3.3 GB，上游约 21 GB。两边的贪心输出逐字节相同。

### 3.2 gemma-4-26B-A4B Q4_0

`gemma-4-26B-A4B-it-Q4_0.gguf`（ggml-org，14.6 GB；30 层 MoE，128 个专家每 token 选 8 个，另有共享的稠密 FFN；滑动窗口层 head size 256，全局层 head size 512）。投机解码用同一仓库的 `dflash-gemma-4-26B-A4B-it-Q8_0.gguf`。oMLX 对照 `gemma-4-26B-A4B-it-oQ4e-mtp`。

| t/s | 2k 预填充 | 8k 预填充 | 30k 预填充 | 2k 解码 | 8k 解码 | 30k 解码 |
|---|---|---|---|---|---|---|
| 本分支 | 3869* | 4054 | 3354* | 121.4* | 114.9* | 106.2 |
| 上游 | 3521* | 3313 | 2703* | 120.0* | 108.1* | 89.7 |
| oMLX（关 MTP） | 3588* | 4456 | 3522* | 113.4* | 109.0* | 67.8 |
| 本分支，投机解码 | - | 3893* | 3151* | - | 117.4* | 117.2 |
| 上游，投机解码 | - | 3439* | 2564* | - | 109.3* | 83.9 |
| oMLX，MTP | - | 4412 | 3534* | - | 107.0* | 97.0 |

\* 本轮只复测 8k 预填充、30k 解码与 30k 投机解码，带 * 的单元格保留上一轮数字。llama-bench `pp8192 @8k`：本分支 3820、上游 3144 t/s（1.21 倍）。oMLX 的 `gemma-4-26B-A4B-it-oQ4e-mtp` 关闭 MTP 后 30k 解码为 67.8，开启 MTP 为 97.0。

| t/s | pp2048 @0 | pp2048 @8k | pp2048 @32k | pp512 @0 | pp512 @8k | pp512 @32k | tg64 @0 | tg64 @8k | tg64 @32k |
|---|---|---|---|---|---|---|---|---|---|
| 本分支 | 5218 | 4204 | 2613 | 4274 | 3359 | 2161 | 127.6 | 113.5 | 102.0 |
| 上游 | 4567 | 3548 | 1958 | 4164 | 3220 | 1913 | 126.9 | 108.5 | 86.3 |
| 本分支 / 上游 | 1.14x | 1.18x | 1.33x | 1.03x | 1.04x | 1.13x | 1.01x | 1.05x | 1.18x |

| 每步 token | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|---|
| 本分支 | 8.1 | 10.1 | 12.2 | 15.7 | 22.4 | 24.1 | 26.2 | 33.7 | 35.5 | 54.9 |
| 上游 | 8.2 | 10.1 | 12.2 | 15.5 | 24.9 | 45.6 | 41.9 | 46.0 | 48.2 | 53.9 |
| 上游 / 本分支 | 1.00x | 1.00x | 1.00x | 0.99x | 1.11x | 1.89x | 1.60x | 1.36x | 1.36x | 0.98x |

| 并发路数 | 1 | 2 | 3 | 4 | 1，投机解码 | 4，投机解码 |
|---|---|---|---|---|---|---|
| 本分支 | 122.9 | 190.7 | 261.9 | 321.2 | 98.9 | 202.6 |
| 上游 | 122.4 | 189.9 | 262.3 | 311.3 | 102.3 | 171.0 |
| 本分支 / 上游 | 1.00x | 1.00x | 1.00x | 1.03x | 0.97x | 1.18x |

App 启动：本分支就绪 2.2 s，上游 2.3 s。

### 3.3 Qwen3.6-35B-A3B、Qwen3.8-Flash-Next 与 gemma-4-31B

另外三个模型，只用 llama-bench 与上游对比（`-fa 1 -ub 2048`，满功率，正反序各一轮，测试间隔 2 分钟，每项取 5 次重复的中位数，两轮取平均）；这三个模型没有做 oMLX 和服务器端到端对比。

- `Qwen3.6-35B-A3B-Q4_K_M.gguf`（ggml-org，20.4 GB；40 层：30 层 gated delta net + 10 层全注意力，16 个 query 头共享 2 个 KV 头，head size 256；256 个宽 512 的专家选 8，另有共享专家；专家 q4_K，注意力 q8_0）。
- `Qwen3.8-Flash-Next-UD-IQ4_XS`（unsloth，4 个文件，93.7 GB；48 层：36 层 gated delta net + 12 层全注意力，24 个 query 头共享 2 个 KV 头，head size 256；512 个宽 640 的专家选 10，另有共享专家；gate / up 专家为 iq3_xxs / iq4_xs / iq2_s，down 专家为 q5_0 / iq4_nl / q2_0）。
- `gemma-4-31B-it-Q4_0.gguf`（ggml-org，18.0 GB；60 层稠密；滑动窗口层 head size 256、每 KV 头 2 个 query 头，全局层 head size 512、每 KV 头 8 个；全部 q4_0）。

| t/s | pp16 @0 | pp24 @0 | pp2048 @0 | tg64 @0 | pp16 @8k | pp24 @8k | pp2048 @8k | tg64 @8k |
|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B, 本分支 | 616 | 741 | 4538 | 103.5 | 589 | 711 | 3892 | 99.0 |
| Qwen3.6-35B-A3B, 上游 | 613 | 504 | 3777 | 106.2 | 495 | 466 | 2769 | 100.5 |
| 倍数 | 1.00x | 1.47x | 1.20x | 0.97x | 1.19x | 1.52x | 1.41x | 0.99x |
| Qwen3.8-Flash-Next, 本分支 | 281 | 328 | 1544 | 51.2 | 278 | 319 | 1260 | 49.8 |
| Qwen3.8-Flash-Next, 上游 | 233 | 128 | 1244 | 48.1 | 221 | 134 | 1006 | 46.9 |
| 倍数 | 1.21x | 2.57x | 1.24x | 1.06x | 1.26x | 2.38x | 1.25x | 1.06x |
| gemma-4-31B, 本分支 | 285 | 338 | 1011 | 25.1 | 243 | 284 | 807 | 23.6 |
| gemma-4-31B, 上游 | 190 | 124 | 650 | 25.7 | 128 | 115 | 540 | 23.3 |
| 倍数 | 1.50x | 2.73x | 1.56x | 0.98x | 1.91x | 2.47x | 1.49x | 1.01x |

pp16 / pp24 相当于一次投机解码验证或一段短提示的步长。解码与上游持平：0.97-1.06 倍在本轮的噪声范围内——解码路径相同的几种配置之间，解码格子本身就有约 ±5% 的差异。

### 3.4 小结

- 预填充：本轮 8k 预填充服务器端到端 Qwen 1.69 倍、gemma 1.22 倍；llama-bench `pp8192 @8k` 为 1.77 / 1.21 倍（上一轮 `pp2048` 为 1.5-2.0 倍）。
- 解码：短上下文与上游持平（0.99-1.01 倍），长上下文更快：30k 时 Qwen +4%、gemma +18%（H3 的 GQA 打包注意力）。测于上游 #29510 之前；通过 `kv_rows` 列表的 GQA 增幅见第 6.5 节。
- 投机解码与小批量：一步 16-64 个 token 是上游的 1.0-2.7 倍（H4 / M1）；30k 上 Qwen 的 MTP 41.2 对 34.5 t/s，gemma 的 DFlash 117.2 对 83.9 t/s。
- 并发（App 的 4 路布局）：2-4 路合计 1.0-1.22 倍，4 路投机解码 Qwen 1.36 倍、gemma 1.18 倍。gemma 单路投机解码 0.97 倍是这一个提示上的接受率差异（0.206 对关闭 A2 门槛时 0.227，提示的数值略有不同导致生成的文本不同），不是内核变慢：这一步里被门槛影响的只有 342 token 的提示预填充。
- 与 oMLX：8k 预填充 Qwen 慢 4%、gemma 慢 10%；30k 解码（oMLX 关 MTP）Qwen 慢 10%、gemma 快 57%；投机解码 MTP 对 MTP：Qwen 慢 13%（41.2 对 47.1）、gemma 快 21%（117.2 对 97.0）。
- 启动与内存（上一轮）：Qwen 就绪 1.9 对 2.7 s，常驻内存 3.3 对约 21 GB；关闭思考后不再重新处理整段对话。
- 另外三个模型（第 3.3 节，llama-bench 对上游）：pp2048 Qwen3.6-35B-A3B 1.20 / 1.41 倍（深度 0 / 8k）、Qwen3.8-Flash-Next 1.24 / 1.25 倍、gemma-4-31B 1.56 / 1.49 倍；一步 16-24 token 1.0-2.7 倍；解码持平。
- 精度：除 I8 外的改动与上游一致到参照量级；I8 在 gemma 上有可见代价，可单独关闭（第 9 节）。

## 4. 方法

- **先算差距账。** 动手之前，先用调试开关逐类跳过算子，测出每类算子的耗时并与硬件上限比较；只处理上限明显高于 1.5% 的部分。例如 gemma 的 MoE 预填充大部分时间在专家矩阵乘（MUL_MAT_ID）上，这一部分只跑到稠密路径一半的算力，M1 / M2 由此而来。
- **先筛选，再确认。** 受算力限制的候选先在合成权重上做内核级 A/B（同一进程内交错），增幅超过 1.5% 且多轮方向一致才进入真实模型测量。保留的方案全部在满功率（`powermode 0`）下确认，本文所有数字都是满功率数据。
- **交错测量。** 不同场次之间绝对数值会随发热状态漂移 5-15%。每次对比都在同一场次里按正序再反序运行各配置，只比较同一场次内的比值。测试之间间隔 2 分钟；漂移过大的测试段作废重测。
- **按留一法取舍。** 一项改动看的是它在最终组合中的贡献（全部开启减去这一项），而不只是单独开启时的效果。
- **按格式、按形状逐一验证。** 矩阵乘类改动对每一种权重格式分别在合成权重上做内核级 A/B（稠密：17408x5120 与 5120x17408；MoE：gemma-4、gpt-oss、Qwen3.6-35B-A3B 与 Qwen3.8-Flash-Next 的专家形状），只对确实更快的格式和行数范围开启；同时比对两条路径的输出校验和。
- **按模型结构验证。** 注意力类改动在 Qwen 与 gemma 的结构上测：每个 KV 头对应 6 / 8 个 query 头，head size 128 / 256 / 512。某个结构上变慢的情形用门槛排除（例如 H3 对每 KV 头 4 个 query 头的单 token 解码）。
- **MoE 门槛以真实路由为准。** 合成的 MoE 权重用均匀随机路由，条目平均分到各个专家；真实路由并不均匀。M1 / M2 覆盖哪些格式来自合成扫描，门槛则在真实模型上确认：在 Qwen 的专家形状上，均匀路由下 M1 在 16-24 token 时看起来更慢，而在两个 Qwen MoE 模型上它都更快（第 6.2 节）。
- **精度把关。** 每个模型都以上游的完整 logits 为基准测 KL 散度（逐 token 配对比较，比困惑度灵敏得多），并以上游自身 `-fa on` 与 `-fa off` 之间的差作为"正常数值差异"的参照；有损的改动要么改进到参照量级附近，要么写明代价并可单独关闭（见第 9 节）。
- **固定提示。** 投机解码的速度取决于生成文本接受了多少草稿；对单项改动的端到端对比使用固定提示，并确认输出文本相同后再比较耗时。
- **上游核查。** 此前各轮都在上游 `master` 上重建并重新测量；本文基于 `b13733+2`（`fd36a77cf9f29`，即 `28148b5f06` 之后 956 个提交）；最新 7 个上游提交没有改动 `ggml/src/ggml-metal/`。第 3.1、3.2 节与第 6.1-6.5 节测于 `67107ac34f`，第 3.3 节与 M2 门槛的数据测于 `18ab62a8ec`；那些测量之后没有任何上游提交改变这里测过的内核（其间 Metal 改动只有 GROUP_NORM 的修复、Top-K 的确定性调整、vector FA 路径的越界保护、TRI 的 select 修复、SOLVE_TRI 内核的越界保护，以及 MUL_MAT 的 src1 精度门控（只增加支持性检查，内核不变），以及新的 CONV_2D 隐式 GEMM 内核，再到 CONV_2D 的 tensor API 内核与 split-K、以及缓冲区清零路径上的一处 `NSMakeRange` 修复；CONV_2D 的工作属于别的算子，blit 修复不改变这里测过的内核）。此后 #32300 只改变 norm 链 MUL/ADD 融合的发生位置，不改变这里测过的内核。

**Rebase 核查（b12257）。** 分支从 b12229 rebase 到 `17701e48d7`（b12257，28 个上游提交），并逐个提交核对：没有上游改动重复或替代这 22 项改动，也没有让任何一项变得不必要，因此没有删除改动。这 28 个提交没有 Metal 改动；唯一的交集是 Web UI 的设置键/条目（双方都是新增）与 `tests/test-backend-ops.cpp`（双方都是新增用例），合并时两边都保留。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（b8abe41a50）。** 分支从 b12257 rebase 到 `b8abe41a50`（42 个上游提交，已过 b12283），并逐个提交核对：没有上游改动重复或替代这 22 项改动，也没有让任何一项变得不必要，因此没有删除改动。唯一的 Metal 改动是 MUL_MAT 的 src1 精度门控（#31896）：当图明确要求 F32 或 BF16 精度时，后端不得把 src1 收窄到 F16；f16 激活与 NAX 路径对这些算子回退到 F32 激活路径，该修正并入原有的 f16 激活提交。其余交集是 Web UI 的设置键/条目（双方都是新增）与 `tests/test-backend-ops.cpp`（双方都是新增用例），合并时两边都保留。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（0fb8f15770）。** 分支从 `b8abe41a50` rebase 到 `0fb8f15770`（44 个上游提交，已过 b12318），并逐个提交核对：没有上游改动重复或替代这 22 项改动，也没有让任何一项变得不必要，因此没有删除改动。唯一的 Metal 改动是 SOLVE_TRI 内核的越界保护（#32103），不涉及这里测过的任何内核。上游还删除了非融合的 Gated Delta Net 图，只剩下融合的 `GATED_DELTA_NET` 算子，也就是本分支内核优化的那条路径。其余冲突在 Web UI 设置（上游删除了 JS sandbox 设置键，本分支新增思考缓存键，因此丢弃被删除的键、保留新键）与 `tests/test-backend-ops.cpp`（上游重命名了 MUL_MAT 融合测试用例，双方都新增用例，因此保留重命名并保留双方用例）。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（8c2c4c39c5）。** 分支从 `0fb8f15770` rebase 到 `8c2c4c39c5`（21 个上游提交，已过 b12361），并逐个提交核对：没有上游改动重复或替代这 22 项改动，也没有让任何一项变得不必要，因此没有删除改动。新提交没有 Metal 改动：上游对 llama 与 ggml 的裁剪（废弃 API、`GGML_OP_ADD1` / `DIAG_MASK_*`）删除的代码本分支都没有涉及，1.0.0 的版本号提升只影响报告的版本字符串。合入的 `moe-cache` 搬移以及 server / grammar / CUDA / Vulkan / Hexagon / examples 改动与本分支没有重叠。本次没有源码冲突，只需同步本文档中的版本基座。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（b12377）。** 分支从 `8c2c4c39c5` rebase 到 `32bdc3a89e`（14 个上游提交，已过 b12377），并逐个提交核对：没有上游改动重复或替代这 22 项改动，也没有让任何一项变得不必要，因此没有删除改动。唯一的 Metal 改动是 `mul_vec_q_n_f32_impl` 中目标偏移量的 64 位转换（#32221）；本分支没有修改这个内核，本分支新增的 mat-vec 内核本来就用 64 位算术索引目标。BF16 RMS_NORM 支持（#32135）只是收紧了该算子的 Metal 支持检查，没有改任何内核。其余提交是 Hexagon、CUDA、Vulkan、CI、依赖版本、chat 模板清理、投机解码告警和 Web UI 的 `.npmrc`，都没有重叠。最后一个提交是对 DFlash / DSpark 投机解码的搬移式重构（`common/` 与 `src/models/`），不改内核，也不涉及本分支修改的文件。本次没有源码冲突，只需同步本文档中的版本基座。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（b12384）。** 分支从 `32bdc3a89e` rebase 到 `3549c274dc`（7 个上游提交，已过 b12384），并逐个提交核对：没有上游改动重复或替代这 22 项改动，也没有让任何一项变得不必要，因此没有删除改动。新提交没有 Metal 改动，也不涉及本分支修改的文件：MoE 缓存的调度切分修复（#31775，`ggml/src/ggml-backend.cpp` 与 `src/llama-moe-cache.cpp`）、jinja 渲染优化（#32023，`common/jinja/`）、mtmd 自定义视频解码器及其像素宽高比/旋转修复（#32188、#32267）、Whisper 音频填充修复（#30403），以及两个转换注册（#32156、#32237）。本次没有源码冲突，只需同步本文档中的版本基座。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（b12631）。** 分支从 `9d6f04fa99` rebase 到 `e300919cc7`（58 个上游提交，到 b12631），58 个提交逐个核对：没有上游改动重复或替代这 22 项改动，也没有让任何一项变得不必要，因此没有删除改动。这段范围里只有一个提交碰 `ggml/src/ggml-metal/`：`a83d68b562` 让 norm 链融合后的 MUL/ADD 可以把前一个节点当作任一操作数（#32300）。那是 `ggml-metal-fusion.cpp` 与 `ggml_metal_op_norm` 里 NORM / RMS_NORM + MUL + ADD 的融合，不是 A5、A5b 的 SWIGLU -> 矩阵乘融合，也不涉及矩阵乘、注意力、MoE、驻留或缓冲区清零路径；本分支的 hunk 位于不同函数，合并时两边都保留。`tests/test-backend-ops.cpp` 两边都有改动：上游新增 #32300 的交换操作数 `RMS_NORM+MUL/ADD` 用例，以及 Vulkan / SYCL 工作各新增的用例（#32735、#31109、#31998、#32456、#31753）；本分支新增的是 `MUL_MAT`、`GLU_MUL_MAT`、`MUL_MAT_ID` 与 `FLASH_ATTN_EXT` 用例，没有重复用例。`tools/server/server-context.cpp` 与 #32713（非因果注意力的一批放进一个 ubatch，在调度器里）、#32491（Hibiki 实时路由）和 #32578（决策模型测试）共用，它们与本分支加到 `get_meta` 的零预算回退都在不同函数；`common/chat.cpp` 在这段范围里没有上游改动，chat store 与 #32531（语音输入，没有动关闭思考的路径）共用。#32763 让模板列出时 `reasoning_effort = none` 成为受支持的档位，改动的是按档位关闭思考的路径，不是 S1 的零预算路径及其回退，因此两者都没有变化。其余改动是 CUDA / SYCL / Vulkan / OpenCL / WebGPU / OpenVINO 的后端工作、新的模型后端、`.scale` 张量的自动处理、统一 CLI 以及 Web UI；都不涉及本分支修改的代码。Llama.app 安装的引擎仍固定为 Llama.app 0.48.0 期望的 b12375 构建，并内嵌其预构建 UI，因此这个设置只会在用本树以 `LLAMA_BUILD_UI=ON` 构建的 UI 中出现。本次没有源码冲突，只需同步本文档中的版本基座、提交哈希以及 app / 引擎的固定值。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（212c547fe9）。** 分支从 `e300919cc7` rebase 到 `212c547fe9`（b12631 之后的 21 个上游提交），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动。这段范围没有 `ggml/src/ggml-metal/` 改动，也不涉及这里测过的任何内核；后端工作只有 OpenCL（`xielu`、q4_k 协作 GEMM）、HIP（NVFP4 scale 修复）、WebGPU（ROLL、nonzero 清零）以及 `ggml_backend_tensor_memset` 的通用回退（#32574）。该回退只是让没有 `memset` 的后端也能清零；它不会跳过新缓冲区的清零，所以 S2-a（未触碰缓冲区跳过与预热后重置）仍然必要，两者互补。仅有的共用文件是 `tests/test-backend-ops.cpp`（上游新增 SIGMOID 反向、GDN 快照与 ROLL 用例；本分支新增 `MUL_MAT`、`GLU_MUL_MAT`、`MUL_MAT_ID` 与 `FLASH_ATTN_EXT` 用例，没有重复）、`common/chat.h` / `common/chat.cpp`（上游 #29307 增加 token-aware 解析：PEG `specials` 与测试用 `tokenize` 回调；本分支的 `supports_reasoning_budget` 是另一项新增，它报告的零预算条件没有变化）与 `tools/server/server-context.cpp`（上游 #32398 把模型名回退移进 `server_get_model_name`；本分支的新增在 `get_meta`），都位于不同函数，合并时两边都保留。#32398 也重构了 models / SSE 路由，但保留了 `/models`、`/models/load`、`/models/unload` 以及 `/models` 的响应结构，这正是 Llama.app 使用的部分。Llama-macOS 仓库在上游 0.48.0（`4e975ae3e7`），没有本地提交，工作区干净，因此 app 不需要 rebase。引擎构建沿用 app 现有的 `LLAMA_BUILD_NUMBER=12375` 固定值（`build-app` 已设置），正好是 `targetVersion` b12375，也高于 app 的下限 b11930；不设这个固定值时，这个浅克隆会报告提交数（486），低于下限，因此必须保留该固定值。构建保留 `serve` / `fit-params` / `version`、app 传入的全部参数以及它调用的路由，所以 app 不需要源码改动。本次没有源码冲突，只需同步本文档中的版本基座与提交哈希。下面的基准数字没有为这次 rebase 重新测量。

**Rebase 核查（ae6a7ad2c5）。** 分支从 `212c547fe9` rebase 到 `ae6a7ad2c5`（36 个上游提交），并逐个提交核对。上游有三处改动与本项目重叠。#32677 把 Metal 的 mul_mm 内核拆成 legacy 的 `mul_mm.metal` 和编译进独立 metallib 的 tensor API 版 `mul_mm_tensor.metal`；A2、A3、I8、H4、M2、A8 都是 tensor 路径的内核，因此代码移到 `mul_mm_tensor.metal`（内核不变，只是文件和库种类变了；NAX 探针一并移动）。#32825 为所有 Metal 路径加入了 NVFP4，与 A9 的 NVFP4 部分重复：删除 A9 的 NVFP4 反量化、mat-vec / mat-mat 内核、类型表项与 GET_ROWS 注册，A9 只保留 TQ1_0，并补上 #32677 为其他格式引入的 `_prec_bf16` / `_prec_f32` 注册。#31669 把 GDN 的 rollback 换成内核内 replay。pending-token replay 自 `3183a8d` 起走上游 32-lane 内核；A4 的 4-lane 路径在 MTP 拒绝草稿后的 replay 上算错（见 b13728 rebase 核查），普通预填充与单 token 解码仍保留 A4。#32740（带索引的 FA bias）被 Metal 后端在 `ggml_metal_device_supports_op` 中拒绝，不涉及这里的注意力内核；#32824（concat rows）、#31815（iPhone GPU 超时）与 bf16/f32 值类型重构互不相干。没有删除其他改动，22 项性能改动与 S1 回退仍是各自独立、可单独关闭的提交。本次 rebase 没有重跑基准测试。Llama-macOS 已 fast-forward 到 0.49.0（`6cb625b`），没有本地提交；其引擎目标升到 b12652，因此把 `build-app` 的构建号从 12375 提到 12688（`LLAMA_BUILD_NUMBER`、`LLAMA_BUILD_COMMIT` 指向本分支 HEAD），以满足 app 的 `isInstalled` 检查与 catalog 门槛。app 使用的全部 flag、路由和子命令都仍然存在，所以 app 不需要源码改动。

**Rebase 核查（28148b5f06）。** 分支从 `ae6a7ad2c5` rebase 到 `28148b5f06`（91 个上游提交，已过 b12776），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动。有 5 个提交碰 `ggml/src/ggml-metal/`。#33034 把 short mat-vec（K < 32，即 #32855 之后 Inkling 2 的加权和）的 lane 分摊到 src1 行上；该内核与行范围不同于 K3（q4_K / q5_K 的 2-3 个 src1 行，K 为完整长度）和 H4（NAX 矩阵乘的 2-64 行），两条路径都保留。K3 需要一处适配：它按 `nr1 > 1` 命名内核，而 #33034 现在让 short 路径也会 `nr1 > 1`，会去找并不存在的 `..._short_xr32`；后缀现在只由 `ggml_metal_op_mul_mat_xr_rows` 生成。#32942 只对短行保留 top-k scratch，#32947 用一个 command buffer 线程分块提交图，#33050 撤销 iPhone 的 command buffer 增加（#31815）；它们都不涉及矩阵乘、注意力、MoE、驻留或清零路径，所以 A1-A10、H3-H5 与 S2 保持不变。#30685 在设备 caps 里增加 `fast_async_host_input`，Metal 保持 false，`set_tensor` 仍走标记新缓冲区已写入的路径，S2-a 的跳过仍然正确。其余后端工作属于其他后端，另有 `graph_optimize` 的 scratch 预留 API（#31898），它预留调度器的计算缓冲区，不替代 A2 / A3 / I8 的 Metal 私有额外缓冲区或 S2-c 的驻留处理。共用的非 Metal 文件是 `common/chat.h` / `common/chat.cpp`（上游 #31564 改了 tool choice 解析、#32908 接受布尔 schema 值，本分支 `supports_reasoning_budget` 只挪了上下文行）、`tools/server/server-context.cpp`（#30997 在调度器里重试 prompt cache 恢复，本分支的新增在 `get_meta`）、`tests/test-backend-ops.cpp`（双方都新增用例，没有重复）以及 Web UI，其新提交（#32945、#32949、#33004、#33036 等）没有动关闭思考的路径或 `keepCacheThinkingOff`。除此之外没有源码冲突，只需同步本文档中的版本基座与提交哈希。本次 rebase 没有重跑基准测试。Llama-macOS 已在上游 0.49.0（`6cb625b`），没有本地提交，且上游此后没有新提交，因此 app 不需要 rebase；其引擎目标为 b12652，`build-app` 的构建号从 12688 提到 12779（`LLAMA_BUILD_NUMBER`、`LLAMA_BUILD_COMMIT` 指向本分支 HEAD），下一次构建即可报告新的基座。app 使用的全部 flag、preset 键、路由、子命令、模型状态值与 `version` 输出格式都仍然存在，它解析的 preset 报错信息也没有变化，所以 app 不需要源码改动。

**Rebase 核查（115deee8ec）。** 分支从 `28148b5f06` rebase 到 `115deee8ec`（61 个上游提交，已过 b12839），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动。有 4 个提交碰 `ggml/src/ggml-metal/`。#28898 为 FP8 / NVFP4 增加权重 scale，并在 MUL_MAT / MUL_MAT_ID 的 f32 结果上单独跑一个收尾 kernel；任何融合路径都会跳过它，因此 A5 的 GLU -> 矩阵乘融合现在在矩阵乘带权重 scale 时不再触发，与 #28898 给 MUL_MAT_ADD 融合加的判断一致（不带 scale 的矩阵乘——也就是实测的情形——仍然融合）。#33175 让融合组的并发检查覆盖组内每个节点，而不只是最后一个，于是 GLU 组也会检查它的 gate / up 输入；检查更严格，这里不需要改。#33217 让 ADD 链融合与批大小无关，#32533 在 `ggml_metal_supports_op` 里增加 BF16 src1 的支持检查；两者都不涉及这里测过的内核（A8 是 BF16 权重配 f32 激活，A6 是 BF16 的 K / V 缓存）。其余 57 个提交是服务器测试、chat 解析、其他后端（CUDA、HIP、SYCL、Vulkan、OpenCL、WebGPU、OpenVINO、Hexagon、zDNN）、新模型支持（Inkling 2、DFlash2、bailingmoe3 与 nvfp4 pass-through）、Web UI 与 CI；唯一到达这项工作的图级改动是 #30139（递推状态原地读取），它把缓存直接作为状态张量传入，不改变 A4 的任何内核。共用文件是 `tests/test-backend-ops.cpp`（双方都新增用例，没有重复）、`common/chat.*`（这段范围没有上游改动）与 `tools/server`（只有测试与 README 改动），以及 Web UI 的设置列表与 chat store（双方都是新增条目，位于不同函数），合并时两边都保留。本次 rebase 没有重跑基准测试。Llama-macOS 从 0.49.0（`6cb625b`）fast-forward 到 `7d029fc`（8 个上游提交：下载、GGUF 元数据、Sentry 挂起上报与 catalog 改动，都不涉及引擎），没有本地提交；其引擎目标仍为 b12652、下限 b11930，因此 `build-app` 的构建号从 12779 提到 12830，即目前有预构建 UI 资产的最新构建——基座构建 `b12840` 与本分支 HEAD 的 `b12885` 还不在 HF bucket 里，提到它们之上会让 UI 下载失败并沿用旧 dist。app 使用的全部 flag、preset 键、路由、子命令、模型状态值与 `version` 输出格式都仍然存在，它解析的 preset 报错信息也没有变化，所以 app 不需要源码改动；与之前一样，S1 的 UI 部分只在用本树以 `LLAMA_BUILD_UI=ON` 构建的 UI 中出现，`build-app` 并不是这样构建的。

**Rebase 核查（f727eab9af）。** 分支从 `115deee8ec` rebase 到 `f727eab9af`（125 个上游提交，已过 b12840），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动，分支仍是同样的 23 个代码提交。有 7 个提交碰 `ggml/src/ggml-metal/`。#33430 把 MUL_MAT / MUL_MAT_ID 的权重 scale 变成 `ggml_metal_op_mul_mat` / `ggml_metal_op_mul_mat_id` 的收尾步骤，这两个函数都在新的 `_impl` 外面加了一层 wrapper；我们在两个函数里的所有 hunk 都移进 `_impl`，这与 A5b 正面冲突——A5b 自己引入了 `ggml_metal_op_mul_mat_impl(ctx, idx, act_ready)`。A5b 的参数变成新 `_impl` 的第三个参数，公开 wrapper 传 `false`，同时 GLU 融合继续对带 scale 的矩阵乘不触发（这个判断在 #28898 的 pass 时就已经加了），于是带 scale 的矩阵乘满足新的 `n_fuse == 1` 断言。#33272 把 tensor API 的芯片名判断换成 Metal 4 / Apple10 family 判断；我们独立的 `has_nax` 探针（库里的 `kernel_nax_ok`）在它之上计算，不需要改，而未来的 Apple10 芯片默认就会启用 tensor 路径。#33534 删掉 head size 不是 32 倍数的量化 FA 内核实例；H5 只实例化 128/256/512，其 `kv_rows` 路径不受影响。#32977（第二次 pipeline cache 查找）、#33226（ELU / EXPM1 / XIELU 的 Taylor 级数）、#33189（短行的 soft_max 与 sum_rows 每行一个线程）与 #33178（FA bias API 清理，唯一碰到 Metal 的是 `supports_op` 的改名）都不改变我们的任何内核。共用的文件是 `tests/test-backend-ops.cpp`（双方都新增 `kv_rows` 用例，没有重复，四组全部保留）、`common/chat.*` 与 `tools/server/server-context.cpp`（干净合并）以及 Web UI（双方在不同位置新增设置）。本次 rebase 没有重跑基准测试。Llama-macOS 从 `7d029fc` fast-forward 到 `db73a59`（8 个上游提交；唯一涉及引擎的一条把固定的引擎从 b12652 提到 b12826，下限 b11930 不变），没有本地提交，因此 app 侧不需要 rebase；app 使用的全部 flag、preset 键、路由、子命令、模型状态值与 `version` 输出格式都仍然存在，它解析的 preset 报错信息也没有变化，所以 app 不需要源码改动。`build-app` 的构建号保持 12830（>= app 新的目标 b12826，且是有预构建 UI 资产的最新构建）。

**Rebase 核查（a274a3948f）。** 分支从 `f727eab9af` rebase 到 `a274a3948f`（27 个上游提交，至 b12992），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动，分支仍是同样的 23 个代码提交。有一个提交碰 `ggml/src/ggml-metal/`：#33608 让 FA 内核支持 BF16 的 K/V，并修复 `kv_rows` 的部分 chunk。它改 `fa_aux.metal`、`fa_common.metal`、`fa_vec_*` 内核与 FA 的分派，但不涉及 A1 的 NAX tensor 内核与 NAX 矩阵乘内核，所以 A1-A3、A5、A5b、A7-A10 与 I8 的内核不变。它与 A6、H3/H5 在分派处重叠：上游把 `use_kv_f16` 换成单一的 K/V 类型（`ggml_metal_op_flash_attn_ext_kv_type`、`_dequant_kv`），BF16 缓存经行 gather 后仍是 BF16，pad 缓冲区按 q slice 而不是按 cache stream 计尺寸。A6 的 BF16 pipeline 名仍按内核实际读取的类型取（打包 GQA 内核取缓存类型，反量化副本取 F16），H3/H5 对 GQA 路径关掉 `dequant_kv`，让打包内核按存储原样读缓存；GQA 内核不走的 gather 路径完全交给上游、不做改动。A10 的规则不变：#33608 把 BF16 预填充内核的 O 累加器改到 bfloat，那是 8x8 / vec 路径，不是 A10 在 head size 512 让位给的 tensor API 内核。其余 26 个提交是 server、Web UI、模型、Hexagon、OpenCL、CUDA、gguf-py 与版本号提升；唯一的非 Metal 共用文件是 `ui/apps/chat/src/lib/stores/chat/index.svelte.ts`，#33328 在其中加入归档后写回的几行、S1 在另一个函数加入零预算分支，合并时两边都保留，关闭思考的路径本身没有被改。源码冲突有两处，都在 `ggml-metal-ops.cpp`：A1 的 NAX pipeline 选择与 tensor pipeline 新增的 `kv_type` 参数，以及 H3/H5 的 `use_kv_f16` 与 `kv_type`；两处都保留上游的 `kv_type` 语义，再在其上叠加 NAX / GQA 的选择。本次 rebase 没有重跑基准测试。Llama-macOS 从 `db73a59` fast-forward 到 `57b0e43`（2 个上游提交：引擎固定值从 b12826 提到 b12970，以及 Delete 确认的修复），没有本地提交，因此 app 侧不需要 rebase；app 使用的全部 flag、preset 键、路由、子命令、模型状态值与 `version` 输出格式都仍然存在，所以 app 不需要源码改动。`build-app` 的构建号从 12830 提到 12970，即 app 新的目标。

**Rebase 核查（6e782a1e67）。** 分支从 `a274a3948f` rebase 到 `6e782a1e67`（101 个上游提交，至 b13085），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动，分支仍是同样的 23 个代码提交。有 10 个提交碰 `ggml/src/ggml-metal/`。#33533 为 MUL_MAT、MUL_MAT_ID、GET_ROWS、CPY、ADD 与 FLASH_ATTN_EXT 加入原生 F8_E4M3 支持，后续的 #33999（反量化优化）、#33990（稀疏 FA）、#34025（`kv_rows` FA）与 #33911（lightning indexer）只是扩展这条 F8 路径；我们的 NAX 内核都没有 F8 变体，所以这是一个新类型，不是对现有改动的重复。它与 A9（NVFP4 / TQ1_0）碰同一批类型列表与支持检查，合并时在每个列表里保留上游的 F8 条目和我们的 TQ1_0 条目，`GET_ROWS` 现在两者都接受。它还把 MMA 支持判断重构为 `ggml_metal_op_mul_mat_mma_type_supported(op)` 并加上源地址对齐检查，H4 的 NAX few-row 分派在新的、更严格的判断上仍然成立。#33917 为 F16/BF16 src0 增加直接的 tensor `mul_mm` 路径，把 src0 包成 device tensor、去掉 threadgroup 暂存；这与 A2（为量化权重转换 f32 激活）和 A8（从 1024 行起把 BF16 权重反量化成 f16 交给 NAX 内核）的行数/类型范围都不同，两者都保留；唯一的交集是 NAX 门槛以下的 F16 权重现在走上游的直接路径，而 A2 仍会转换它们的激活，这一点留待以后做 A/B，而不是在没有测量的情况下删除。#33887 修正 `kv_rows` 额外缓冲区的尺寸计算（改用 `ggml_row_size` 而不是 `ggml_type_size`），并让 vec 路径不再做行 gather；#33915 与 #33978 对非量化 KV 和稀疏路径都不再预留 F16 反量化 scratch。H3/H5 本来就在稀疏路径与 GQA 路径上关闭 `dequant_kv`，GQA 内核按存储直接读行，所以分派层继续叠加在上游的 helper 之上，不需要改动。出现了 3 处源码冲突：M1（`ggml-metal-device.m`，上游把 `GGML_OP_SET` 移到 `CPY/DUP/CONT` 之后，而 M1 给 `ggml_metal_op_mul_mat_id_use_mm` 加了 `has_tensor` 参数）、M2（`mul_mm_tensor.metal`，我们对冗余 `#ifdef GGML_METAL_HAS_TENSOR` 的清理与上游新增的 F8 BF16 实例冲突）与 A9（`ggml-metal-common.cpp`、`ggml-metal-device.m` 与 `mul_mm.metal`，两边往同一批列表里加类型）。三处都按“两边都保留”解决。非 Metal 的交集是 Web UI 设置常量（上游 #34000 给一个常量改名，S1 新增的键保留）与 `common/chat.*` / `server-context.cpp` 的干净合并；`common/arg.cpp` 在本段没有改动。patch-id 对比：23 个代码提交里有 16 个逐字节不变，A2、I8、S1 与 H4 只差一行上下文，M1、M2 与 A9 的差异来自冲突解决。本次 rebase 没有重跑基准。Llama-macOS 已经在其上游 HEAD（`57b0e43`，落后 0 个提交，没有本地提交），因此不需要 rebase：app 传入的全部 flag、使用的 `/models` 路由与状态值、preset 键以及它解析的 `version` 输出都没有变化，所以 app 不需要源码改动。分支基于 b13085，而 `build-app` 的构建号保持 12970（即 app 的目标，也是有预构建 UI 资产的最新构建），所以 app 会直接接受这个本地二进制。

**Rebase 核查（d264076740）。** 分支从 `6e782a1e67` rebase 到 `d264076740`（26 个上游提交；暂无 release tag 指向它，最新的 b13093 仍指向 `6e782a1e67`），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动，分支仍是同样的 23 个代码提交。26 个补丁全部逐字节原样重放（range-diff：26/26 相同），没有冲突。有 2 个提交碰 `ggml/src/ggml-metal/`：#34108 要求融合的 NORM 链里每个被省略的中间结果恰好被使用一次，这个判断在 `ggml_metal_fusion_check_norm` 内、只针对 NORM 融合；我们的 GLU_MUL_MAT 融合（A5b 的 SWIGLU）有自己的检查，不受影响。#33974 修复 `misc.metal` 中 ARGMAX 在全负无穷行上返回 -1 的问题，并在 `ggml.h` 注明 tie-breaking 依实现而定；这不是这里测过的内核。值得注意的一处交集是 #34106（common）：Apple 平台上释放的 state blob 改用 mmap 分配，munmap 立即归还页面——这与不零填充的改动互补（我们跳过加载时被触碰的页，上游在释放后归还页面），两者都保留。其余 23 个提交是 OpenVINO、Hexagon、SYCL、CUDA（GDN prolog 融合、MMQ stream-k、融合重叠检查）、Vulkan（rope 对齐、PowerVR、mul_mat_vec 反量化）、server（#34101 检查点精简、#33948 Anthropic 文本块归一化）、Web UI（#34107 浏览器工具与 `--agent`、#34091 MCP 内置、#34112 工具扩展点、#33750 工具结果链接）、模型（qwen2vl RMS epsilon、qwen4exp 融合 QKV）、RPC、gguf-py、convert 与 labels 的工作；都不涉及这里测过的内核。本次 rebase 没有重跑基准；Metal 开启的 `llama-server` 冒烟编译通过。Llama-macOS 已在其上游 HEAD（`57b0e43`，落后 0 个提交，没有本地提交），上游也没有新的 app 提交，因此不需要 rebase：app 完全不读取 `/props`，它传入的 `--agent` flag 仍然存在（#34107 保留它，并把 `--ui-agent` 降级为弃用 no-op，app 从未用过它），其余全部 flag、路由、preset 键与状态值都没有变化，所以 app 不需要源码改动。

**Rebase 核查（afb8137653）。** 分支从 `d264076740` rebase 到 `afb8137653`（3 个上游提交，至 b13119；暂无 release tag 指向它，最新的 b13119 仍指向 `d264076740`），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动，分支仍是同样的 23 个代码提交。27 个补丁全部逐字节原样重放（range-diff：27/27 相同），没有冲突。3 个提交都只在 Vulkan——#33170（topk_moe 的专家选择）、#33784（GCN 上 i-quant / K-quant 矩阵乘改用大 tile）与 #33710（qwen4exp 的 SIGMOID -> SCALE -> hc_post 链）——没有碰 `ggml/src/ggml-metal/` 下的任何文件，因此这里测过的内核都不变，Metal 侧的开关仍然有效。唯一的共享文件是 `tests/test-backend-ops.cpp`：上游给 `test_dsv4_hc_post` 加了 `gate_prescaled` 变体，本分支新增 `test_glu_mul_mat` 与 `MUL_MAT` / `MUL_MAT_ID` / `FLASH_ATTN_EXT` 用例，位于不同的结构体，合并时两边都保留。本次 rebase 没有重跑基准。Llama-macOS 已在其上游 HEAD（`57b0e43`，落后 0 个提交，没有本地提交），上游也没有新的 app 提交，因此不需要 rebase：引擎目标仍是 b12970，`build-app` 固定值已经是 12970，所以 app 不需要源码改动。

**Rebase 核查（c09e86b49d）。** 分支从 `afb8137653` rebase 到 `c09e86b49d`（4 个上游提交，至 b13119；暂无 release tag 指向它，最新的 b13119 仍指向 `d264076740`），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动，分支仍是同样的 23 个代码提交。28 个补丁全部逐字节原样重放（range-diff：28/28 相同），没有冲突。4 个提交都没有碰 `ggml/src/ggml-metal/` 下的任何文件：#33146 让 Web UI 里用 @ 提及选中的图片、音频、视频与 PDF 作为附件附上，#34052 在 CUDA 上融合 deepseek4 与 glm5-next 的 hyper-connection 前/后权重，#34178 让每个 UI 构建都包含 Hugging Face 分享（Docker、CI 与构建开关），#34182 让新对话的问候语不被选中；它们都不改变这里测过的内核，也不改变服务器接口。唯一的共享文件是 `tests/test-backend-ops.cpp`：#34052 在 `test_dsv4_hc_post` 旁新增了 hyper-connection 权重融合用例（`test_dsv4_hc_weights`），本分支新增 `test_glu_mul_mat` 与 `MUL_MAT` / `MUL_MAT_ID` / `FLASH_ATTN_EXT` 用例，位于不同的结构体，合并时两边都保留。本次 rebase 没有重跑基准。Llama-macOS 已在其上游 HEAD（`57b0e43`，落后 0 个提交，没有本地提交），上游也没有新的 app 提交，因此不需要 rebase：app 传入的全部 flag、`/models` 路由与状态值、preset 键、它解析的 `version` 输出以及它读取的 preset 报错信息都没有变化，所以 app 不需要源码改动。

**Rebase 核查（c0c90515ab）。** 分支从 `c09e86b49d` rebase 到 `c0c90515ab`（108 个上游提交，至 b13234，跨过 b13177 / b13178 / b13186 / b13190 与 b13209 五个 release tag），并逐个提交核对：没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，也没有让任何一项变得不必要，因此没有删除改动，分支仍是同样的 23 个代码提交。29 个补丁全部逐字节原样重放（range-diff：29/29 相同），没有冲突，但其中一处必须改写：H4 的行数门槛问的是 `ggml_metal_mul_mv_mma_type_supported()`，而上游 #33533（已在上一轮基座内）给它加了 F8_E4M3，few-row 内核却是按 `NAX_QTYPES` 实例化的、里面没有 F8_E4M3 —— 9 到 64 行 src1 的 F8_E4M3 矩阵会去要一个不存在的内核，在 `ggml_metal_encoder_set_pipeline()` 里 abort。H4 现在把 F8_E4M3 留在 MMA 路径（`ggml_metal_op_mul_mat_mv_nax_mr()` 里一行守卫），其余 28 个补丁未变。这 108 个提交只有一处碰 `ggml/src/ggml-metal/` —— #34164（qwen4exp 的 PLE 卷积改用 `ggml_conv_2d_dw_direct`，Metal 侧给 CONV_2D_DW 加了 BF16：`conv.metal` 的两个实例、`supports_op` 与两处断言）—— 是不同的算子，这里测过的内核都没有变；其余是 OpenCL / Vulkan / CUDA / Hexagon / SYCL / ZenDNN 的工作、模型与词表支持、mtmd 与 Web UI，以及两处不改变内存账目的分配改动（#34398 原地扩容调度器，#33256 给每个 split 各自的主机权重副本）。范围内还有：#33007 把 qwen4exp 的 QSA 选择改成 K/V 行列表，但它用 `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` 探测，Metal 因此仍走 mask 路径 —— H3/H5 用的按序列行列表不变 —— #31489 / #34328 / #34351 把服务模式挪进 `server-models.cpp`，离携带零预算能力位的 `/props` meta 更远。共享文件两边都保留：`tests/test-backend-ops.cpp`（上游 13 个提交加 CUDA、Vulkan、SYCL 与 qwen4exp 用例；本分支在各自的结构体里加 `test_glu_mul_mat`、MUL_MAT / MUL_MAT_ID / FLASH_ATTN_EXT 用例和 kv_rows 用例）、Web UI 的设置注册表（上游 3 个提交改的是别的条目，`keepCacheThinkingOff` 条目与键都没有被动过）与 `common/chat.cpp`（#34034 加了 ASR 提示词辅助函数、#32033 加了续写标记，都不在能力位探测走的 `common_chat_templates_apply` 路径上；`common/chat.h` 零改动）。`build-app` 增量编译 `llama-cli` 与 `llama-server` 通过；基准没有重跑。Llama-macOS 从 `57b0e43` fast-forward 到 `a369335`（14 个上游提交：Menu / ItemView / Settings / 通知的重构、`reclaimPort` 的精确 `llama` 名字、回环与版本解析的清理；没有本地提交），因此 app 侧不需要 rebase：app 只跟下界比较，更新的引擎会被直接使用，而它用到的全部 flag、路由、preset 键、版本格式、环境变量与 preset 报错文案都没有变化，所以不需要源码改动。

**Rebase 核查（60b2c97401）。** 分支从 `c0c90515ab` rebase 到 `60b2c97401`（195 个上游提交，即 `28148b5f06` 之后 650 个提交），并逐个提交核对。没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，因此没有删除优化提交，分支仍是同样的 23 个代码提交。除 A9 外，所有代码提交新增和删除的行都保持一致；A5 只是把测试辅助结构移进上游重写后的测试布局（H4 会注册它），S1 的 UI 改动与 H3/H5 在 range-diff 中显示不同只是因为它们的上游上下文变了，改动本身未变。这 195 个提交中的最后两个，#33281（WebGPU RWKV_WKV7）和 #35002（CI worker 数量），都没有碰我们的路径。

两处提交做了适配：

- **A9（改写）。** 上游 #29672 新增 `PTQ1_0`（另一种 group 128 的三进制类型），并在 Metal 的 `MUL_MAT`/`GET_ROWS` 门槛中明确拒绝它。TQ1_0 仍不受上游支持，所以 A9 保留其原生 Metal 支持，但在同样两处门槛中拒绝 `PTQ1_0`。旧 A9 还把 NVFP4 加回旧的 small-batch mat-vec 路径；上游 #32825 因为 NVFP4 在那里比通用内核慢 17-59%，刻意跳过该路径，所以删去那一行。NVFP4 的基础 Metal 路径仍归上游；剩余的 NVFP4 代码只把它接入本分支自己的 NAX mat-mat/few-row 路径。提交信息现在按这一现状描述，不再声称上游还没有 NVFP4。
- **A5（仅测试重放适配）。** 上游把原来的 `test_mul_mat_add` 区域换成了通用的 epilogue 与分支测试。A5 的 `test_glu_mul_mat` 辅助结构（后来由 H4 注册）保留在新测试旁，生产代码的 diff 未变。

这 195 个上游提交有 7 个触及 `ggml/src/ggml-metal/`，没有一个重复实现我们的内核：

- `77e37107f8` #33024 让 CPU/CUDA 的 MUL_MAT/MUL_MAT_ID 可以写 BF16 结果，同时让 Metal 拒绝非 F32 结果；A2/A3/H4 的 F32 输出契约不变。
- `dc93509adb` #29672 新增 PTQ1_0（处理见上）。
- `1c67757a49` #33624 修复 `misc.metal` 的 circular PAD 环绕，是不同算子。
- `c873d177e1` #34789 修复上游 `kv_rows` gather 在 head size 不是 16 的倍数时漏拷的问题。H3/H5 自己的 NAX GQA 读取路径使用 128-512 的 head size，仍然独立；两边改动都保留。
- `3f4c934b95` #34215 在 CPU/CUDA 上支持 BF16 的 SSM_CONV 与 GDN 输入，并让 Metal 只接受 F32 输入；A4 的 4-lane GDN 仍只处理 F32。
- `3f380df209` #34283 为 im2col 增加 BF16 目标支持，是不同算子。
- `b8d32bd4fb` #34985 让 Metal 依赖检查把恰好相接的半开内存区间视为不相交；它不改变保护 A5 原位融合的字节重叠判断。

范围内还有：#34973（`4fd791031e`）通过调整专家查找顺序，在 `llama-moe-cache` 中启用 Gate/Up/Swiglu 融合；它与 A5 的 Metal NAX 上 SWIGLU 到 down 投影的融合互补，不取代后者。Web UI 设置重构（#34115、#34924）保留 `keepCacheThinkingOff` 及其条目，聊天 store 改动（#34024、#33891）之后 S1 的零预算分支仍读取 `currentConfig` 并设置 `thinkingBudgetTokens = 0`。服务器与 common 改动（#31638、#34560、#32303、#33987、#34579）没有碰 S1 的 `/props` 能力探测或回退路径。共享文件合并后都没有丢掉我们的新增。

Llama-macOS 从 `a3693358f4` rebase 到 `2906a403ef`（5 个上游提交、0 个本地提交）。唯一触及引擎交互的 #166 用启动参数 `--api-key`/`--api-key-file` 或对应环境变量中的凭据给 app 自己的 HTTP 请求加认证；llama.cpp 早已对这些路由支持 `Authorization: Bearer`，这段上游范围也没有改认证中间件。app 仍调用系统的 `llama serve` 与 `llama fit-params -m ... -c ... -fitp on`；它传入的全部 flag、11 个 preset 键、`/models` 路由与 `status.value`/`status.failed` 字段、`version: ... (build N, commit ...)` 格式和 preset 拒绝文案都没有变化。因此 app 不需要源码改动；其余四个 app 提交（#163-#165、#167）只修缓存/下载的并发所有权和扫描。两个非阻断备注：app 的量名表早于上游新增的 PTQ1_0，未锚定的正则会把它显示成 TQ1_0；#166 也没有给 HTML 请求构造器里的 fetch 加认证。两者是新增格式或辅助面的后续项，不是现有引擎兼容的回归。本次没有重跑基准和测试。

**Rebase 核查（80d05b1e63）。** 分支从 `60b2c97401` rebase 到 `80d05b1e63`（117 个上游提交，即 `28148b5f06` 之后 767 个提交，已过 b13537 tag 9 个提交），并逐个提交核对。有 5 个提交碰 `ggml/src/ggml-metal/`：

- `8f504eec6c` #35093 为 Metal 加入 TQ1_0 三进制矩阵乘支持：`dequantize_tq1_0`、通用 `mul_mv` / `mul_mv_id` 内核、legacy 与 tensor `mul_mm` / `mul_mm_id` 实例（含 `prec_bf16` 的 id 变体）以及 TQ1_0 支持门槛。这些路径现在归上游所有，因此 A9 改写为提交 `09735e2f7c4d`（`+12 / -4`）：删除重复的本地 `dequantize_tq1_0`、`N_R0_TQ1_0`（改用上游的 4）、通用 `mul_mv` 实现和通用 `mul_mm` / `mul_mm_tensor` 注册。A9 只保留上游仍未覆盖的本分支路径：few-row MMA/NAX 内核、NAX mat-mat 与 Metal `GET_ROWS` 中的 TQ1_0，以及本分支自己的 NAX mat-mat / few-row 路由中的 NVFP4。上游 #35093 没有动 `GET_ROWS`（它仍然拒绝 TQ1_0），所以本地这项支持仍然必要。提交说明也已同步改写。
- `5ceda6dfc4` #33989 为 elementwise、RMS_NORM、ROPE、SET_ROWS 和 copy 算子增加 BF16 支持，并允许 norm 链融合使用 BF16。它没有改 `mul_mm*`、flash attention 内核或 GDN 内核，所以 A1-A10、I8、H4、H3/H5 与 K3 都保留；A5 的 GLU 融合仍要求 F32 输入输出，不接收 BF16。
- `e3f4539a85` #34822 让 k-quant `MUL_MAT_ID` mat-vec 每个 simdgroup 处理更多行，并为 K = 512 增加双 row-group 的 q5_K 路径。这是 MoE/id 分派，不是 K3 的 dense q4_K/q5_K 跨行 mat-vec，因此两者都保留；`mul_mv.metal` 唯一相邻的冲突通过同时保留上游 `kernel_mul_mv_q5_K_f32_rg_impl` 与 RG=1 wrapper、以及 K3 的 `_xr` 内核解决，K3 算法未改。M1、M2 与这次加速互补，阈值以后可以重新测量。
- `fae5626b73` #34426 为 CPY 增加 32x32 tile 的转置源拷贝与 F16<->BF16 copy 支持；是不同算子。新 CPY 路径仍经过会标记 S2-a 缓冲区已写入的同一个 buffer-id 函数，因此跳过清零仍然安全。
- `15a95b76b1` #35121 收紧 `CONV_TRANSPOSE_1D` 对连续输入的支持检查，不影响我们的算子。

测试套件被 `ef5421c58d` #35075 拆分：`tests/test-backend-ops.cpp` 变成 `tests/test-backend-ops/{main,common,gemm,conv,attention,recurrent,fusion,other,example}.cpp` 与 `common.h`。本分支的测试新增已重放进新布局：A5 的 `test_glu_mul_mat`（H4 注册）放在 `fusion.cpp`，H4 的大批量与 few-row `test_mul_mat` 用例放在 `gemm.cpp`，M1 的 token-tile 注释放在 `gemm.cpp`，H3/H5 的两条 `kv_rows` 用例放在 `attention.cpp`。没有测试被重复或丢弃，也没有恢复旧文件。

其余 111 个上游提交属于其他后端、模型/词表/mtmd、server/CLI、Web UI 与 CI，没有重复或取代其余任何保留优化。特别地，#26460（flash attention 解析为关闭时重建 KV cache）是内部布局修复，与 S2-a 互补而非替代；#34318（`--moe-cache-fit`）是 opt-in，不改我们使用的参数。 #35112 退役四个显示设置（`alwaysShowMessageStats`、`fullHeightBlocks`、`renderThinkingAsMarkdown`、`renderUserContentAsMarkdown`），但保留 `keepCacheThinkingOff` 及其注册条目，退役键迁移也不会碰它。`common/chat.*` 在这段范围没有改动，S1-fallback 的 `/props` `chat_template_caps.supports_reasoning_budget` 探测仍然有效：服务器仍要求模板暴露 thinking end tags 才接受 reasoning budget，`server_context::get_meta()` 仍是 `/props` 的路径。没有运行 `tests/test-backend-ops`；Metal 的 `llama-cli` 与 `llama-server` 增量编译通过，拆分后的 `test-backend-ops` 目标也只做了编译（未运行）。

Llama-macOS 已经在其上游 `main` HEAD `2906a403ef`（落后 0 个提交、无本地提交、工作区干净），因此 app 侧不需要 rebase，也没有可推送内容。引擎契约仍然成立：`llama serve`、`llama fit-params` 与 `llama version`、app 传入的全部 flag、11 个 preset 键、`/models` 路由与 `status.value`/`status.failed` 字段、`version` 输出格式和 preset 拒绝文案都未变化。 #34350（`llama serve` service mode）在没有模型参数时仍走前台 preset-router 路径，而 app 正是这样启动的；#166 的启动凭据认证仍然保留。因此不需要改动 app 源码。旧有的非阻断备注仍在：app 的量名表不认识 PTQ1_0，会把它显示成 TQ1_0；TQ1_0 本身已在表中，且本轮 Metal 仍不支持 PTQ1_0，因此留作后续。

**Rebase 核查（525dba5653）。** 分支从 `80d05b1e63` rebase 到 `525dba5653`（173 个上游提交，至 tag b13719；即 `28148b5f06` 之后 940 个提交），并逐个提交核对。没有上游改动重复或替代这 22 项性能改动或 S1 的零预算回退，因此没有删除优化，分支仍是同样的 23 个代码提交（加上 10 个文档提交共 33 个提交）。有四处上游改动需要适配我们的代码，全部折回对应的优化提交：

- #35659（`0dc183905788`）把不对齐的 `mul_mm` / `mul_mm_id` 矩阵加载改成带守卫的逐元素回退（`ggml_metal_mul_mm_is_aligned`、`bc_inp`）。A2（`e6ae6e8ebdf1`）与 M1 保留上游的对齐条件并删掉上游已删除的注释。A3（`1ff527f7a0d8a`）与 H4（`9f84a1c285a1`）现在在进入自建的 NAX mat-mat / few-row 内核之前也要求 `ggml_metal_mul_mm_is_aligned(src0)`，因为这些路径绕过通用 pipeline；不对齐的 view 留走通用逐元素路径。该 helper 从 `ggml-metal-device.h` 导出供共享选择代码使用。M2 使用通用 `mul_mm_id` pipeline，自动继承这个守卫。同一轮对齐检查也覆盖内部缓冲区：额外的 f16 / int8 缓冲区现在通过 `ggml_metal_op_mul_mat_extra_offset` 从 `GGML_PAD(ggml_nbytes(op), 32)` 开始（F32 结果若为奇数个元素，原起点只有 4 字节对齐）；A2 预留这段填充，A3 与 I8（`ab0a6ac3fab0`）的反量化权重和 int8 操作数都从该对齐起点偏移。A5（`b6f5553fec73`）还要求 gate 与 up 的 data 指针为 16 字节对齐，供其 int8 融合读使用；H4 要求 `src1->data` 为 16 字节对齐，供其 float4 激活读使用。
- #35077（`4aec11771dac`）用 `#if defined(GGML_METAL_HAS_BF16)` 包住上游 BF16 tensor FA 实例。A6（`a6d99b32edc3`）与 H3（`63e30c7c2922`）现在以同样的方式守卫 bfloat 的 `fa_nax_kv4` 重载、`fa_nax_kv_is_q` trait 以及所有 NAX / GQA 的 bfloat 实例，使 BF16 关闭时 `fa_tensor.metal` 仍可编译、Metal 后端仍可初始化（Llama-macOS 在 macOS 26 之前会设置 `GGML_METAL_BF16_DISABLE=1`）。H3 仍在 A10 之后重新加入 GQA 的 bfloat dk512 / dk576 实例，现在位于守卫之内；A10 仍让 head size >= 512 的 BF16 预填充留在 tensor 内核。
- #34944（`fea8bb72b5dc`）让 `GGML_OP_GLU` 可以原地分配。Metal 已有的分配依赖会把 gate 与 up 保留到融合的 GLU + MUL_MAT 之后，因此融合快路径仍有自己的结果缓冲区；另外 A5 现在在 FULL 模式检查 GLU 结果不与任一输入别名，否则回退到通用 GLU 与矩阵乘。A5b 把激活放进 GLU 结果缓冲区的做法不变。
- #34174（`20dfac56581d`）加入可选的映射文件稀疏 KV 缓存（`--kv-offload-dir`），其 clear 会把文件截断为零。S2-a（`2473003ae44e`）在 `params.kv_offload_dir` 非空时保留 `llama_memory_clear(..., true)`，只对其他缓存跳过清零（`false`），因此映射文件的 warmup K/V 仍遵循上游的零填充约定。

rebase 在 A2 与 M1 处停下（都与 #35659 删掉的注释和对齐 helper 相邻），折入守卫与偏移 helper 时又在 device.h、ops.h、ops.cpp、ggml-metal.cpp 与 fa_tensor.metal（A3、A8、A3b、A7、A10、H3）遇到相邻上下文冲突；全部按同时保留上游语义与我们的守卫解决。A7、A8、A10 自身的逻辑不变，只是围绕 BF16 守卫的位置调整。其余交集不需要改动：#35332（`12e4ac331a5de`）的 chat parser 重构保留了 `thinking_end_tags`，也保留了 S1 的 `/props` 回退使用的 `common_chat_templates_apply` 探测；#35675 从 UI 移除 Default reasoning 选项，但 `resolveReasoningEffort` 仍把 OFF 解析为 OFF，`keepCacheThinkingOff` 路径与零预算回退仍适用；#35777 只在聊天 store 重置 completion id；#34944 的 CUDA 部分只改融合分配，#26468（softmax 扫描合并）只在 CPU 路径，都不改变这里测过的 Metal 内核。其余上游提交属于其他后端、模型 / 词表 / mtmd、server / UI / CI，不碰我们的路径。没有运行 `GGML_METAL_MM_F16_ACT_DISABLE=1` / `GGML_METAL_MM_NAX_DISABLE=1` 的白盒验证；`build-app` 增量编译 `llama-cli` 与 `llama-server` 通过，且没有重跑测试套件、基准或 Metal shader。

Llama-macOS 从 `2906a403ef` fast-forward 到 `bfeef47117`（8 个上游提交、0 个本地提交、工作区干净），不需要 rebase。这 8 个提交是：不杀死持有端口的 llama 服务、引擎 pin 提到 b13499、512k / 1M 上下文档位、忽略规则清理、接受 `fit-params` 的额外列、只在下载无法恢复时报失败、启动扫描期间暂停 app-hang 检查，以及聊天模型默认 32k 上下文。引擎 pin 是 b13499（已经是 `525dba5653` 的祖先），下限是 b11930；rebase 后的引擎是 b13719，而 app 只与 target / floor 这两个下界比较。它传入的全部 flag（`--models-preset`、`--models-max`、`--models-memory-margin`、`--fit-target`、`--sleep-idle-seconds`、`--spec-default`、`--agent`、`--host`、`--port`、`--path`、`--log-file`）、子命令（`serve`、`fit-params`、`version`）、`/models` 路由与 `status.value` / `status.failed` 字段、11 个 preset 键、`version` 输出格式与 preset 报错文案都仍然存在且未变，因此 app 不需要源码改动，也没有需要推送的内容。


**Rebase 核查（b13733+2，fd36a77cf9f29）。** 分支从 `3aac6b7107c80` rebase 到 `fd36a77cf9f29`（7 个上游提交，即 `28148b5f06` 之后 956 个提交），并逐个提交核对：此前的 36 个提交全部以等价补丁重放（range-diff 36/36 一致）。这 7 个上游提交都没有碰 `ggml/src/ggml-metal/`。范围内包括 Vulkan 的 IQ mat-vec 格式（#34121）、SYCL DPAS 解码的 K/V 暂存（#34832）、CUDA 的跨 dim 3 批量 GEMM / 窄矩阵 / nvcc 规避（#35989、#36014、#36042）、可选的 BF16 激活（#33975）和采样的 top-k 快路径（#32458）。#33975 新增 `--act-type bf16`（默认 F32）；Metal 现有的 `supports_op` 契约要求 `MUL_MAT` 输出 F32，因此激活类型解析会回退到 F32，在默认路径上不替代也不改动 A2 / A3 / A8 / A10。唯一重叠的路径是 `common/common.cpp` 与 `tests/test-backend-ops/attention.cpp`、`gemm.cpp`，hunk 互不相交；没有删除或改写任何本地优化。Llama-macOS 仍在 `bfeef47117`（`origin/main`，0 个本地提交）；它的 `serve` / `fit-params` / `version` 契约、flags、11 个 preset 键、`/models` 路由与状态字段、版本格式和 preset 报错文案都没有变化，app 也不传这个新的可选 flag，因此不需要源码改动，也没有需要推送的内容。没有重跑测试、基准或 Metal shader。

**Rebase 核查（b13728）。** 分支从 `525dba5653` rebase 到 `b13728`（`3aac6b7107c80`，9 个上游提交，即 `28148b5f06` 之后 949 个提交），并逐个提交核对：此前的 33 个提交全部以等价补丁重放（range-diff 33/33 等价）。这 9 个上游提交都没有碰 `ggml/src/ggml-metal/`；范围内是 SYCL 与 OpenCL 工作、Vulkan 的 GATED_DELTA_NET 归约、granite 模型改动、`common` 里一处 `--moe-cache-fit` 修复、一个注意力测试和一行 SYCL 文档。另补了两处修复：`6a11902ec0495` 删除未加守卫的重复 BF16 dk512 NAX flash attention 显式实例化，保留 `GGML_METAL_HAS_BF16` 内的那一份；`3183a8df69424` 把 GATED_DELTA_NET 的 **pending-token replay** 交给上游 32-lane 内核（存在 `op->src[6] != nullptr` 时 `ggml_metal_op_gated_delta_net_use_lpr()` 返回 false）；MTP 拒绝草稿、重放 pending token 时，A4 的 4-lane 内核会算错递推状态。

MTP 回归在 Qwen4-35B-A3B Q8_0 + 外置 Qwen4 MTP sidecar 与 mmproj、4×16K server、开 MTP 上测得（macOS 27.4）。修复前，首个请求之后草稿接受率跌到 0/507，novel/echo 解码跌到 42.2/42.3 t/s（8K TTFT 3.905 s，4 路 102.8 t/s）。修复后一次完整跑测得 novel/echo 86.0/123.7 t/s、8K TTFT 3.909 s、4 路 152.8 t/s；草稿接受约为 novel 127/255、echo 166/177。同构建、同模型的直接预填充（单槽 128K 阶梯）在 2K/8K/32K/64K 为 2,216/2,038/1,830/1,741 t/s，相对 clean b13728 提升 +8.3% / +10.8% / +5.1% / +8.8%。这些是服务层测量，不替换前面的旧表；旧表没有在 b13728 上重跑，本次后续修复也没有运行 `test-backend-ops` 或困惑度/KL。本机把该分支的统一 `llama` 可执行文件（构建号 13728）作为 Llama.app 0.52.0 的外部引擎安装使用；App 自己管理的引擎仍是 b13499。`llama-server` 与统一 `llama` 编译通过。

## 5. 调研到的候选方案

调研来源：MLX（steel attention / gemm NAX 内核、`gated_delta` 内核、`gather_qmm`）、oMLX 0.7.1、uzu、BaseRT、MTPLX、dflash-mlx、mlx-dspark、vllm-mlx、mlx-vlm、FastVLM、llama.cpp 自己的 CUDA 后端（MMQ），以及 llama.cpp 的服务器和 Web UI 代码。

| 方面 | 候选方案 | 来源 | 结局 |
|---|---|---|---|
| 预填充注意力 | 寄存器常驻的 NAX flash attention | MLX `steel_attention_nax` | 保留（A1） |
| 预填充矩阵乘 | tensor mat-mat 使用 half 激活 | 自研 | 保留（A2） |
| 预填充矩阵乘 | 寄存器常驻的 NAX mat-mat，长 K 用 split-K | MLX `steel_gemm_fused_nax` / split-K | 保留（A3） |
| 预填充 GDN | 递推每状态行用更少的 lane | oMLX `gated_delta_pipelined` | 保留（A4） |
| 预填充矩阵乘 | INT8 激活 mat-mat | CUDA MMQ、uzu、oMLX oq_a8 | 保留（I8） |
| 预填充 | 激活直接写成下一个 mat-mat 的输入格式 | 自研 | 保留（A5） |
| 多轮缓存 | 关闭思考时不改变渲染出的提示 | 自研 | 保留（S1） |
| 启动 | 加载时不清零新分配的 KV / 递推状态 | 自研 | 保留（S2-a） |
| 启动 | 首次驻留请求放到后台 | 自研 | 保留（S2-c） |
| 并发 / 投机解码 | 2-3 行的跨行 mat-vec | 自研 | 保留（K3） |
| 短提示 | 小批次不做 f16 激活转换 | A2 的后续 | 保留（A2 门槛） |
| 投机解码 / 长上下文 | 共享 KV 头的 query 头打包进一个 NAX 注意力 tile | MLX 多行注意力的思路，自研 | 保留（H3） |
| 并发 / 投机解码 / 短提示 | 2-64 行在 NAX 上做矩阵乘，所有格式共用一个内核 | 自研，基于上游 few-row MMA | 保留（H4） |
| MoE 短批次 | MoE mat-mat 的使用门槛 | 自研 | 保留（M1） |
| MoE 预填充 | 每块更多条目，减少专家权重的反量化次数 | MLX `gather_qmm` 按专家分段的思路 | 保留（M2） |

不在本项目范围内：KV 量化（turboquant）、GPU 采样、MTL4 命令编码、媒体缓存。

## 6. 各项结果与取舍

第 6.1-6.5 节的单项与内核数据在 Qwen3.8-27B 与 gemma-4-26B-A4B 上测得，早于第 3.1 / 3.2 节的端到端数字；第 6.2 节中 Qwen MoE 模型的几行与第 3.3 节一起测得。

取舍规则：单项增幅在多轮中方向一致且超过 1.5%；作为其他显著优化前提的改动除外。

### 6.1 预填充，稠密模型（Qwen3.8-27B Q5_K_M，llama-bench `-fa 1 -ub 2048`，8k 上下文下 pp2048）

"单独" = 只开这一项、其余全关（A3 依赖 A2；I8 依赖 A2 和 A3；A5 依赖 A3）。"留一法" = 全部开启、只关这一项。正反序两轮，按每轮内的比值取均值。

| # | 单独（相对全关） | 留一法 |
|---|---|---|
| A1 | +4.5% | +3.5% |
| A2 | +12.1% | （A3/I8 的前提） |
| A3 | 相对 A2 +10.9% | （I8 的前提） |
| A4 | +1.8% | +3.4% |
| I8 | 相对 A2+A3 +26.2% | +32.2% |
| A5 | 相对 A2+A3 +0.4% | +2.7% |
| **全部开启** | **上游的 1.73 倍** | |

A4 单独开启只有 +1.8%，在完整组合中为 +3.4%：其他部分变快后，GDN 在总时间中的占比变大。A5 同理。

内核级（同进程交错 A/B，2048 行）：
- A1：flash attention q2048 x kv8192 21.6 -> 11.8 ms，kv32768 100 -> 55 ms（对比上游 tensor-API 内核）。
- A3：f16 GEMM 17408x5120 7.1 -> 6.1 ms（59.7 TFLOP/s，与 MLX 稠密 f16 NAX gemm 持平）；量化格式 gate/up 形状 +8-17%，down 形状（K = 17408，split-K）+15-22%。
- A4：GDN 每 2048 token 192 -> 97 ms。
- I8：每个 mat-mat 上 int8 路径是 f16 NAX 路径的 1.3 倍（纯 int8 NAX 吞吐为 f16 的 2.1 倍）。

### 6.2 注意力结构与 MoE（A1 / H3 的扩展，M1，M2）

| 项 | 模型 | 效果（开 vs 关） |
|---|---|---|
| A1 扩展到 head size 512 | gemma-4-26B-A4B | pp2048 @0 / @8k / @32k：+0.4% / +3.4% / +12% |
| H3（解码，2k / 8k / 16k / 32k） | Qwen3.8-27B（每 KV 头 6 个 query 头） | +5% / +3% / +6% / +8% |
| | gemma-4-26B-A4B（8 个） | +1.5% / +6% / +9% / +18% |
| H3（4 token 的一步，即投机解码验证） | Qwen / gemma | +6% 至 +55%（2k-32k），32k 时 1.2-2.0 倍 |
| M1（一步 16 / 20 / 24 / 28 token） | gemma-4-26B-A4B | +6% / +14% / +23% / +30% |
| M2（pp1024 / pp2048 / pp4096 / 8k 上的 pp2048，`-ub 2048`，64 条目的块 vs 32） | gemma-4-26B-A4B | 0 / +4.5% / +5~9% / +3~4% |
| | gpt-oss-20b MXFP4 | +24% / +29% / +37% / +18% |
| M1（一步 16 / 24 token，深度 0 / 8k） | Qwen3.6-35B-A3B | 16：-1% / +1%；24：+10% / +14% |
| | Qwen3.8-Flash-Next | 16：+8% / +14%；24：+26% / +28% |
| M2 门槛由每专家 128 个条目降到 32（pp2048 / pp4096，`-ub 2048`） | Qwen3.6-35B-A3B | +5.3% / +4.4% |
| | Qwen3.8-Flash-Next | +3.3% / +3.0% |
| | gemma-4-26B-A4B | `-ub 512` 下 pp2048 / pp4096：+1.2% / +1.2%；`-ub 2048` 下 pp512：+2.5%；`-ub 2048` 下 pp2048 / pp4096：0（本来就 >= 128 个条目） |

- H3：测于上游 #29510 之前，走的是稠密缓存路径（第 6.5 节）。
- M1：上游在 32 个 token 以下对每个（token, 专家）条目各读一遍专家权重；改用 mat-mat 后每块最多 32 个条目共用一次读取。12 token 时两个模型方向相反（-3% / +7%），所以门槛定在 16。两个 Qwen MoE 模型的 M1 数据是同一构建下与关闭 M1 的对比；16-24 token 时没有专家达到 32 个条目，与 M2 无关。
- M2：上游的 MoE mat-mat 每块最多 32 个条目，每块都要把专家权重反量化一次。每专家平均 32 个条目及以上时，64 条目的块在三种专家形状上对全部 25 种格式都更快（+1~26%，第 7.3 节）；16 个条目时半空的块得不偿失（慢 0~13%），所以从 32 起启用。Qwen 的 MoE 模型专家多而窄（256 选 8、512 选 10），2048 个 token 时每专家也只有 40-64 个条目，更高的门槛会把它们排除在外。按真实路由，Qwen3.6-35B-A3B 在 16 个条目时仍快 2.3%，但均匀路由在这里会变慢，所以门槛保持 32。

### 6.3 解码与服务路径（Qwen3.8-27B Q5_K_M）

| # | 效果（开 vs 关） | 测法 |
|---|---|---|
| S1 | 7k token 对话关闭思考后需要重新处理的 token：7330 -> 4（预填充 38.3 s -> 0.37 s） | Qwen3.8 的聊天模板，功能性改动 |
| S2-a | 就绪 2.96 -> 2.03 s（-31%）；常驻内存 21 GB -> 3.3 GB | App 参数，各 2 次 |
| S2-c | 就绪 2.24 -> 2.01 s（-10%） | 同上 |
| K3 | 每步耗时：2 行 57.7 -> 42.5 ms（+36%），3-32 行 +3-5% | llama-bench，正反序 |
| H4 | 每步耗时：12 / 16 / 24 / 32 / 48 / 64 行 90.9 / 93.5 / 200.3 / 199.3 / 201 / 207 -> 52.8 / 56.0 / 74.3 / 82.0 / 132 / 145 ms；2-8 行 +5-16% | 同上 |
| H3 | 开 MTP 解码：30k 27.9 -> 31.2 t/s（+11.9%），8k 26.3 -> 27.5（+4.8%）；输出文本逐字节相同 | 固定提示，正反序各 2 轮，#29510 之前 |
| A2 门槛 | 128 行以下保持 f32 激活，避免额外的转换派发；每步耗时 12-96 行快 2-6% | llama-bench |
| 并发（K3：2 路；H4：4 路开 MTP） | 2 路 +18%（K3），4 路开 MTP +42%（H4 与 H3） | 同一轮次内的比值 |

S2-c 依赖 S2-a：清零会触碰页面，缓冲区就不再是"新的"，所以只关 S2-a 时 S2-c 不起作用。K3 与 H4 按格式和行数分工（第 7 节）：q5_K 在 2 行走 K3，3 行起走 H4。

### 6.4 其余改动的数据

以下改动的效果数据来自各自的测量（提交说明），测于同一台机器。

- **A6 BF16 K/V 的 NAX 注意力**：预填充和 GQA 内核直接读 BF16 缓存、在寄存器里转成 f16（钳到 f16 范围）；与 F16 缓存 logits 的 KL 为 Qwen 0.00054、gemma 0.056，与同一 BF16 缓存上的 tensor 内核同量级。
- **A8 BF16 权重的 NAX mat-mat**：1024 行起把权重转一次 f16 后走 NAX，不使用 int8 变体。
- **A7 MLA 形状 192/128、576/512 的 NAX 注意力**：K、V 头维分别拆分；GQA 内核仍只做等头尺寸。
- **A9 TQ1_0 / NVFP4 权重**：上游现已提供标准 Metal TQ1_0 路径（#35093）与 NVFP4 路径（#32825）；本分支把 TQ1_0 接入自己的 MMA / NAX few-row 内核与 Metal GET_ROWS，并把 NVFP4 接入自己的 NAX mat-mat / few-row 路径。
- **H5 量化 K/V 缓存的 GQA 注意力**：q4_0 / q4_1 / q5_0 / q5_1 / q8_0 / iq4_nl 缓存按原格式读、在寄存器内反量化；q8_0 缓存 tg64 @32k：gemma 93.3 对 vec 内核 73.0（#29510 之前）。
- **H3b GQA 内核重写**：每个 threadgroup 最多 8 个 16 行 tile（head size 512 为 4），沿网格分块，KV 份数在运行期取 min(32, 1024/ne01)；16 token 一步 @32k：gemma 188 -> 427 t/s（#29510 之前）。
- **A3b int8 门槛降到 448 行**：448-896 行每个 mat-mul +12-47%。
- **A5b 融合 GLU 写回原位**：激活写进 mat-mat 自己的 f32 结果，消除与 gate/up 释放后的内存竞争。
- **A10 BF16 + head size 512 / 576 + 超过 32 个 query 的预填充**让回 tensor 内核：gemma pp2048 在 8k / 32k 上下文下上游快 6% / 16%。

### 6.5 上游 kv_rows 之后的 GQA 注意力

上游 #29510（`1b6935b227`，"flash_attn_ext_rows"，2026-11-03 合入）在开启 flash attention 时，为统一 KV 缓存的每个 ubatch 给 FLASH_ATTN_EXT 传入一份 K/V 行列表（`kv_rows`）。llama-server 默认使用统一 KV 缓存，所以这就是 Llama.app 与服务器的路径。按位置读缓存的内核无法在那里运行。上游自己没有 GQA 内核（PR #30645 与 #30728 仍未合入）。

所以内核会读这份列表：每个 lane 在每个块里查出自己那几列 K/V 对应的缓存行。它接手原本由 vec 内核处理的小批次；更大的批次仍走上游的"收集到 F16 + 稠密内核"（A1 在收集后的行上运行）。第 3 节的解码数字与第 6.2-6.4 节的 H3 / H5 / H3b 数字都测于 #29510 之前，走的是稠密缓存路径。

通过 `kv_rows` 的测量（Qwen3.8-27B Q5_K_M，`llama-batched-bench -fa on -kvu -ntg 64`，M5 Max，自动电源模式，GQA 开 vs `GGML_METAL_FA_GQA_DISABLE=1`，各 4 次，开关交替，取中位数，解码 t/s）：

| 深度 | 序列数 | GQA 开 | GQA 关 | 增幅 |
|---|---|---|---|---|
| 8192 | 1 | 21.9 | 20.4 | +7% |
| 8192 | 4 | 59.0 | 49.8 | +18% |
| 32768 | 1 | 21.2 | 16.8 | +27% |
| 32768 | 4 | 43.8 | 38.5 | +14% |

这组数据噪声大：后台有 Spotlight 索引和另一个应用在运行，绝对值波动很大。16 组开/关配对中有 14 组是开更快。通过 `kv_rows` 的投机解码验证（单序列、4 token 一步）没有测。`test-backend-ops -o FLASH_ATTN_EXT` 在 Metal 上 5100/5100 通过，其中新增两个 `kv_rows` 用例（head size 256、2 个 KV 头、每 KV 头 6 个 query 头，即 Qwen3.8-27B 的结构；F16 与 Q8_0），走的是 GQA 内核。

## 7. 量化格式

### 7.1 各改动覆盖的格式

- **与权重格式无关**：A1、H3（注意力，只看 F16 K/V；H5 增加 q4_0 / q4_1 / q5_0 / q5_1 / q8_0 / iq4_nl 缓存，通过 `kv_rows` 时不含 iq4_nl 与 BF16）、A4（GDN）、A2 与 A2 门槛（激活转换）、S1、S2-a、S2-c。
- **A3 / I8 / A5（>= 1024 行的预填充）**：F16 与 25 种量化格式：q4_0、q4_1、q5_0、q5_1、q8_0、q1_0、q2_0、mxfp4、nvfp4、q2_K、q3_K、q4_K、q5_K、q6_K、iq1_s、iq1_m、iq2_xxs、iq2_xs、iq2_s、iq3_xxs、iq3_s、iq4_nl、iq4_xs、tq1_0、tq2_0（nvfp4 与 tq1_0 经 A9 接入；I8 不含 F16）；BF16 经 A8 接入（不走 I8）。权重先经各格式的反量化函数转成 f16，所以每种格式只需要一个反量化实例。
- **M1 / M2（MoE）**：上游 MoE mat-mat 支持的全部格式；M2 在 25 种格式上逐一测过（第 7.3 节）。
- **H4（2-64 行）**：few-row 内核支持的全部 28 种格式（上面 25 种加 f32、f16、bf16），按格式和行数开启：

| 行数 | 开启的格式 |
|---|---|
| 33-64 | 按格式的上限：64（q4_0、q4_1、q5_0、q5_1、q8_0、q2_K、q4_K、q5_K、q6_K、f16、bf16、tq1_0、tq2_0、q1_0、q2_0），56（mxfp4、nvfp4、iq4_nl、iq4_xs、iq2_xxs、iq2_s），48（q3_K、iq3_xxs、iq3_s、iq1_s），40（iq2_xs、iq1_m）；f32 不开 |
| 17-32 | 全部 28 种 |
| 9-16 | 全部量化格式（f32 / f16 / bf16 不更快，保持原路径） |
| 2-8 | iq 系列、q1_0、q2_0（2 行起）；q2_K、tq1_0、tq2_0、q5_K（3 行起）；q6_K（2-4 行） |

- **K3（2-3 行）**：q4_K（2-3 行）、q5_K（2 行）。

### 7.2 稠密矩阵乘的内核级数据（合成权重，M5 Max，满功率，相对原路径的速度比）

| 格式 | 2-8 行：H4 / 原路径 | 9-16 行：H4 / MMA | 17-32 行：H4 / mat-mat | 33-64 行：H4 / mat-mat | 2048 行：A3+I8 / mat-mat |
|---|---|---|---|---|---|
| f32 | 0.99-1.01x | 1.01-1.02x | 1.10-1.14x | - | - |
| f16 | 0.97-0.99x | 0.98x | 1.60-1.62x | 1.11-1.38x | 原有覆盖 |
| bf16 | 0.99-1.00x | 0.97-0.99x | 1.63-1.68x | 1.19-1.50x | - |
| q1_0 | 1.01-1.56x | 2.13-2.41x | 2.67-3.32x | 1.42-1.96x | 1.42x |
| q2_0 | 1.16-1.49x | 2.17-2.28x | 2.65-3.06x | 1.43-1.79x | 1.44x |
| q4_0 | 1.00-1.17x | 1.64-1.74x | 2.35-3.11x | 1.35-1.74x | 原有覆盖 |
| q4_1 | 0.99-1.22x | 1.58-1.62x | 2.27-2.89x | 1.27-1.77x | 原有覆盖 |
| q5_0 | 0.92-1.00x | 1.71-1.72x | 2.27-2.56x | 1.23-1.48x | 原有覆盖 |
| q5_1 | 0.94-1.02x | 1.62-1.66x | 2.17-2.44x | 1.17-1.42x | 原有覆盖 |
| q8_0 | 0.92-0.93x | 1.09-1.13x | 1.90-2.16x | 1.21-1.46x | 原有覆盖 |
| mxfp4 | 0.94-1.02x | 1.56-1.58x | 1.88-2.23x | 1.07-1.26x | 1.41x |
| q2_K | 0.93-1.40x | 1.77-2.04x | 2.38-2.91x | 1.35-1.63x | 1.46x |
| q3_K | 0.91-1.12x | 1.69-1.73x | 1.63-1.93x | 1.01-1.09x | 1.49x |
| q4_K | 0.80-1.04x | 1.48-1.49x | 2.13-2.52x | 1.23-1.45x | 原有覆盖 |
| q5_K | 0.88-1.22x | 1.62-1.74x | 1.92-2.37x | 1.14-1.37x | 原有覆盖 |
| q6_K | 0.99-1.68x | 1.55-1.56x | 1.73-2.08x | 1.11-1.20x | 原有覆盖 |
| iq1_s | 1.10-1.44x | 1.94x | 1.75-2.13x | 1.00-1.23x | 1.45x |
| iq1_m | 1.00-1.31x | 1.92-2.00x | 1.71-2.07x | 1.01-1.16x | 1.43x |
| iq2_xxs | 0.96-1.25x | 1.86x | 1.65-2.24x | 1.11-1.23x | 1.41x |
| iq2_xs | 1.02-1.42x | 1.93-2.06x | 1.65-1.98x | 0.99-1.14x | 1.41x |
| iq2_s | 1.08-1.32x | 1.71-1.94x | 1.97-2.29x | 1.04-1.27x | 1.42x |
| iq3_xxs | 1.05-1.25x | 1.83-1.87x | 1.75-2.21x | 1.00-1.19x | 1.45x |
| iq3_s | 1.06-1.23x | 1.87-1.91x | 1.63-2.10x | 1.01-1.18x | 1.43x |
| iq4_nl | 0.98-1.15x | 1.57-1.65x | 1.84-2.34x | 1.06-1.27x | 1.45x |
| iq4_xs | 0.99-1.17x | 1.68-1.71x | 1.83-2.23x | 1.07-1.16x | 1.44x |
| tq2_0 | 0.65-1.25x | 2.06-2.09x | 2.51-2.95x | 1.41-1.71x | 1.43x |

- 形状 17408x5120 与 5120x17408，两轮取均值；范围是各行数中的最小与最大。2-8 行一栏是对所有格式测得的结果，只有第 7.1 节列出的格式和行数实际开启；33-64 行一栏是开启范围内的结果。
- "原有覆盖"表示该格式在 A3/I8 最初就已支持，其效果见第 6.1 节。nvfp4 与 tq1_0（A9）走同样的内核，经 `test-backend-ops` 校验，但本表未计时。
- 2-3 行跨行 mat-vec（K3）：q5_K 在 2 行比原路径快 21%，3 行快 6%（3 行 H4 更快，所以 3 行用 H4）。

### 7.3 MoE 矩阵乘的内核级数据（M2：64 条目的块 vs 32 条目，合成权重，均匀随机路由）

形状：gemma-4 的 gate_up（128 专家选 8，K = 2816，N = 1408）与 down（K = 704，N = 2816），gpt-oss（32 专家选 4，K = N = 2880）。K 不是 256 倍数的形状无法存放 K-quant 和大多数 IQ 格式，这些格式只测 gemma gate_up。每格依次是每专家平均 16 / 32 / 64 / 125 个条目（gemma T = 256 / 512 / 1024 / 2000 个 token，gpt-oss T = 128 / 256 / 512 / 1000）。每个进程先连续运行 1 s 再计时，让 GPU 频率稳定下来；30 次的中位数，正反序两轮的中位数，满功率。两种块大小的输出校验和完全一致。

| 格式 | gemma gate_up | gemma down | gpt-oss |
|---|---|---|---|
| q4_0 | -9%/+6%/+5%/+9% | -7%/+5%/+6%/+10% | -5%/+6%/+6%/+8% |
| q4_1 | -7%/+5%/+9%/+9% | -4%/+4%/+7%/+9% | -6%/+5%/+7%/+8% |
| q5_0 | -0%/+15%/+17%/+19% | -1%/+11%/+19%/+21% | -5%/+15%/+18%/+21% |
| q5_1 | -1%/+13%/+13%/+19% | -2%/+13%/+20%/+21% | -2%/+12%/+15%/+21% |
| q8_0 | -3%/+3%/+8%/+13% | -2%/+1%/+6%/+13% | -3%/+1%/+10%/+15% |
| mxfp4 | -8%/+16%/+19%/+25% | -5%/+11%/+17%/+21% | -6%/+13%/+19%/+26% |
| q2_K | -3%/+11%/+12%/+14% | - | - |
| q3_K | -1%/+18%/+21%/+26% | - | - |
| q4_K | -6%/+10%/+13%/+19% | - | - |
| q5_K | -2%/+16%/+23%/+25% | - | - |
| q6_K | -3%/+8%/+15%/+20% | - | - |
| iq1_s | -6%/+11%/+13%/+16% | - | - |
| iq1_m | -5%/+13%/+15%/+18% | - | - |
| iq2_xxs | -7%/+7%/+15%/+17% | - | - |
| iq2_xs | -2%/+12%/+14%/+17% | - | - |
| iq2_s | -4%/+12%/+14%/+17% | - | - |
| iq3_xxs | -5%/+12%/+14%/+17% | - | - |
| iq3_s | -3%/+13%/+15%/+18% | - | - |
| iq4_nl | -12%/+8%/+16%/+21% | -5%/+7%/+16%/+19% | -9%/+8%/+14%/+20% |
| iq4_xs | -13%/+8%/+16%/+21% | - | - |
| q1_0 | -5%/+5%/+3%/+5% | - | - |
| q2_0 | -8%/+7%/+6%/+8% | -9%/+5%/+7%/+9% | -7%/+7%/+3%/+10% |
| tq2_0 | -1%/+14%/+13%/+16% | - | - |
| f16 | +0%/+4%/+8%/+15% | +1%/+1%/+6%/+10% | +1%/+5%/+8%/+16% |
| bf16 | -0%/+3%/+5%/+11% | +0%/+1%/+4%/+9% | -0%/+4%/+3%/+11% |

### 7.4 解码 mat-vec 的带宽（单 token）

单 token 解码的矩阵乘受带宽限制，原有的 mat-vec 内核在各格式上已接近可持续带宽：f16 约 545 GB/s，q4_K 528，q8_0 524，q5_K 501-531，q6_K 507-520（同一场次，合成权重）。q5_K / q6_K 的内核参数调优最多只有 +0.9%，所以那一轮没有改动单 token 路径；后来的 Q8_0 行块优化见第 7.5 节。

### 7.5 Qwen4-35B-A3B Q8_0：行块 mat-vec 与启动参数调优（2026-12-28）

测量环境同上，使用 `/Users/li/models/Qwen4-35B-A3B-GGUF`（Q8_0 主分片 + `mtp-Qwen4-35B-A3B-Q8_0.gguf`），`-fa on`，代码为 `3ecbdd6e5a`（Q8_0 行块提交）。GPU 频率在空闲与持续负载之间会漂移最多约 25%，所以下面的 A/B 都至少交替三轮并取中位数。

- **Q8_0 mat-vec 行块。** 稠密 `MUL_MAT` 与 `MUL_MAT_ID` 的 Q8_0 mat-vec 现在每线程组处理 4 行权重（`N_R0_ID_Q8_0 = 4`，原为 2 行），一次激活加载与归约供四行复用。`GGML_METAL_MM_Q8_R4_DISABLE=1` 可恢复两行内核。三轮交替测得普通解码（`-p 0 -n 128 -b 2048 -ub 512/2048`）从 **82.72 提升到 84.29 t/s（+1.9%）**；MTP 服务器（`-np 1 -c 8192 -b 2048 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 3`）新旧各交替两次、接受率相同（novel 0.27711，平均长度 1.83；echo 0.684，平均长度 3.04）：**novel 70.3 → 74.3 t/s（+5.7%）**，**echo 117.2 → 121.7 t/s（+3.9%）**。
- **预填充 ubatch。** `llama-bench -p 2048 -n 0 -b 2048` 从 **`-ub 512` 的 2342.8 t/s 提升到 `-ub 2048` 的 2972.5 t/s（+26.9%）**。`-p 8192 -b 4096` 下，`-ub 2048` 与 `-ub 4096` 按两种顺序测得 2210.8/2437.3 对 2372.4/2496.3 t/s（+2.4%～+7.3%）。`common` 的默认 fit 会在内存允许时把未显式指定的 ubatch 自动提高到最多 2048；`llama-bench` 默认是 512，需要显式指定。只有在长提示且统一内存有余量时才建议用 `-b 4096 -ub 4096`。
- **MTP 草稿长度。** 同一服务器、两种标准提示下，`--spec-draft-n-max 1/2/3` 的解码速度为 **novel 89.5 / 82.0 / 74.3 t/s**，**echo 105.2 / 112.8 / 121.7 t/s**。创作类文本用一个草稿更快，精确复制用三个更快。`--spec-draft-p-min` 取 0.1 / 0.5 / 0.8 都没有超过这些点，因此保留默认 `n_max=3`；可以按工作负载选择，或以 2 折中。
- **检查。** `test-backend-ops -b MTL0` 的定向 Q8_0 用例：`MUL_MAT` 256/256、`MUL_MAT_ID` 151/151 通过。完整 `MUL_MAT_ID` 运行还报告 33 个 `f8_e4m3` 失败，位于本次未改动的路径。

### 7.6 借鉴 Splash 的后续调研：投机查找与 Qwen4 发现（2026-12-28）

Splash 1.9.2 是独立运行时，不是可直接搬入的 `ggml-metal` 内核。它在同一份权重上的本地 Q8_0 报告测得约 9.2k 预填充、153.7 novel 解码、582 echo 解码；README 的 7.5k 预填充表用的是 UD-Q4_K_M，所以只有同权重报告适合横向比较。源码审阅显示，剩余差距主要来自：加载后持久化的 int8 权重平面直接供 int8 MMA 读取（没有每次调用的 Q8_0 反量化、WHT 或临时副本）、MoE gate/up 的 int8 路径、块化 GDN 预填充，以及带 prompt lookup 的 DFlash2 树。ANE 预填充不适用于 Qwen4 的 MoE，llama.cpp 侧也已经使用 ubatch 2048。这些内核改写本轮没有尝试。

可移植的部分已经实测。llama.cpp 已实现 `draft-dflash2`，所以把本机 `incoai/Qwen4-35B-A3B-DFlash2` 检查点转换为新文件 `/Users/li/models/Qwen4-35B-A3B-GGUF/dflash2-Qwen4-35B-A3B-BF16.gguf`（81 个张量，BF16；target layers 20/24/28/32/36，`attn_input`），没有改动已有文件。同一服务器参数（`-np 1 -c 8192 -b 2048 -ub 2048 -fa on`）和标准 novel/echo 提示下：

| 投机解码配置 | novel t/s | echo t/s |
|---|---:|---:|
| MTP `n_max=3`（此前最佳） | 74.3 | 121.7 |
| MTP `n_max=1` + `ngram-simple` `size_n=3`、`size_m=20` | **91.2** | **283.6** |
| DFlash2 `n_max=4` | 79.1 | 140.2 |
| DFlash2 `n_max=4` + `ngram-simple` `size_n=3`、`size_m=16` | 81.3 | 165.5 |
| DFlash2 `n_max=4` + `ngram-simple` `size_n=3`、`size_m=20` | 81.3 | 264.6 |
| MTP `n_max=3` + `ngram-simple` `size_n=3`、`size_m=20` | 74.6 | 185.7 |

目前实测最好的组合是 `--spec-type draft-mtp,ngram-simple --spec-draft-n-max 1 --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 20 --spec-ngram-simple-min-hits 1`。`ngram-simple` 在提示重复时提供查找链，因此 echo 提升很大；这一项比其他行更依赖提示内容，不宜当作通用速率。单独 MTP `n_max=1` 保持早先的 novel/echo 取舍（约 89.5/105.2 t/s）；DFlash2 的 `n_max` 3/4/5/7 扫描得到 novel 79.2/79.1/75.3/67.3、echo 131.7/140.2/141.9/140.9 t/s，可用范围是 3 或 4。本轮没有改源码或默认值，转换后的草稿和混合参数是本地运行时资产。Splash 式 Q8_0 直接 int8 稠密 / MoE 内核和树验证仍是后续代码轮次的主要候选。

### 7.7 后续实现轮次：MTP 自动上限与 Q4_0 shadow head（2026-12-28）

直接读取 Q8_0 int8 权重码的稠密原型已经实现并实测，随后回退。它把存储的 int8 权重码直接作为 int8 MMA 操作数，按 32 值块量化激活，不做 Walsh-Hadamard 变换；所有 `MUL_MAT` Q8_0 测试都通过（配合 `GGML_METAL_MM_NAX_MIN_ROWS=1` 为 256/256）。但在 Qwen4 上，新内核的 pp2048 约为 2,857 t/s，而 `GGML_METAL_MM_Q8_DIRECT_DISABLE` 回退路径为 3,173 t/s、旧二进制为 3,169 t/s，倒退约 10%。M = 2048 时旧的权重转换已被摊薄，而每 32 个值折叠一次 scale（旧路径为每 128 个值）成为主要开销。树中不保留直接内核或对应环境开关。

单头 MoE MTP 的默认草稿长度现在上限为 1（`d53c8e959c`）。上限只在只有一个 MTP 头、草稿模型为 MoE 且用户未显式给出 `--spec-draft-n-max` 时生效；显式选项仍然优先。在标准提示上，新默认的 novel 为 86.0 t/s、echo 为 101.7 t/s，显式 `n_max=3` 为 69.7 / 114.0 t/s：不用查找时 novel +23%、echo -11%。配上 `ngram-simple` 时，之前测得的 `n_max=1` 混合配置在两个提示上都更好（91.2 / 283.6 对 74.6 / 185.7），因此这个默认值针对常见的单头 MoE 场景。`test-arg-parser` 通过。

还离线测试了 Q4_0 shadow output head，没有改动源码。新 sidecar `/Users/li/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0-head-Q4_0.gguf` 保留 MTP 权重的 Q8_0，只把 `output.weight` 改成 Q4_0（1.6 GB 对 1.9 GB）。生成命令为 `llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q8_0 mtp-Qwen4-35B-A3B-Q8_0.gguf <new> Q8_0`。目标模型仍是 Q8_0。默认 MTP `n_max=1` 下，带 shadow head 的对照中位数为 89.7/103.4 t/s，不带时为 87.0/101.4 t/s（三组一致的新旧对照里 novel +2.7%~4.1%，echo +2.4%~4.0%）；另一次运行的 novel 出现 52.4 t/s 异常值，但接受计数相同，按系统/时钟噪声处理。草稿接受率略有上升（novel 0.5875→0.6076，echo 0.8613→0.8750）。这是可选的本地文件，不是默认配置。

MoE Q8_0 int8 内核和 Metal `ggml_internal_top_k_rows` 在这一轮完成了调研但尚未实现。稠密实验说明，单靠省去权重变换在大 M 时并不能获益；MoE int8 更值得尝试，因为 ubatch 2048 时每个专家平均只有约 64 个 entries，但端到端收益仍不确定。其中 top_k_rows 已在下一轮实现，见第 7.8 节。

### 7.8 Metal `top_k_rows` 与 Qwen4 KV row-list（2026-12-28）

Metal 后端现在实现了 Qwen4 QSA 选择使用的内部 op `ggml_internal_top_k_rows`。实现遵循 CPU/CUDA 语义：`n_group == 1` 时按 pick 索引排序并保留 pick 槽位；`n_group > 1` 时按组建立每个 pick 的行位图，按 pick 索引升序输出每个 live pick 一次，再写各行的 extra cells 和 padding。支持 I32 列表与 F16/F32 mask、全部可选 `score`/`blocks`/`extra` 输入、任意输出行 stride，以及 `n_group` 1 到 32。临时缓冲追加到 op 分配中（后端分配器现在允许自定义 op 扩容）；分组路径使用每组位图，单行路径使用每行 picks 缓冲。

`test-backend-ops -b MTL0 -o ggml_internal_top_k_rows` 的 57 个用例全部通过，包括 4K/32K/128K 的 Qwen4 QSA 形状、重复与 dead picks、不完整分组、可选输入和 F16/F32 mask。Qwen4 以 `-fa on` 启动时日志现在显示 `Flash Attention over K/V rows enabled`，不再回退到稠密 mask。

收益随上下文长度变化。同一模型和参数（`-b 2048 -ub 2048 -fa on`，llama-bench，两次重复、两种顺序）的 prefill 中位数为：

| 上下文 | 启用 row-list | `LLAMA_KV_ROWS_DISABLE=1`（dense mask） | 变化 |
|---:|---:|---:|---:|
| 4K | 2,227.1 t/s | 2,311.9 t/s | -3.7% |
| 8K | 2,624.1 t/s | 2,579.9 t/s | +1.7% |
| 32K | 2,090.5 t/s | 1,999.6 t/s | +4.5% |

4K 回退来自 row-list mask 的形状：`n_group = 8` 时列表宽 18,432 cells，而 4K 稠密 mask 只有 4K；因此 row-list 在长上下文明显获益，但短 prefill 不适合。`LLAMA_KV_ROWS_DISABLE=1` 仍是切回 dense mask 的开关。8K 的差异有噪声；32K 的四组对照方向一致。

## 8. 保留项的实现

**A1：NAX flash attention**（`kernels/fa_tensor.metal`，派发在 `ggml-metal-ops.cpp`）。F16 K/V 的预填充注意力把分数、概率和 O 都留在寄存器里（16x32x16 的 `matmul2d` 片段，BQ = 64，BK = 32），结构参照 MLX 的 `steel_attention_nax`；head dim 分给 WN 个 simdgroup（head size 128 为 1 个，256 为 2 个，512 为 4 个），各自的部分分数按固定顺序经 threadgroup 内存相加。每个块的掩码标志提前一块预取：否则跳过全掩码块的那个分支每次迭代都要等设备内存读取（单这一点端到端 +4-8%）。遇到 ALiBi 和 softcap 时回退到原有的 tensor 内核。

**A2：f16 激活**（`kernels/mul_mm.metal`、`ggml-metal-ops.cpp`、`ggml-metal.cpp`）。tensor `mul_mm` 内核用 half 激活比用 f32 快约 1.25 倍，所以先把 f32 激活转换（饱和到 +/-65504）到一个额外的缓冲区。只用于稠密 mat-mat（MoE 的版本单独评估）。

**A3：NAX mat-mat**（`kernels/mul_mm.metal`、`ggml-metal-impl.h`、`ggml-metal-ops.cpp`）。批次至少 1024 行时（`GGML_METAL_MM_NAX_MIN_ROWS`，测试用参数），每个 mat-mat 先把权重经该格式的反量化函数转成 f16 一次，然后在一个不用 threadgroup 内存的内核上做乘法：操作数直接载入片段，每个 64x128 tile 由 2x4 个 simdgroup 计算，threadgroup 做 swizzle，每 256 K 一次 barrier。禁止 K 循环展开是它变快的关键（0% -> 15%）。当 K >= 3*max(M, N) 时，K 被切成 4096 宽的分段依次派发、累加到 dst，使操作数切片留在缓存里（MLX 对长 K 也这样做）。

**A4：GDN 每行 4 个 lane**（`kernels/gated_delta_net.metal`、`ggml-metal-ops.cpp`）。原来每个状态行 32 个 lane，递推受指令数限制（每个 token 两次 5 步归约）。改为每行 4 个 lane（状态大小 256 时为 8 个，否则每个 lane 需要 64 个寄存器）后，每个 lane 保存 32 个状态值，归约只需 2 步（8 lane：1.87 倍，4 lane：1.98 倍）。其他形状、非标量 gate 和未对齐的输入仍走原有内核。

**I8：int8 mat-mat**（`kernels/mul_mm.metal`：`kernel_mul_mm_q8a_f32`、`kernel_mul_mm_dq_<type>_i8`、`kernel_mul_mm_nax_i8`）。激活和反量化后的权重都量化为对称 int8，每（行，128 列）一个 scale；量化前对每组 128 个值做一次不归一化的 Walsh-Hadamard 变换（`i8_wht128`，32 个 lane 各持 4 个值，组内 2 级加减 + 5 级 `simd_shuffle_xor`），两边用同一个变换，点积不变（1/128 折进激活的 scale），而离群值被摊到整组，scale 不再被少数大值撑大。`matmul2d<int8, int8, int32>` 累加 128 宽的一组 K，然后折回到 f32 累加器（`c += s_a*s_w*ci`）。tile 结构和 split-K 与 A3 相同；它复用 A3 预留的缓冲区，不需要额外内存。每 32 列一个 scale 精度也更好，但折回次数多 4 倍，Qwen pp2048 慢 25%，所以保持 128 列、用变换补精度：KL 散度 Qwen 0.0023 -> 0.0007、Llama 0.0009 -> 0.0004、gemma 0.112 -> 0.067，速度代价 0-2%。这与 CUDA MMQ 路径的 q8_1 激活以及 oMLX 的 oq_a8 属于同一类有损捷径（精度见第 9 节）。

**A5：SWIGLU -> down 投影**（`ggml-metal-fusion.cpp`、`kernels/unary.metal`）。当 SWIGLU 的输出送入一个 NAX mat-mat 时，GLU 内核直接写出该 mat-mat 所需的 f16 或 int8 激活（含 scale）；f32 的 GLU 输出和单独的转换那一遍都省掉了。结果与不融合的路径逐位相同。

**S1：关闭思考时保留对话缓存**（`tools/ui`）。界面的思考档位 低 / 中 / 高 原本就以 `thinking_budget_tokens` 发送，切换不会打断缓存；只有"关闭"发送 `chat_template_kwargs.enable_thinking=false`，Qwen3.8 的模板会因此去掉系统部分开头的一段说明，整段对话从第 5 个 token 左右起被重新处理。现在"关闭"改为发送 `thinking_budget_tokens: 0`，输出与模板的空思考块相同，提示前缀不变。新增设置"关闭思考时保留对话缓存"（设置 -> 开发者，默认开启）。

**S2-a：加载时不清零**（`ggml-metal-device.cpp`、`common/common.cpp`）。Metal 的共享缓冲区来自 `vm_allocate`，本来就是零，但 KV 缓存在分配后清零一次、预热后又清零一次，触碰并提交了每个页面（262k 上下文时 KV 约 16 GiB、递推状态 2.4 GiB）。Metal 端记录缓冲区自分配以来是否被触碰过，未触碰时跳过清零；`common` 端在预热后只重置 KV 单元，不擦除数据。

**K3：2-3 行的跨行 mat-vec**（`kernels/mul_mv.metal`）。与单行 mat-vec 相同的 lane 布局，但一个块的量化值和 scale 只解包一次，与 2-3 行激活分别做点积；解包后的值用 half 保存以限制寄存器用量。q4_K 用于 2-3 行，q5_K 用于 2 行。

**S2-c：首次驻留请求放到后台**（`ggml-metal-device.cpp`）。驻留集的第一次 `requestResidency` 会为 GPU 映射每个页面，262k 上下文的 KV 约需 0.4 s。对自分配以来未被触碰的共享缓冲区，这个请求放到后台队列执行，完成后驻留集再加入保活集合；释放缓冲区时会等待它。

**A2 门槛**（`ggml-metal-ops.cpp`）。A2 在 tensor mul_mm 之前把 f32 激活转为 f16，每次 mul_mm 多一次派发和前后两个 barrier，是固定成本；128 行以下这部分成本大于 half 激活省下的时间；128-512 行时，计算量小的矩阵乘（K/V 投影、递推状态的小投影）也是如此。现在 128 行且单次矩阵乘 4 GFLOP 起才转换（NAX mat-mat 只吃 f16，照旧转换），额外缓冲区也按同一条件预留。门槛扫过 2 / 4 / 8 / 16 GFLOP：4 是 Qwen 与 gemma 的 pp128 / 256 / 512 上都不变慢的取值。

**H3 / H3b：GQA 打包的 NAX 注意力**（`kernels/fa_tensor.metal`：`kernel_flash_attn_ext_nax_gqa`；`ggml-metal-ops.cpp`）。解码和投机解码验证时，vec 内核对每个 query 头读一遍 K/V。新内核把共享一个 KV 头的 G 个 query 头和 ne01 个 token 打包成一个 NAX tile 的行（p = g*ne01 + i），每个 K/V 块只读一次；每个 threadgroup 打包最多 8 个 16 行 tile（head size 512 为 4），沿网格按行块派发，KV 范围按 min(32, 1024/ne01) 切分交给这些 threadgroup；结果写成 vec 内核的临时缓冲区格式，由现有的 `kernel_flash_attn_ext_vec_reduce` 合并。条件：head size 128-512、F16 K/V、有掩码、没有 ALiBi / softcap、每个 KV 头至少 2 个 query 头；打包后只有不到 5 行（每 KV 头 4 个 query 头的单 token 解码）时 tile 的大部分是空行，保持 vec 内核：F16 缓存在 KV 短于 16k 时如此，BF16 与量化缓存在任何长度都如此。有 `kv_rows` 时（第 6.5 节），每个 lane 在每个块里查出自己那几列 K/V 对应的缓存行；填充行（< 0）被钳位并屏蔽，所有 q 分片共用一条 K/V 读取流。更大的批次仍走上游的收集到 F16 + 稠密内核。

**H4：2-64 行的 NAX few-row mat-mat**（`kernels/mul_mm.metal`：`kernel_mul_mv_nax_f32`；`ggml-metal-common.cpp`、`ggml-metal-ops.cpp`）。src1 的行是 16x32x16 matmul2d 的 M = 16 行（一次一个或两个 16 行 tile，更多的行沿网格的第二维分成多遍），32 个权重行是它的 N；每个 lane 通过该格式的反量化函数把 16 个权重直接解到 half 片段里，不用 threadgroup 内存；4 个 simdgroup 切分 K，最后在 threadgroup 内存里求和。为了让每个 lane 一次解出一个完整的 16 权重组（反量化函数的单位），K 在每个 64 权重的块内做了排列，src0 与 src1 用同一个排列。q5_K 另有一个用 16 字节加载和位运算代替逐权重分支的反量化函数。各格式在哪些行数开启由一个函数集中决定（第 7.1 节）。支持与 MUL_MAT + ADD（残差加）融合。

**M1：MoE mat-mat 从 16 个 token 起**（`ggml-metal-common.cpp`）。`ggml_metal_op_mul_mat_id_use_mm` 在有 tensor 单元的设备上把门槛从 32 改为 16；其他设备保持 32。

**M2：MoE mat-mat 每块 64 个条目**（`kernels/mul_mm.metal`：`kernel_mul_mm_id_map0`、`kernel_mul_mm_id`；`ggml-metal-device.cpp`、`ggml-metal-ops.cpp`）。路由预处理把每个专家的条目切成块，主内核对每块把 64 行权重反量化一次并与块内的条目相乘。一个函数常量把块大小从 32 切换到 64（预处理与主内核同时切换）：64 条目的块按 16 行的四分之一块做 `matmul2d`，没有条目的四分之一块跳过；每个线程多装载一行激活；threadgroup 内存从 8 KB 增加到 16 KB。只在有 tensor 单元的设备上、专家平均至少 32 个条目时使用。

**A6 / A7 / A8 / A10：BF16 与 MLA**（`kernels/fa_tensor.metal`、`kernels/mul_mm.metal`、`ggml-metal-ops.cpp`）。BF16 缓存按原格式读入、在寄存器里钳到 f16 再做 MMA；MLA 的 192/128 与 576/512 把 K、V 头维分开拆（576/512 的 K 用 1 个 simdgroup、V 用 4 个）；BF16 权重 1024 行起转一次 f16 后走 NAX。BF16 + head size 512 / 576 + 超过 32 个 query（GQA 批次上限）的预填充仍让回 tensor 内核。

**A9 / A3b：更多权重格式**（`kernels/mul_mm_tensor.metal`、`kernels/mul_mv_mma.metal`、`kernels/quantize.metal`、`ggml-metal-common.cpp`、`ggml-metal-ops.cpp`）。标准 Metal NVFP4 与 TQ1_0 的反量化 / mat-vec / mat-mat 路径现由上游提供（#32825、#35093）；本分支把 TQ1_0 接入自己的 few-row MMA/NAX 内核、NAX mat-mat 与 Metal GET_ROWS，并把 NVFP4 接入自己的 NAX mat-mat / few-row 路径。int8 的 NAX 门槛从 1024 行降到 448 行。

**H3b / H5：GQA 内核**（`kernels/fa_tensor.metal`、`ggml-metal-ops.cpp`）。每个 threadgroup 打包最多 8 个 16 行 tile（head size 512 为 4），沿网格分块；量化缓存按原格式读、每次载入解 4 个值；KV 份数取 min(32, 1024/ne01)。H3、H5 与 H3b 是一个提交。有 `kv_rows` 时，q4_0 / q4_1 / q5_0 / q5_1 / q8_0 缓存也走它；上游在有 `kv_rows` 时不接受 iq4_nl 与 BF16。

**A5b：融合 GLU 写回原位**（`ggml-metal-fusion.cpp`）。激活写进 mat-mat 自己的 f32 结果，消除与 gate/up 释放后的内存竞争。每项改动的环境变量见第 2 节的开关一列。

## 9. 数值精度

- `test-backend-ops -b MTL0`：MUL_MAT 4099/4099（few-row 用例覆盖全部格式的 2-64 行；在 `GGML_METAL_MM_NAX_MIN_ROWS=1` 下也通过，该设置让所有符合条件的用例都走 NAX / int8 内核），MUL_MAT_ADD 384/384，MUL_MAT_ID 1109/1109（M2 的 32 / 64 条目两种块都通过），FLASH_ATTN_EXT 5100/5100（含 head size 128 / 256 / 512 与 MLA 的 NAX 路径，以及两个走 GQA 内核的 `kv_rows` 用例），GATED_DELTA_NET 37/37。每个提交单独编译并通过与它相关的测试。
- KL 散度（主要指标）：以上游的完整 logits 为基准（`llama-perplexity --kl-divergence-base`，8 x 2048 token，`-c 2048 -b 2048 -ub 2048 -fa on`，文本为 llama.cpp 仓库文档），逐 token 比较本分支的输出分布。每格为平均 KL 散度 / top-1 一致率。参照列是上游自己换一种等价设置（`-fa off`，或 `-ub 512`）时与它本身的差，代表"正常的数值差异"：

| 模型 | 本分支，全部开启 | 本分支，关 I8 | 参照：上游 -fa off | 参照：上游 -ub 512 |
|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 0.0007 / 99.00% | <0.0001 / 99.96% | <0.0001 / 99.96% | <0.0001 / 100.00% |
| gemma-4-26B-A4B Q4_0 | 0.0670 / 90.20% | 0.0236 / 94.89% | 0.0244 / 94.92% | 0.0042 / 98.90% |

  - 除 I8 以外的改动在 Qwen 上与上游几乎逐位一致（KL 散度 < 0.0001）；在 gemma 上与参照同一量级。gemma 对任何数值差异都更敏感：上游自己 `-fa on` 与 `-fa off` 之间就差 0.024。逐项开关定位（全部关闭再单独打开一项）显示这部分来自 A1（NAX 注意力）与 A2/A3（f16 路径），各约 0.02；其余改动（H3、H4、K3、M1、M2、A5）与上游逐位相同。结果是确定的：重复运行、关闭并发都得到完全相同的数值。
  - I8 是唯一有实质代价的改动：int8 激活在 Qwen 上增加约 0.0007，在 gemma 上约 +0.043（top-1 一致率 94.9% -> 90.2%），是参照的约 3 倍。量化前的 Walsh-Hadamard 变换已把这部分误差降到原来的 1/3（Qwen）到 3/5（gemma），见第 8 节。I8 默认开启，因为它是稠密模型预填充最大的单项收益（Qwen 留一法 +32%，gemma +7%）；在意精度的场景可以用 `GGML_METAL_MM_I8_DISABLE=1` 单独关闭，其余改动不受影响。
- 困惑度（同样的文本与设置），全部改动开启 vs 上游，作为补充：

| 模型 | 本分支 | 上游 | 差 | 统计误差 |
|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 3.4648 | 3.4652 | -0.01% | +/-0.08 |
| gemma-4-26B-A4B Q4_0 | 65.5324 | 64.6739 | +1.33% | +/-3.42 |

  困惑度的统计误差远大于上面的 KL 散度差，只能排除大的错误。注意 gemma 的 `--kl-divergence-base` 那一轮报告的困惑度（62.71）与同一个上游二进制普通运行的结果（64.67）不同，而两轮 logits 完全相同（KL 散度为 0），所以 gemma 的困惑度比值不可信，以 KL 散度为准。
- 贪心输出：启动测试中本分支与上游的输出逐字节相同；H3 开与关的输出逐字节相同；A5 与不融合的路径 KL 散度相同（Qwen 0.00070 vs 0.00073，差在误差内；融合后编译器对乘加的合并不同，不再逐位相同）；M1、M2 与上游的 MoE 路径逐位相同。

## 10. 剩余差距

1. **MoE 预填充。** gemma 的 8k 提示比 oMLX 慢 9%（30k 预填充本轮未复测）。M2 之前，gemma 的预填充大部分时间在 MUL_MAT_ID 上，只跑到稠密路径约一半的算力；M2 之后快了 24-37%，但按专家分块的 mat-mat 仍明显低于稠密路径。下一步是把 A3 那样寄存器常驻的 NAX 内核用到按专家分块的 mat-mat 上（按专家分块的 few-row 方案在大批量下更慢）。第 3.3 节的 Qwen MoE 模型没有与 oMLX 对比。
2. **Qwen 的 MTP。** 8k 时 oMLX 的 MTP 解码 57.5 t/s，本分支 42.7（上一轮，本轮未复测 8k 投机）；30k 时 47.1 对 41.2。不用投机解码时两者差 10%（25.0 对 22.5），所以差距主要在投机解码这一层（草稿长度、接受率、草稿头本身的开销），本项目只改了 Metal 后端，没有拆分这部分。
3. **解码带宽。** 短上下文的解码已和上游持平，但离带宽上限还有距离：Qwen 2k 解码 26.0 t/s x 19.5 GB ≈ 507 GB/s，即 614 GB/s 标称带宽的 83%。oMLX 在 Qwen 上快 10%。
4. **I8 的精度。** 在 gemma 上，I8 使 KL 散度约为上游 `-fa on`/`-fa off` 参照的 3 倍（第 9 节）。更细的分组太慢（每 32 列：Qwen -25%），Walsh-Hadamard 变换已收回一部分；彻底解决需要能逐矩阵判断激活分布的办法，目前只能整体关闭。
5. **通过 `kv_rows` 的投机解码验证。** 单序列、4 token 一步、经 `kv_rows` 列表的情形还没有测（第 6.5 节）。

## 11. 复现

```sh
# 构建（macOS，Metal）
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target llama-bench llama-server llama-perplexity test-backend-ops

# 数值校验
build/bin/test-backend-ops -o MUL_MAT -b MTL0
GGML_METAL_MM_NAX_MIN_ROWS=1 build/bin/test-backend-ops -o MUL_MAT -b MTL0
build/bin/test-backend-ops -o MUL_MAT_ADD -b MTL0
build/bin/test-backend-ops -o MUL_MAT_ID -b MTL0
build/bin/test-backend-ops -o FLASH_ATTN_EXT -b MTL0
build/bin/test-backend-ops -o GATED_DELTA_NET -b MTL0

# 预填充 A/B：llama-bench 默认 -ub 512，NAX mat-mat 需要至少 1024 行
build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 2048 -n 0 -d 8192
GGML_METAL_MM_I8_DISABLE=1 build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 2048 -n 0 -d 8192
GGML_METAL_MM_ID_WIDE_DISABLE=1 build/bin/llama-bench -m moe-model.gguf -fa 1 -ub 2048 -p 2048 -n 0

# 每步耗时（2-64 token：K3、H4、M1）与长上下文解码（H3）
build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 1,2,4,16,24,32,48,64 -n 0
GGML_METAL_MV_NAX_DISABLE=1 GGML_METAL_MV_XR_DISABLE=1 GGML_METAL_MM_ID_MIN16_DISABLE=1 build/bin/llama-bench -m model.gguf -fa 1 -ub 2048 -p 1,2,4,16,24,32,48,64 -n 0
build/bin/llama-bench -m model.gguf -fa 1 -p 4 -n 64 -d 32768
GGML_METAL_FA_GQA_DISABLE=1 build/bin/llama-bench -m model.gguf -fa 1 -p 4 -n 64 -d 32768
build/bin/llama-batched-bench -m model.gguf -fa on -kvu -npp 8192,32768 -ntg 64 -npl 1,4
GGML_METAL_FA_GQA_DISABLE=1 build/bin/llama-batched-bench -m model.gguf -fa on -kvu -npp 8192,32768 -ntg 64 -npl 1,4

# 投机解码的服务器（模型文件内置 MTP 头时不需要单独的草稿模型）
build/bin/llama-server -m model.gguf -fa on -np 4 -kvu --spec-type draft-mtp --spec-draft-n-max 3
build/bin/llama-server -m gemma-4-26B-A4B-it-Q4_0.gguf -fa on -np 4 -kvu --spec-type draft-dflash -md dflash-gemma-4-26B-A4B-it-Q8_0.gguf
```

## 关于代码

本文档描述每项改动，但不逐行解释源码；代码在 `LXD-8/llama.cpp` 的 `metal-m5` 分支，基于上游 `master` 的 `b13733+2`（`fd36a77cf9f29`，即 `28148b5f06` 之后 956 个提交），26 个代码提交（23 项性能改动、S1 的零预算回退、两处 b13728 后续修复，以及 Q8_0 mat-vec 的行块优化），每项性能改动一个提交（H3、H5 与 H3b 合为一个），各自可以单独关闭。如果你考虑采用其中的某项优化，我很乐意提交 PR 或以你方便的其他形式提供代码。英语不是我的母语，像本文这样的长文，我以中文为原文，再由 AI 翻译成英文。
