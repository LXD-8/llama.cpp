# llama.cpp Metal optimizations for Apple M5 (NAX): short version

[English](#llamacpp-metal-optimizations-for-apple-m5-nax-short-version) | [中文](#apple-m5nax上的-llamacpp-metal-优化简略版)

This project optimizes the Metal backend of llama.cpp on Apple M5, with the goal that every kind of model (dense, MoE, different attention structures) and weight format runs close to the hardware limit, covering prefill, decode, speculative decoding, concurrency, short prompts, start-up and the multi-turn conversation cache. 23 code commits on upstream `master` at `60b2c97401` (650 commits after 28148b5f06) — 22 performance changes, one commit per change (H3, H5 and H3b are one commit), plus the zero-budget fallback of S1 — each performance change can be switched off on its own. Test machine: MacBook Pro (Mac17,6), Apple M5 Max, 40-core GPU, 128 GB, macOS 27.2. See the [full report](metal-m5.md).

All changes on, compared with upstream and oMLX (full power, server end to end; oMLX with INT8 prefill on, KV quantization off on both sides; oMLX MTP is off for the decode column and on for the speculative column):

| Model | 8k prefill t/s: ours / upstream / oMLX | vs upstream | 30k decode t/s: ours / up / oMLX | vs upstream | 30k speculative decode t/s: ours / up / oMLX |
|---|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 1086 / 642 / 1128 | 1.69x | 22.5 / 21.7 / 25.0 | 1.04x | 41.2 / 34.5 / 47.1 |
| gemma-4-26B-A4B Q4_0 | 4054 / 3313 / 4456 | 1.22x | 106.2 / 89.7 / 67.8 | 1.18x | 117.2 / 83.9 / 97.0 |

- Prefill: at 8k end to end, Qwen 1.69x, gemma 1.22x; llama-bench `pp8192 @8k` 1.77 / 1.21x.
- Decode: on par with upstream at short context (0.99-1.01x), faster at long context: at 30k Qwen +4%, gemma +18% (H3, the GQA-packed attention). Measured before upstream #29510; through the `kv_rows` lists of the server path, Qwen decode with GQA on is +7-27% (noisy, [section 6.5](metal-m5.md#65-gqa-attention-after-upstream-kv_rows)).
- Speculative decoding and small batches: steps of 16-64 tokens are 1.0-2.7x upstream (H4 / M1); at 30k, Qwen MTP 41.2 vs 34.5 t/s, gemma DFlash 117.2 vs 83.9 t/s.
- Concurrency (the app's 4-slot layout): 2-4 streams 1.0-1.22x in total, 4 speculative streams Qwen 1.36x, gemma 1.18x. The 0.97x for a single speculative gemma stream is a difference in acceptance on this one prompt (0.206 vs 0.227 with the A2 gate off, slightly different prompt numerics lead to different generated text), not a slower kernel: the only work the gate touches there is the 342-token prompt prefill.
- Against oMLX: 8k prefill Qwen 4% slower, gemma 10% slower; 30k decode (oMLX with MTP off) Qwen 10% slower, gemma 57% faster; speculative MTP vs MTP: Qwen 13% slower, gemma 21% faster.
- Start-up and memory (previous round): Qwen ready in 1.9 vs 2.7 s, resident memory 3.3 vs about 21 GB; turning thinking off no longer reprocesses the whole conversation.
- Three more models (llama-bench against upstream, [section 3.3](metal-m5.md#33-qwen36-35b-a3b-qwen38-flash-next-and-gemma-4-31b)): pp2048 Qwen3.6-35B-A3B Q4_K_M 1.20 / 1.41x (depth 0 / 8k), Qwen3.8-Flash-Next UD-IQ4_XS 1.24 / 1.25x, gemma-4-31B Q4_0 1.56 / 1.49x; steps of 16-24 tokens 1.0-2.7x; decode on par.
- Accuracy: the changes other than I8 match upstream to the order of the reference; I8 has a visible cost on gemma and can be switched off alone (section 9).

## Changes

| # | Change | Main effect |
|---|---|---|
| A1 | Register-resident NAX flash attention (prefill, head size 128-512) | Qwen prefill leave-one-out +3.5%; gemma pp2048 @32k +12% |
| A2 | f16 activations for the tensor mat-mat | alone +12.1% (prerequisite of A3/I8) |
| A3 | Dequant to f16 + register-resident NAX mat-mat, split-K for long K | +10.9% on top of A2 (prerequisite of I8) |
| A4 | GDN with 4 lanes per state row | leave-one-out +3.4% |
| I8 | int8 NAX mat-mat (one scale per 128 columns, after a Walsh-Hadamard transform) | leave-one-out +32.2% |
| A5 | SWIGLU fused into the next mat-mat | leave-one-out +2.7% |
| S1 | Keep the conversation cache when thinking is turned off (Web UI) | reprocessed tokens 7330 -> 4 |
| S2-a | No zero-fill of fresh KV / recurrent-state buffers at load | ready -31%, resident memory 21 -> 3.3 GB |
| K3 | Cross-row mat-vec for 2-3 rows (q4_K, q5_K) | step of 2 tokens +36% |
| S2-c | First residency request in the background | ready -10% |
| A2 gate | f16 conversion only from 128 rows and 4 GFLOP | time per step +2-6% at 12-96 rows, pp128 +2-7% |
| H4 | NAX few-row mat-mat for 2-64 rows, one kernel for every format | step of 16 / 32 / 64 tokens 1.6 / 2.4 / 1.4x (Qwen) |
| M1 | MoE mat-mat from 16 tokens | steps of 16-28 tokens: gemma +6-30%; 24 tokens: Qwen3.6-35B-A3B +10-14%, Qwen3.8-Flash-Next +26-28% |
| M2 | MoE mat-mat tiles of 64 entries, from 32 entries per expert | gemma prefill +4.5-9%; the threshold of 32 (instead of 128): Qwen3.6-35B-A3B +5%, Qwen3.8-Flash-Next +3% |
| A6 | NAX attention for a BF16 K/V cache | KL on the order of the tensor kernel; BF16 caches no longer fall back |
| A8 | NAX mat-mat for BF16 weights | from 1024 rows, BF16 takes NAX |
| A7 | NAX attention for the MLA shapes 192/128 and 576/512 | covers DeepSeek / GLM / Kimi style models |
| A9 | TQ1_0 weights (NVFP4 now comes from upstream #32825) | TQ1_0 no longer falls back to the CPU |
| A3b | int8 NAX threshold lowered to 448 rows | 448-896 rows, +12-47% per mat-mul |
| A5b | fused GLU writes in place | fixes the race with the released gate/up buffers |
| A10 | BF16 large-batch prefill yields to the tensor kernel | gemma pp2048 8k/32k: upstream 6%/16% faster |
| H3 | GQA-packed NAX attention (decode, speculative verify) | decode @32k +8-18%, step of 4 tokens @32k 1.2-2.0x |
| H5 | GQA attention for quantized K/V caches | q8_0 cache at tg64 @32k: gemma 93.3 vs 73.0 |
| H3b | GQA kernel: 8 tiles / row blocks / runtime split count | 16-token step at 32k: gemma 188 -> 427 t/s |

H3, H5 and H3b are one commit, and the kernel also reads K/V through the `kv_rows` lists that upstream #29510 uses for the unified KV cache (the default of llama-server). Their numbers above were measured before #29510. Through `kv_rows` (Qwen, `llama-batched-bench -kvu`, noisy): depth 8k +7% (1 sequence) / +18% (4), depth 32k +27% / +14%. See [section 6.5](metal-m5.md#65-gqa-attention-after-upstream-kv_rows).

Of the prefill numbers, A2 and A3 are alone (they are prerequisites of later changes), the others leave-one-out, so they do not add up. See [section 6](metal-m5.md#6-per-change-results-and-selection).

## Weight formats

- Prefill (A3 / I8 / A5): F16, BF16 and 25 quantized formats; the newly covered formats are 41-49% faster per mat-mul on synthetic weights.
- 2-64 rows (H4): 28 formats enabled per format and row count; 1.1-3.3x at 17-32 rows, 1.0-2.0x at 33-64 rows.
- MoE (M1 / M2): every format; M2 measured on 25 formats one by one, 1-26% faster from 32 entries per expert.
- Real models: q5_K / q6_K (Qwen3.8-27B), q4_K (Qwen3.6-35B-A3B), iq3_xxs / iq4_xs / q5_0 / iq4_nl (Qwen3.8-Flash-Next), q4_0 (gemma). See [section 7](metal-m5.md#7-weight-formats).

## Method and accuracy

Account for the gap first, then screen candidates; keep only changes with a gain above 1.5% in a consistent direction over several rounds (except prerequisites of other optimizations), implemented with the minimum necessary code. Interleaved forward/reverse measurements within a session, 2 minutes between tests; mat-mul changes A/B tested at kernel level per format and per shape, attention changes verified on the Qwen and gemma structures. `test-backend-ops` passes (MUL_MAT 4099, MUL_MAT_ADD 384, MUL_MAT_ID 1109, FLASH_ATTN_EXT 5100, GATED_DELTA_NET 37). Accuracy is measured as the KL divergence to the full upstream logits: the changes other than I8 are practically bit-identical to upstream on Qwen and of the same order as upstream's own `-fa on`/`-fa off` difference on gemma; I8 (int8 prefill) is the only change with a real cost, about 0.0007 on Qwen and about 3x the reference on gemma, and `GGML_METAL_MM_I8_DISABLE=1` turns it off alone ([section 9](metal-m5.md#9-accuracy)).

## Remaining gaps

MoE prefill is still 3-9% behind oMLX (the per-expert mat-mat is still clearly slower than the dense path); Qwen MTP decode at 8k trails oMLX (42.7 vs 57.5 t/s), mostly in the speculative layer; short-context decode is at about 76-83% of the bandwidth limit; I8 has a visible accuracy cost on gemma; speculative verify (4-token steps) through `kv_rows` is not measured yet. See [section 10](metal-m5.md#10-remaining-gaps).

## Code and use of AI

The code is on the `metal-m5` branch of `LXD-8/llama.cpp`, based on upstream `master` at `60b2c97401` (650 commits after 28148b5f06), 23 code commits — 22 performance changes, one commit per change (H3, H5 and H3b are one commit), plus the zero-budget fallback of S1. The latest rebase (60b2c97401, 195 upstream commits, 650 after 28148b5f06) found no duplicate or replacement that removes an optimization, so the branch still has the same 23 code commits. The last two commits (#33281 WebGPU RWKV_WKV7 and #35002 CI worker counts) are outside our paths. Two commits were adapted: A9 now keeps TQ1_0's native Metal support while adding the excludes for upstream's new PTQ1_0 (#29672) and drops the old NVFP4 re-entry into the legacy small-batch path that #32825 deliberately skips; its remaining NVFP4 lines only feed this branch's own NAX paths. A5 keeps its test_glu_mul_mat helper in upstream's rewritten test layout (H4 registers it); its production patch is unchanged. All other code commits retain the same added and removed lines; S1's UI change and H3/H5 differ in range-diff only because upstream context changed. The seven new Metal commits are #33024 (Metal rejects non-F32 MUL_MAT results), #29672 (PTQ1_0 excluded), #33624 (circular PAD), #34789 (upstream kv_rows gather fix, independent of H3/H5's NAX GQA path), #34215 (F32-only GDN gate kept for A4), #34283 (BF16 im2col) and #34985 (half-open range check); #34973 (llama-moe-cache Gate/Up/Swiglu fusion) is complementary to A5. Llama-macOS was rebased from a3693358f4 to 2906a403ef (5 upstream commits, no local commits). Its engine contract is unchanged, so it needs no source change; #166 only authenticates app requests with launch credentials. A non-blocking follow-up is that the app's quant-name table predates PTQ1_0 and would label a PTQ1_0 file as TQ1_0; this affects only naming of the newly added format. The rebase before this one (c0c90515ab, 108 upstream commits, to b13234, past the b13209 release tag) found no duplicate or replacement either, so no change was removed and the branch still has the same 23 code commits; one patch was rewritten instead: H4 now keeps F8_E4M3 on the MMA path, because the few-row kernels have no F8_E4M3 instance and upstream #33533 (already in the base) had added that type to the gate's list, which asked for a missing kernel at 9 to 64 src1 rows. The other 28 patches re-applied byte-identically with no conflict. The only Metal change in range is #34164 (BF16 for the CONV_2D_DW of the qwen4exp PLE conv), a different op; #33007 builds the qwen4exp QSA selection as K/V row lists but probes `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` and leaves Metal on the mask path, so the per-sequence row lists of H3/H5 are unchanged; the rest is other backends, model, vocab, mtmd and the Web UI. The rebase before this one (c09e86b49d, 4 upstream commits, to b13119, no release tag yet) found no duplicate or replacement either, so no change was removed: the four commits are UI and CUDA only — #33146 (@ mention attachments of images, audio, video and PDF), #34052 (the hyper-connection pre/post weight fusion in CUDA), #34178 (Hugging Face sharing in every UI build) and #34182 (the new chat greeting) — no file under `ggml/src/ggml-metal/` is touched, and all 28 patches re-applied byte-identically with no conflict; the only shared file is `tests/test-backend-ops.cpp`, where upstream adds the hyper-connection weight-fusion cases (`test_dsv4_hc_weights`) and this branch adds its own case structs. The rebase before this one (afb8137653, 3 upstream commits, to b13119, no release tag yet) found no duplicate or replacement either, so no change was removed: the three commits are Vulkan only — #33170 (expert selection in topk_moe), #33784 (the large tile for the i-quant / K-quant matmul on GCN) and #33710 (the qwen4exp SIGMOID -> SCALE -> hc_post chain) — no file under `ggml/src/ggml-metal/` is touched, and all 27 patches re-applied byte-identically with no conflict; the only shared file is `tests/test-backend-ops.cpp`, where upstream adds the `gate_prescaled` variants and this branch adds its own case structs. The rebase before this one (d264076740, 26 upstream commits, no release tag yet) found no duplicate or replacement either, so no change was removed: two Metal commits — #34108 (the one-use guard for elided NORM-chain intermediates, inside the NORM fusion check only; the GLU_MUL_MAT fusion keeps its own check) and #33974 (the ARGMAX all-neg-inf fix in misc.metal, not a measured kernel) — and #34106 (mmap for freed state blobs on Apple platforms) complements the no-zero-fill change instead of replacing it; the rebase had no conflict and all 26 patches re-applied byte-identically, so the branch still has the same 23 code commits. The rebase before this one (6e782a1e67, 101 upstream commits, to b13085) found no duplicate or replacement either, so no change was removed: ten Metal commits — #33533 (native F8_E4M3 in MUL_MAT, MUL_MAT_ID, GET_ROWS, CPY, ADD and FLASH_ATTN_EXT, with the #33999 / #33990 / #34025 / #33911 follow-ups; a new type, and no NAX kernel of ours gains an F8 variant), #33917 (a direct tensor mul_mm path for F16/BF16 src0, a different range from A2 and A8), #33887 (kv_rows buffer sizing with ggml_row_size, and no gather on the vec path), #33915 and #33978 (no F16 dequant scratch for non-quantized or sparse KV) and #33533's MMA predicate refactor (H4 keeps its routing on the stricter helper) — so the branch still has the same 23 code commits, with only three conflicts (M1, M2, A9) to resolve by keeping both sides. The rebase before this one (a274a3948f, 27 upstream commits, to b12992) found no duplicate or replacement either, so no change was removed: one Metal commit lands in the range — #33608 (BF16 K/V in the FA kernels and the `kv_rows` partial-chunk fix; the NAX tensor kernel and the NAX mat-mat kernels are untouched, A6 and H3/H5 keep their dispatcher logic layered on upstream's single K/V type, and A10's BF16 rule is unchanged) — so the branch still has the same 23 code commits. The rebase before that one (f727eab9af, 125 upstream commits, past b12839) found no duplicate or replacement either, so no change was removed: seven Metal commits land in the range — #32977 (a second pipeline cache lookup), #33226 (Taylor series for ELU / EXPM1 / XIELU), #33189 (soft_max and sum_rows with one thread per row for short rows), #33534 (drops the quantized FA instantiations with head sizes that are not multiples of 32; H5 uses 128/256/512), #33272 (tensor-API detection by GPU family instead of chip names; our `has_nax` probe stays on top), #33430 (the MUL_MAT weight scale becomes a tail step of the two ops, so A5b's `act_ready` moves into the new `_impl` and the GLU fusion keeps its scaled-weight guard) and #33178 (FA bias API cleanup, only a `supports_op` rename reaches Metal) — none of which touches a measured kernel. The rebase before this one (115deee8ec, 61 upstream commits, past b12839) found no duplicate or replacement either: the four Metal commits are #28898 (the weight-scale epilogue of FP8 / NVFP4; the GLU -> mat-mat fusion of A5 now declines scaled weights, the same guard #28898 adds to the MUL_MAT_ADD fusion), #33175 (the fused-group concurrency check now covers every node, a stricter check that needs no change here), #33217 (ADD-chain fusion independent of the batch size) and #32533 (a BF16 src1 support check), none of which touches a measured kernel; #30139 (recurrent states read in place) changes no kernel of A4. The rebase before this one (28148b5f06, 91 upstream commits, past b12776) found no duplicate or replacement either: the Metal commits are #33034 (short mat-vec lanes over src1 rows for K < 32, a different kernel and row range from K3 and H4), #32942 (top-k scratch), #32947 (chunked graph commit) and #33050 (the iPhone command-buffer revert), none of which touches a measured kernel; the only adaptation is in K3, whose `_xr` kernel suffix is now built from `ggml_metal_op_mul_mat_xr_rows` because #33034 also makes `nr1 > 1` in the short path; #30685 leaves `fast_async_host_input` false for Metal, so S2-a keeps its marking, and #31898's scratch API reserves scheduler buffers, not the Metal-private extra buffers of A2 / A3 / I8. The one before that (ae6a7ad2c5, 36 upstream commits) was checked commit by commit: #32677 splits the Metal mul_mm kernels into the legacy `mul_mm.metal` and a tensor-API `mul_mm_tensor.metal` with its own metallib, so A2, A3, I8, H4, M2 and A8 (all tensor-path kernels) moved to `mul_mm_tensor.metal` with their code unchanged; #32825 adds NVFP4 to every Metal path, so the NVFP4 half of A9 was deleted and A9 keeps only TQ1_0 (which gained the `_prec_bf16` / `_prec_f32` registrations #32677 added for the other formats); #31669 replaces the GDN rollback with a kernel replay, which A4's 4-lane kernel now implements too (with a fallback to the 32-lane kernel for unaligned pending K); #32740's indexed FA bias is declined by the Metal backend, #32824 and #31815 are independent, and nothing else was removed. The rebase to `6e782a1e67` also fast-forwarded Llama-macOS from `db73a59` to `57b0e43` (2 upstream commits: the engine pin from b12826 to b12970, and a Delete-confirmation fix), with no local commits; before that, Llama-macOS was fast-forwarded from `7d029fc` to `db73a59` (8 upstream commits; the only engine-facing one raises the pinned engine from b12652 to b12826, floor b11930 unchanged) with no local commits, so there is nothing to rebase on the app side; every flag, preset key, route, subcommand and model status value the app uses still exists, so it needs no source change. The `build-app` pin is raised to 12970, the app's new target. Every flag, preset key, route, subcommand, model status value and the `version` output format the app uses still exists, and the preset error message it parses is unchanged, so the app needs no source change. The goals, test methodology and decisions are my own; AI tools were used for research, writing code, testing and writing the documents, and their output was reviewed by me. The Chinese version is the original; the English version was translated by AI.

---

# Apple M5（NAX）上的 llama.cpp Metal 优化：简略版

[English](#llamacpp-metal-optimizations-for-apple-m5-nax-short-version) | [中文](#apple-m5nax上的-llamacpp-metal-优化简略版)

本项目优化 llama.cpp 的 Metal 后端在 Apple M5 上的性能，目标是让各种模型（稠密、MoE、不同注意力结构）和量化格式都基本达到硬件上限，范围包括预填充、解码、投机解码、并发、短提示、启动和多轮对话缓存。23 个代码提交——22 项性能改动，每项改动一个提交（H3、H5 与 H3b 合为一个），加上 S1 的零预算回退——每项性能改动都可以单独关闭，基于上游 `master` 的 `60b2c97401`（即 `28148b5f06` 之后 650 个提交）。测试设备：MacBook Pro（Mac17,6），Apple M5 Max，40 核 GPU，128 GB，macOS 27.2。详见[完整报告](metal-m5.md)。

全部改动开启，与上游、oMLX 对比（满功率，服务器端到端；oMLX 开启 INT8 预填充，两边都关 KV 量化；oMLX 的 MTP 在解码列关闭、投机解码列开启）：

| 模型 | 8k 预填充 t/s：本分支 / 上游 / oMLX | 对上游 | 30k 解码 t/s：本 / 上 / oMLX | 对上游 | 30k 投机解码 t/s：本 / 上 / oMLX |
|---|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M | 1086 / 642 / 1128 | 1.69x | 22.5 / 21.7 / 25.0 | 1.04x | 41.2 / 34.5 / 47.1 |
| gemma-4-26B-A4B Q4_0 | 4054 / 3313 / 4456 | 1.22x | 106.2 / 89.7 / 67.8 | 1.18x | 117.2 / 83.9 / 97.0 |

- 预填充：8k 服务器端到端 Qwen 1.69 倍、gemma 1.22 倍；llama-bench `pp8192 @8k` 1.77 / 1.21 倍。
- 解码：短上下文与上游持平（0.99-1.01 倍），长上下文更快：30k 时 Qwen +4%、gemma +18%（H3 的 GQA 打包注意力）。测于上游 #29510 之前；在服务器路径的 `kv_rows` 列表上，Qwen 解码开 GQA 快 7-27%（噪声大，[第 6.5 节](metal-m5.md#65-上游-kv_rows-之后的-gqa-注意力)）。
- 投机解码与小批量：一步 16-64 个 token 是上游的 1.0-2.7 倍（H4 / M1）；30k 上 Qwen 的 MTP 41.2 对 34.5 t/s，gemma 的 DFlash 117.2 对 83.9 t/s。
- 并发（App 的 4 路布局）：2-4 路合计 1.0-1.22 倍，4 路投机解码 Qwen 1.36 倍、gemma 1.18 倍。gemma 单路投机解码 0.97 倍是这一个提示上的接受率差异（0.206 对关闭 A2 门槛时 0.227，提示的数值略有不同导致生成的文本不同），不是内核变慢：这一步里被门槛影响的只有 342 token 的提示预填充。
- 与 oMLX：8k 预填充 Qwen 慢 4%、gemma 慢 10%；30k 解码（oMLX 关 MTP）Qwen 慢 10%、gemma 快 57%；投机解码 MTP 对 MTP：Qwen 慢 13%、gemma 快 21%。
- 启动与内存（上一轮）：Qwen 就绪 1.9 对 2.7 s，常驻内存 3.3 对约 21 GB；关闭思考后不再重新处理整段对话。
- 另外三个模型（llama-bench 对上游，[第 3.3 节](metal-m5.md#33-qwen36-35b-a3bqwen38-flash-next-与-gemma-4-31b)）：pp2048 Qwen3.6-35B-A3B Q4_K_M 1.20 / 1.41 倍（深度 0 / 8k）、Qwen3.8-Flash-Next UD-IQ4_XS 1.24 / 1.25 倍、gemma-4-31B Q4_0 1.56 / 1.49 倍；一步 16-24 token 1.0-2.7 倍；解码持平。
- 精度：除 I8 外的改动与上游一致到参照量级；I8 在 gemma 上有可见代价，可单独关闭（第 9 节）。

## 改动

| # | 改动 | 主要效果 |
|---|---|---|
| A1 | 寄存器常驻的 NAX flash attention（预填充，head size 128-512） | Qwen 预填充留一法 +3.5%；gemma pp2048 @32k +12% |
| A2 | tensor mat-mat 使用 f16 激活 | 单独 +12.1%（A3/I8 的前提） |
| A3 | 反量化到 f16 + 寄存器常驻的 NAX mat-mat，长 K 用 split-K | 相对 A2 +10.9%（I8 的前提） |
| A4 | GDN 每状态行 4 个 lane | 留一法 +3.4% |
| I8 | int8 NAX mat-mat（每 128 列一个 scale，先做 Walsh-Hadamard 变换） | 留一法 +32.2% |
| A5 | SWIGLU 融合进下一个 mat-mat | 留一法 +2.7% |
| S1 | 关闭思考时保留对话缓存（Web UI） | 重新处理 7330 -> 4 token |
| S2-a | 加载时不清零新的 KV / 递推状态缓冲区 | 就绪 -31%，常驻内存 21 -> 3.3 GB |
| K3 | 2-3 行的跨行 mat-vec（q4_K、q5_K） | 一步 2 token +36% |
| S2-c | 首次驻留请求放到后台 | 就绪 -10% |
| A2 门槛 | 128 行且 4 GFLOP 起才做 f16 转换 | 每步耗时 12-96 行 +2-6%，pp128 +2~7% |
| H4 | 2-64 行的 NAX few-row mat-mat，所有格式共用一个内核 | 一步 16 / 32 / 64 token 1.6 / 2.4 / 1.4 倍（Qwen） |
| M1 | MoE mat-mat 从 16 个 token 起使用 | 一步 16-28 token：gemma +6~30%；24 token：Qwen3.6-35B-A3B +10~14%、Qwen3.8-Flash-Next +26~28% |
| M2 | MoE mat-mat 每块 64 个条目，每专家 32 个条目起 | gemma 预填充 +4.5~9%；门槛 32（原 128）：Qwen3.6-35B-A3B +5%、Qwen3.8-Flash-Next +3% |
| A6 | BF16 K/V 缓存的 NAX 注意力 | KL 与 tensor 内核同量级，BF16 缓存不再回退 |
| A8 | BF16 权重的 NAX mat-mat | 1024 行起，BF16 走 NAX |
| A7 | MLA 形状 192/128、576/512 的 NAX 注意力 | 覆盖 DeepSeek / GLM / Kimi 类结构 |
| A9 | TQ1_0 权重（NVFP4 已由上游 #32825 提供） | TQ1_0 不再回退到 CPU |
| A3b | int8 的 NAX 门槛降到 448 行 | 448-896 行每 mat-mul +12~47% |
| A5b | 融合 GLU 写回原位 | 修 gate/up 释放后的内存竞争 |
| A10 | BF16 大 batch 预填充让回 tensor 内核 | gemma pp2048 8k/32k 上游快 6%/16% |
| H3 | GQA 打包的 NAX 注意力（解码、投机解码验证） | 解码 @32k +8~18%，4 token 一步 @32k 1.2-2.0 倍 |
| H5 | 量化 K/V 缓存的 GQA 注意力 | q8_0 缓存 tg64 @32k：gemma 93.3 对 73.0 |
| H3b | GQA 内核 8 tile / 行块 / 运行期份数 | 16 token 一步 @32k：gemma 188 -> 427 t/s |

H3、H5 与 H3b 是一个提交，内核也能通过上游 #29510 为统一 KV 缓存（llama-server 的默认设置）使用的 `kv_rows` 列表读 K/V。上表中它们的数字测于 #29510 之前。通过 `kv_rows`（Qwen，`llama-batched-bench -kvu`，噪声大）：深度 8k 时 +7%（1 个序列）/ +18%（4 个），深度 32k 时 +27% / +14%。详见[第 6.5 节](metal-m5.md#65-上游-kv_rows-之后的-gqa-注意力)。

预填充的单项数字中，A2、A3 是单独开启（它们是后面改动的前提），其余是留一法，所以不能相加。详见[第 6 节](metal-m5.md#6-各项结果与取舍)。

## 量化格式

- 预填充（A3 / I8 / A5）：F16、BF16 与 25 种量化格式；新增的格式在合成权重上每个 mat-mul 快 41-49%。
- 2-64 行（H4）：28 种格式按格式和行数开启；17-32 行快 1.1-3.3 倍，33-64 行快 1.0-2.0 倍。
- MoE（M1 / M2）：全部格式；M2 在 25 种格式上逐一测过，每专家 32 个条目起快 1-26%。
- 真实模型：q5_K / q6_K（Qwen3.8-27B）、q4_K（Qwen3.6-35B-A3B）、iq3_xxs / iq4_xs / q5_0 / iq4_nl（Qwen3.8-Flash-Next）、q4_0（gemma）。详见[第 7 节](metal-m5.md#7-量化格式)。

## 方法与精度

先算差距账，再筛选候选；只保留多轮方向一致、增幅超过 1.5% 的方案（作为其他优化前提的除外），保留项用必要最小的改动实现。同一场次正反序交错测量，测试间隔 2 分钟；矩阵乘类改动按格式、按形状做内核级 A/B，注意力类改动在 Qwen 与 gemma 的结构上验证。`test-backend-ops` 全部通过（MUL_MAT 4099、MUL_MAT_ADD 384、MUL_MAT_ID 1109、FLASH_ATTN_EXT 5100、GATED_DELTA_NET 37）。精度以对上游完整 logits 的 KL 散度衡量：除 I8 外的改动在 Qwen 上与上游几乎逐位一致，在 gemma 上与上游自身 `-fa on`/`-fa off` 的差同一量级；I8（int8 预填充）是唯一有实质代价的一项，Qwen 约 0.0007，gemma 约为参照的 3 倍，可用 `GGML_METAL_MM_I8_DISABLE=1` 单独关闭（[第 9 节](metal-m5.md#9-数值精度)）。

## 剩余差距

MoE 预填充仍比 oMLX 慢 3-9%（按专家分块的 mat-mat 仍明显慢于稠密路径）；Qwen 的 MTP 解码在 8k 上落后 oMLX（42.7 对 57.5 t/s），主要在投机解码层；短上下文解码约为带宽上限的 76-83%；I8 在 gemma 上有可见的精度代价；通过 `kv_rows` 的投机解码验证（4 token 一步）还没有测。详见[第 10 节](metal-m5.md#10-剩余差距)。

## 代码与 AI 使用说明

代码在 `LXD-8/llama.cpp` 的 `metal-m5` 分支，基于上游 `master` 的 `60b2c97401`（即 `28148b5f06` 之后 650 个提交），23 个代码提交——22 项性能改动，每项改动一个提交（H3、H5 与 H3b 合为一个），加上 S1 的零预算回退。最近一次 rebase（60b2c97401，195 个上游提交，即 28148b5f06 之后 650 个提交）没有发现需要删除某项优化的重复或替代，分支仍是同样的 23 个代码提交。最后两个提交（#33281 WebGPU RWKV_WKV7 与 #35002 CI worker 数量）不在我们的路径上。两处提交做了适配：A9 保留 TQ1_0 的原生 Metal 支持，并加入对上游新增 PTQ1_0（#29672）的排除；同时删掉旧补丁里把 NVFP4 重新加回旧的小批量 mat-vec 路径的那一行（上游 #32825 明确跳过该路径，实测慢 17-59%），A9 里剩余的 NVFP4 只进入本分支自己的 NAX/few-row 路径。A5 的 test_glu_mul_mat 辅助结构保留在上游重写后的测试布局中（H4 会注册它），生产补丁未变。其余代码提交新增/删除的行逐条一致；S1 的 UI 改动与 H3/H5 只是因为上游上下文变化在 range-diff 中显示不同。新的七个 Metal 提交包括 #33024（Metal 拒绝非 F32 的 MUL_MAT 结果）、#29672（排除 PTQ1_0）、#33624（circular PAD）、#34789（上游 kv_rows gather 修复，独立于 H3/H5 的 NAX GQA 路径）、#34215（A4 保持 F32 GDN 门槛）、#34283（BF16 im2col）与 #34985（半开区间相交判断）；#34973（llama-moe-cache 的 Gate/Up/Swiglu 融合）与 A5 互补。Llama-macOS 从 a3693358f4 rebase 到 2906a403ef（5 个上游提交，无本地提交），引擎契约不变，不需要源码改动；#166 只是给 app 请求加启动凭据认证。一个非阻断的后续项是 app 的量名表早于 PTQ1_0，会把 PTQ1_0 文件名显示成 TQ1_0，只影响新增格式的名称显示。再往前一次 rebase（c0c90515ab，108 个上游提交，至 b13234，已过 b13209 release tag）同样没有发现重复或替代，因此没有删除改动，分支仍是同样的 23 个代码提交；但改写了一处补丁：H4 现在把 F8_E4M3 留在 MMA 路径，因为 few-row 内核没有 F8_E4M3 实例，而上游 #33533（已在基座内）把这个类型加进了门槛的类型表，9 到 64 行 src1 会去要一个不存在的内核。其余 28 个补丁全部逐字节原样重放、没有冲突。范围内唯一的 Metal 改动是 #34164（qwen4exp 的 PLE 卷积改用直接 depthwise 卷积，Metal 侧给 CONV_2D_DW 加 BF16），是不同的算子；#33007 把 QSA 选择改成 K/V 行列表，但用 `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` 探测，Metal 仍走 mask 路径，H3/H5 用的行列表不变；其余是其他后端、模型、词表、mtmd 与 Web UI。再往前一次（c09e86b49d，4 个上游提交，至 b13119，暂无 release tag）同样没有发现重复或替代，因此没有删除改动：4 个提交只在 UI 与 CUDA——#33146（用 @ 提及附带图片、音频、视频与 PDF）、#34052（CUDA 上融合 hyper-connection 前/后权重）、#34178（每个 UI 构建都包含 Hugging Face 分享）与 #34182（新对话的问候语不被选中）——没有碰 `ggml/src/ggml-metal/` 下的任何文件，28 个补丁全部逐字节原样重放、没有冲突；唯一的共享文件是 `tests/test-backend-ops.cpp`，上游在 `test_dsv4_hc_post` 旁新增了 hyper-connection 权重融合用例（`test_dsv4_hc_weights`），本分支新增自己的用例结构体，两边都保留。再往前一次（afb8137653，3 个上游提交，至 b13119，暂无 release tag）同样没有发现重复或替代，因此没有删除改动：3 个提交都只在 Vulkan（#33170、#33784、#33710），没有碰 `ggml/src/ggml-metal/` 下的任何文件，27 个补丁全部逐字节原样重放、没有冲突；唯一共享的文件是 `tests/test-backend-ops.cpp`，上游给 `test_dsv4_hc_post` 加了 `gate_prescaled` 变体，本分支新增自己的用例结构体，两边都保留。再往前一次（d264076740，26 个上游提交，暂无 release tag）同样没有发现重复或替代，因此没有删除改动：范围内有 2 个 Metal 提交——#34108（NORM 链被省略中间结果的单次使用判断，只在 NORM 融合的检查内；GLU_MUL_MAT 融合保留自己的检查）与 #33974（misc.metal 的 ARGMAX 全负无穷修复，不是测过的内核）——#34106（Apple 平台上释放的 state blob 改用 mmap）与不零填充的改动互补而非替代；本次 rebase 没有冲突，26 个补丁全部逐字节原样重放，分支仍是同样的 23 个代码提交。再往前一次（6e782a1e67，101 个上游提交，至 b13085）同样没有发现重复或替代，因此没有删除改动：范围内有 10 个 Metal 提交——#33533（MUL_MAT、MUL_MAT_ID、GET_ROWS、CPY、ADD 与 FLASH_ATTN_EXT 的原生 F8_E4M3，外加 #33999 / #33990 / #34025 / #33911 的后续；这是一个新类型，我们的 NAX 内核都没有 F8 变体）、#33917（F16/BF16 src0 的直接 tensor mul_mm 路径，与 A2、A8 的范围不同）、#33887（`kv_rows` 缓冲区改用 `ggml_row_size` 计算，vec 路径不再 gather）、#33915 与 #33978（非量化与稀疏 KV 不再预留 F16 反量化 scratch）以及 #33533 的 MMA 判断重构（H4 在更严格的判断上仍然成立）——分支仍是同样的 23 个代码提交，只有 M1、M2、A9 三处冲突按“两边都保留”解决。再往前一次（a274a3948f，27 个上游提交，至 b12992）同样没有发现重复或替代，因此没有删除改动：范围内有 1 个 Metal 提交——#33608（FA 内核支持 BF16 K/V，并修复 `kv_rows` 的部分 chunk；不涉及 NAX tensor 内核与 NAX 矩阵乘内核，A6 与 H3/H5 在分派层叠加在上游单一 K/V 类型之上，A10 的 BF16 规则不变）——分支仍是同样的 23 个代码提交。再往前一次（f727eab9af，125 个上游提交，已过 b12839）同样没有发现重复或替代，因此没有删除改动：范围内有 7 个 Metal 提交——#32977（第二次 pipeline cache 查找）、#33226（ELU / EXPM1 / XIELU 的 Taylor 级数）、#33189（短行的 soft_max 与 sum_rows 每行一个线程）、#33534（删掉 head size 不是 32 倍数的量化 FA 实例；H5 只用 128/256/512）、#33272（tensor API 改为按 GPU family 而不是芯片名判断，我们的 `has_nax` 探针仍在它之上）、#33430（MUL_MAT 的权重 scale 变成两个算子的收尾步骤，A5b 的 `act_ready` 因此移进新的 `_impl`，GLU 融合保留带 scale 不触发的判断）与 #33178（FA bias API 清理，只有 `supports_op` 的改名碰到 Metal）——都不涉及这里测过的内核。上一次 rebase（115deee8ec，61 个上游提交，已过 b12839）同样没有发现重复或替代：Metal 提交有四个，#28898（FP8 / NVFP4 的权重 scale 收尾 kernel；A5 的 GLU -> 矩阵乘融合现在对带 scale 的权重不再触发，与 #28898 给 MUL_MAT_ADD 融合加的判断一致）、#33175（融合组的并发检查覆盖组内每个节点，更严格，这里不需要改）、#33217（ADD 链融合与批大小无关）与 #32533（BF16 src1 的支持检查），都不涉及这里测过的内核；#30139（递推状态原地读取）不改变 A4 的任何内核。上一次 rebase（28148b5f06，91 个上游提交，已过 b12776）同样没有发现重复或替代：Metal 提交是 #33034（K < 32 的 short mat-vec 把 lane 分摊到 src1 行，内核与行范围不同于 K3 与 H4）、#32942（top-k scratch）、#32947（分块提交图）与 #33050（撤销 iPhone command buffer），都不涉及这里测过的内核；唯一的适配在 K3，其 `_xr` 内核后缀现在由 `ggml_metal_op_mul_mat_xr_rows` 生成，因为 #33034 让 short 路径也会 `nr1 > 1`；#30685 让 Metal 的 `fast_async_host_input` 保持 false，S2-a 的标记路径不变；#31898 的 scratch API 预留调度器缓冲区，不是 A2 / A3 / I8 的 Metal 私有额外缓冲区。再往前一次（ae6a7ad2c5，36 个上游提交）逐个提交核对过：#32677 把 Metal 的 mul_mm 内核拆成 legacy 的 `mul_mm.metal` 与独立的 tensor API 版 `mul_mm_tensor.metal`（单独 metallib），A2、A3、I8、H4、M2、A8 都是 tensor 路径内核，因此代码原样移到 `mul_mm_tensor.metal`；#32825 为所有 Metal 路径加入 NVFP4，所以删除 A9 的 NVFP4 部分，A9 只保留 TQ1_0，并补上 #32677 为其他格式引入的 `_prec_bf16` / `_prec_f32` 注册；#31669 把 GDN 的 rollback 换成内核内 replay，A4 的 4-lane 内核也实现了同样的 replay（pending K 未对齐时回退到 32-lane 内核）；#32740 的带索引 FA bias 被 Metal 后端拒绝，#32824 与 #31815 互不相干，没有删除其他改动。rebase 到 `6e782a1e67` 时同时把 Llama-macOS 从 `db73a59` fast-forward 到 `57b0e43`（2 个上游提交：引擎固定值从 b12826 提到 b12970，以及 Delete 确认的修复），没有本地提交；再往前，Llama-macOS 从 `7d029fc` fast-forward 到 `db73a59`（8 个上游提交；唯一涉及引擎的一条把固定的引擎从 b12652 提到 b12826，下限 b11930 不变），没有本地提交，因此 app 侧不需要 rebase；app 使用的全部 flag、preset 键、路由、子命令与模型状态值都仍然存在，所以不需要源码改动。`build-app` 的构建号提到 12970，即 app 新的目标。app 使用的全部 flag、preset 键、路由、子命令、模型状态值与 `version` 输出格式都仍然存在，它解析的 preset 报错信息也没有变化，所以 app 不需要源码改动。项目目标、测试方法和取舍由我决定；调研、编写代码、测试和撰写文档时使用了 AI 工具，产出经过我人工检查。中文为原文，英文版由 AI 翻译。
