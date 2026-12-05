# Qwen4-35B-A3B on low-end hardware — research, experiment plan, progress log

Goal: run **Qwen/Qwen4-35B-A3B** as fast as possible (and with as much context as possible) on
GTX 1650 / 1660-class GPUs (4–6 GB VRAM, Turing, no tensor cores), 16–32 GB system RAM,
NVMe or SATA SSD. Pick the best engine, quant, speculative-decoding setup and engine-level
optimizations by measuring them, then ship an engine build + model variant + launcher.

Working dir of the original runs: the repository root.

---

## 0. Test box (measured 2026-12-04)

| item | value | note |
|---|---|---|
| GPU | GTX 1660 SUPER, 6 GB GDDR6 (336 GB/s), sm_75, 22 SM | exactly the target class |
| PCIe | Gen3 x16 | expert uploads for the MoE cache go over this (~12 GB/s) |
| CPU | Xeon E5-2690 v4, 14C/28T, AVX2/FMA (no AVX-512) | **cgroup CPU quota = 13.44 CPUs** → more than ~13 busy threads gets throttled |
| RAM | 62 GB physical, **cgroup limit 42.5 GiB**, **no swap for the container** | anon "balloon" process emulates 16/24/32 GB boxes accurately |
| Disk | NVMe (Sabrent) behind overlayfs, ~213 GB free | SATA SSD cannot be physically tested → model from measured IO |
| CUDA | 12.8 toolkit, driver 610 (CUDA 13.3) | |
| Net | HF CDN ~15 MiB/s/file with aria2c x16, ~50 MB/s with 2 files parallel | `scripts/dl.sh` |

Emulation methodology:
- **RAM tiers**: `scripts/balloon` allocates + touches anonymous memory (no swap → cannot be paged out) so the
  model process only has 16 / 24 / 32 GB (minus a ~2.5 GB "OS + desktop" allowance) to work with.
  Page cache of mmapped weights is evicted with `posix_fadvise(DONTNEED)` between runs (no drop_caches access).
- **VRAM tiers**: `scripts/vram_hog` holds N GB of VRAM to emulate a 4 GB GTX 1650. (Bandwidth/SM count of
  a 1650 is NOT emulated: 1650 has 14–16 SM and 128–192 GB/s → expect GPU-bound parts ~1.5–2.5x slower.)
- **SATA SSD**: no device available; measure bytes/IOPS read from disk per token and per prompt with
  `/proc/<pid>/io` and translate (SATA ≈ 0.5 GB/s seq, ~40–90k IOPS 4K QD32, much lower at QD1).
- **CPU tiers**: also run with `-t 6` to approximate a 6-core desktop.

---

## 1. Research findings

### 1.1 The model (config.json + model card)
- 40 layers = 10 x [3 x (Gated DeltaNet -> MoE) + 1 x (Qwen Sparse Attention (QSA) -> MoE)], hidden 2048.
- MoE: 256 routed experts, 8 routed + 1 shared active, expert FFN dim 512.
- QSA: 16 Q heads / 2 KV heads, head_dim 256, partial RoPE 64; DSA-like **indexer** (4 query heads, 1 shared
  128-d key, keys pooled in blocks of 4) selects ≤ 512 blocks = **2048 tokens** per query → attention cost per
  token is bounded regardless of context; only the cheap indexer scan grows with context.
- **Gated residual / hyper-connections**: 4 branches, low-rank 256 (the residual stream is 4 x 2048 wide).
- **N-gram embedding ("engram"/PLE)**: 20.5B params, table `per_layer_token_embd` [128 x 160M rows], used once
  at layer 2; **16 rows of 128 values per token** (bigram + trigram, 8 hash heads each). It is a pure lookup →
  it can live on **SSD** (≈ 16 x 72 B ≈ 1.2 KB per token at IQ4_NL, i.e. 16 random 4K page reads/token).
- MTP: 1 layer ("trained with multi-steps"), ~2B params incl. its own MoE.
- Native context 1,048,576. Vision encoder (0.9 GB mmproj) — not needed for text.
- Released 2026-12-03/04 → support is brand-new everywhere.

Parameter / memory math (ours):
- Routed experts: 40 x 256 x 3 x 2048 x 512 = **32.2B** params (~92% of the 35B).
- Non-expert trunk (attention, DeltaNet, shared experts, routers, HC, norms): ~1.4B + token_embd 0.51B + output 0.51B.
- Per decoded token on CPU experts: 40 x 8 x 3.1M = 1.0B expert params ≈ 0.35–0.5 GB read at 2.7–4 bpw.
  E5 v4 (4ch DDR4-2400, ~55 GB/s real) → bandwidth ceiling ~110+ tok/s; typical desktop DDR4 dual-channel
  (~35–40 GB/s) ~80 tok/s; in practice CPU compute (≈13 cores AVX2) is the real limit.
- KV cache: only 10 QSA layers have KV: 10 x 2 heads x 256 x (K+V) x 2 B = 20 KB/token at f16 (+ indexer keys).
  Strata quotes 10,560 B/token at its default. → 128K ctx ≈ 1.3–2.6 GB, 1M ctx ≈ 10–20 GB (f16), half at q8_0.
  DeltaNet recurrent state: 30 x 32 x 128 x 128 x 4 B ≈ 63 MB per sequence, independent of context.
  ⇒ **very long context is cheap for this architecture**; 256K+ looks feasible on 6 GB + 32 GB RAM.

### 1.2 Available GGUF quants (HF, 2026-12-04)
Unsloth `UD-*` (Dynamic v3.1, imatrix): every quant = 2 files, file 2 = engram table only
(IQ4_NL 11.52 GB for all ≤Q4, Q5_1 for Q5, Q8_0 for Q6/Q8). Main-file sizes (GB, include MTP head):

| quant | main file | MTP head | published mean KLD / top-1 |
|---|---|---|---|
| UD-IQ1_S | 9.75 | Q4_K | 0.3008 / 80.1% |
| UD-IQ1_M | 10.83 | Q4_K | |
| UD-IQ2_XXS | 11.88 | Q4_K | |
| UD-IQ2_XS | 12.95 | Q4_K | |
| UD-IQ2_S | 14.02 | Q4_K | |
| UD-IQ2_M | 15.09 | Q4_K | |
| UD-Q2_K_XL | 16.16 | Q4_K | |
| UD-IQ3_XXS | 17.21 | Q4_K | |
| UD-IQ3_S | 18.29 | Q4_K | |
| UD-Q3_K_XL | 19.36 | Q4_K | |
| UD-IQ4_XS | 20.52 | Q5_K | 0.0532 / 91.8% |
| UD-IQ4_NL | 21.58 | Q5_K | |
| UD-Q4_K_XL | 24.72 | Q5_K | 0.0375 / 93.2% (95.0 vs 95.3 BF16 on GSM8K/MATH/CRUX/MMLU-Pro) |
| UD-Q8_K_XL | 40.53 | BF16 | 0.0171 / 95.5% |

Engram precision: Q8_0 table instead of IQ4_NL lowers mean KLD ~6% on UD-Q4_K_XL (unsloth). IQ4_NL table
RMSE 0.076 rel. Table is a lookup → precision costs SSD/RAM space, never compute.

Bartowski (b12969, per-tensor computed layouts, single file incl. table): KLD (vs bf16, wiki):
Q4_K_M 0.059 · IQ4_XS 0.066 · Q3_K_L 0.112 · IQ3_M 0.113 · Q3_K_M 0.129 · IQ3_XXS 0.170 · Q2_K 0.284 ·
IQ2_M 0.283 · IQ2_XS 0.396 · IQ1_M 0.698. Note Q3_K family beats IQ3 at this size here (computed layout).
MTP stored at Q4_0 "for speed".

ggml-org: Q2_K (routed gate/up Q2_K, down Q4_K, trunk Q8_0, HC BF16), Q4_K_M, Q8_0; MTP sidecars BF16/Q8_0/Q4_0.

Other formats: **Strata** packs (QAT, per-expert mixed precision by usage, 2.13 bpw "Compact" 11.49 GB,
top-1 agreement 89.3%; Balanced 4.85 bpw 22.6 GB 96.8%), Huawei MACaQ-R Q4_K_M (35 GB, calibrated
refinement, llama.cpp-compatible), NVFP4/FP8 (Blackwell/Hopper only — irrelevant for Turing),
MLX (Mac only), `neroued/...-NInfer` (unknown engine, 33.8 GB).

### 1.3 Engines
- **llama.cpp mainline** (PR #33626, `qwen4exp` graph): full support incl. QSA indexer, PLE lazy loading
  (`--lazy-mode auto|on|off`, `--load-mode mmap|none|dio|mlock`), `--ple/--shard` to attach another table,
  MTP (`--spec-type draft-mtp --spec-draft-n-max N`), `-ot`, `--cpu-moe`, `--n-cpu-moe N`, and a new
  **GPU MoE expert cache** `--moe-cache-mib N` + `--moe-cache-cpu-share F` (unsloth reports ~1.8x decode on
  8 GB GPUs: 53 → 95 tok/s). This is the baseline and the most likely base for our engine.
- **Strata** (Niko1221/Strata, MIT): purpose-built; GPU expert cache + router-guided prefetch from RAM/SSD,
  QAT mixed-precision packs; claims "starts on 6 GB GPU". Must be benchmarked head-to-head.
- **Unsloth Desktop / `unsloth run`**: wraps llama.cpp, auto-places engram on SSD, MoE GPU cache.
- vLLM / SGLang / TokenSpeed: need FP8/NVFP4/BF16 weights in VRAM → not viable on 6 GB Turing.
- (see §1.5 for the engine-landscape research agent's findings: ik_llama.cpp, KTransformers, etc.)

### 1.4 Speculative decoding options
- **MTP** (built into every unsloth/bartowski GGUF; ggml-org sidecars). Acceptance ~0.89 @depth1, 0.68 @2,
  ~0.5 @3. Reported decode speedups 1.2–1.35x on all-GPU setups, depth 1–2 best; depth 3 hurts prose.
  **Open question for us**: with experts on CPU, verifying k+1 tokens touches the union of their experts
  (up to 8(k+1) experts/layer) → the verify step costs more than on GPU; may shift the optimum to depth 1,
  or make MTP a bigger win if the GPU-cache hit rate is high. Must measure.
- **DFlash2** draft (RadixArk, 395M, 5 layers, AL 4.35 on GB300): SGLang-only today.
- **n-gram / lookup decoding** (`--spec-type ngram-*`): free, good for code/RAG/edit tasks; can stack with MTP.

### 1.5 Engine landscape research (agent, 2026-12-04)
- **ik_llama.cpp** merged Qwen4 support today (PR #3083). Loads mainline/unsloth GGUFs unchanged.
  `-dple/--defer-ple` keeps the engram on file. MTP syntax: `--spec-type mtp:n_max=1`. Fused MoE is on by
  default; also `-ser` smart expert reduction, `-prexp` expert prefetch, a MoE cache with `classlru` policy,
  and IQ_K/IQ_KS/KT quants with CUDA MMQ. Reported on a 4070 with experts on CPU (`-t 8`), IQ4_KS:
  TG 41.9 → 47.2 tok/s with MTP (68% acceptance), PP 601–742. Bug: `-np > 1` QSA is wrong past 2048 cells.
  ⇒ **head-to-head candidate vs mainline.**
- **mainline llama.cpp**: QSA indexer is a real CUDA op, but attention is *masked dense* FA over the full KV
  → attention compute still grows with context. Open bugs: **#33673 CUDA crash with draft-mtp n_max ≥ 2**
  (use 1); #33687 CUDA 13.1 MMQ MoE bug (we use 12.8). **GTX 16xx (no tensor cores)**: ggml-cuda warns and
  recommends `-DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" -DGGML_CUDA_FORCE_MMQ=ON` (CUDA 12);
  issue #30524 reports the native sm_75 build ~5x slower at prompt processing on 1660 SUPER → **E0.1b**.
  `--moe-cache-mib` = mainline PR #29887 (LRU, applies to batches ≤ 32 tokens, suggested ~10% of expert
  bytes); `--moe-cache-cpu-share` + `scripts/moe-cache-tune.py` = PR #30966. Example on a 3060 12 GB:
  `-ncmoe 27 --moe-cache-mib 2432 --moe-cache-cpu-share 0.8 --fit off` → 37.5 → 55.7 tok/s. It can be
  slower below ~75% hit rate. Use `--fit off` with manual `-ncmoe`.
- **Strata**: llama.cpp/ggml-derived engine; 0.16 GiB "guide" predicts next experts for prefetch; GPU
  expert cache + CPU computes misses concurrently + next layer's experts streamed during attention;
  low-RAM mode. Needs **CUDA toolkit 13** to build (we have 12.8; driver supports 13.3 → can install
  `cuda-toolkit-13-x`). Turing is supported; GTX 16xx unverified. Flags: `--expert-cache`,
  `--resident-budget-gib`, `--vram-reserve-mib`, `--kv int8|q4_0|k8v4`, `--mtp`, `--low-ram`.
- **Not viable**: vLLM/SGLang (NVFP4/SM100+ only), KTransformers (no Qwen4), PowerInfer (no Qwen4),
  NInfer (RTX 5090 only). ExLlamaV3 has PRs opened today for QSA and a disk n-gram table (not merged).
- **Reference numbers** (secondary sources): Qwen3.6-35B-A3B UD-Q4_K_M on GTX 1650 4 GB + i7-7700 DDR4-2133,
  `-ngl 99 -ncmoe 38 -fa on -t 4` ≈ 20 tok/s TG and 66 t/s PP. Strata with Qwen3.6 on a 3060: 59.7 tok/s.
- **Speculative decoding**: mainline also has `draft-dflash2`, `draft-eagle3`, `ngram-mod`, `ngram-map-k`,
  `ngram-cache`. The only Qwen4 DFlash2 draft is BF16 for SGLang (a GGUF conversion would be needed).
  Unsloth advises MTP depth 1 when experts spill to CPU.

**Engines to benchmark: mainline llama.cpp (2 build variants), ik_llama.cpp, Strata.**

---

## 2. Hardware tiers we optimize for

| tier | GPU | VRAM | RAM | disk | budget for weights in RAM (after OS ~3 GB, KV, buffers) |
|---|---|---|---|---|---|
| T-A (min) | GTX 1650 | 4 GB | 16 GB | SATA SSD | ~11–12 GB |
| T-B | GTX 1660/S/Ti | 6 GB | 16 GB | NVMe | ~11–12 GB |
| T-C | GTX 1660/S/Ti | 6 GB | 24 GB | NVMe | ~19 GB |
| T-D | GTX 1660/S/Ti | 6 GB | 32 GB | NVMe | ~27 GB |

Implication: the engram table (11.5 GB+) must stay on SSD for T-A/T-B/T-C; main weights must fit in
RAM + VRAM: T-B → ≈ UD-IQ2_M..UD-Q3_K_XL (15–19 GB); T-D → UD-Q4_K_XL (24.7 GB) + engram in page cache.

---

### 2.1 Measured component sizes (GiB, from GGUF headers, `scripts/gguf_sizes.py`) — E0.4
Main file of each unsloth quant (engram table is a separate 10.73 GiB IQ4_NL file):

| quant | routed experts (bpw) | trunk | lm_head | token_embd | MTP | total |
|---|---|---|---|---|---|---|
| UD-IQ1_M | 7.89 (2.10) | 1.11 | 0.27 | 0.27 | 0.45 | 10.07 |
| UD-IQ2_XXS | 8.67 (2.31) | 1.21 | 0.33 | 0.27 | 0.45 | 11.05 |
| UD-IQ2_M | 11.61 (3.10) | 1.31 | 0.33 | 0.27 | 0.45 | 14.05 |
| UD-Q2_K_XL | 12.36 (3.30) | 1.49 | 0.39 | 0.27 | 0.45 | 15.04 |
| UD-IQ3_XXS | 13.20 (3.52) | 1.59 | 0.39 | 0.27 | 0.45 | 16.02 |
| UD-Q3_K_XL | 15.03 (4.01) | 1.76 | 0.39 | 0.27 | 0.45 | 18.02 |
| UD-IQ4_XS | 16.25 (4.33) | 1.45 | 0.39 | 0.33 | 0.55 | 19.10 |
| UD-Q4_K_XL | 19.92 (5.31) | 1.76 | 0.39 | 0.27 | 0.55 | 23.01 |
| ggml-org Q2_K | ≈12.4 (Q2_K gate/up, Q4_K down) | Q8_0 | | | | |

Notes: unsloth's names do not track expert bits (UD-Q3_K_XL experts are 4.0 bpw, UD-IQ2_M 3.1).
Shared expert 0.12 GiB. Trunk is mostly Q8_0 (hyper-connections BF16).

Fit per tier (RAM for weights ≈ RAM − 3 GB OS − ~1 GB process; VRAM for experts ≈ VRAM − trunk/head/
shexp/MTP − compute buffers − KV):
- T-A (4 GB / 16 GB): ~12 GiB RAM + ~0.5 GiB VRAM for experts → **UD-IQ2_M or UD-Q2_K_XL**.
- T-B (6 GB / 16 GB): ~12 GiB RAM + ~2.3 GiB VRAM → UD-IQ2_M/Q2_K_XL with MoE cache (all experts in RAM),
  or **UD-IQ3_XXS with a static split** (~1.2 GiB of experts only in VRAM).
- T-C (6 GB / 24 GB): ~20 GiB RAM → UD-Q3_K_XL or UD-IQ4_XS, cache or split.
- T-D (6 GB / 32 GB): ~28 GiB RAM → UD-Q4_K_XL (19.9) comfortably; UD-Q5 (~23 GiB experts) possible.
- Gap worth a custom quant: experts at ~2.6–2.9 bpw (between UD-IQ2_XXS 2.31 and UD-IQ2_M 3.10) for T-A.

## 3. Experiment plan

Metrics for every run: decode tok/s (tg128 and long generations), prefill tok/s (pp512/pp2048), peak RSS,
VRAM used, disk bytes read/token, and quality (KLD / top-1 vs reference, PPL, small task suites).
Bench prompts: (a) prose, (b) code, (c) long-context (8K/32K/128K) retrieval.

### Measurement rules (adopted after review)
- Decode comparisons use **real fixed prompts** (prose / code / thinking) through llama-server or llama-cli,
  greedy, fixed token count — NOT llama-bench (random token ids distort routing, cache hit rate, MTP
  acceptance). llama-bench is only for build-variant and prefill sanity checks.
- **No timed run while a build or download is running** (shared 13.4-CPU quota and cgroup page cache).
  Always pass `-t` explicitly.
- Headline numbers for the target tiers at **4 and 6 threads pinned to distinct physical cores**; the
  13-thread figure is logged as an upper bound only (this Xeon has quad-channel RAM).
- Our KLD numbers (reference = local Q6/Q8) are only comparable with each other, never with published
  tables; 4-bit candidates are below the noise floor → finalists are chosen by task evals + a looping check.
- Quant x placement is one grid per tier: at 16 GB, "small quant + MoE cache (all experts in RAM)" vs
  "bigger quant + static `-ncmoe` split (some experts only in VRAM)" vs Strata low-RAM. Residency is
  verified via RSS + page cache.
- Download only quants whose computed fit (from GGUF headers) sits on a tier boundary.
- Context limit per tier = memory fit **and** prefill time; prompt cache / slot save-restore goes in the deliverable.
- Fork changes are kept as patch files under `patches/`, not git commits.

### Phase 0 — infrastructure
- E0.1 Build llama.cpp (CUDA sm_75, native AVX2). Smoke test load + generate.
- E0.2 Tools: `balloon` (RAM tier), `vram_hog` (4 GB tier), `bench.sh` (llama-bench / llama-server wrappers),
  IO accounting, result logging into this file.
- E0.3 Quality harness: reference logits from the best quant that fits (UD-Q6_K or Q8 with mmap) on a fixed
  ~20K-token wiki + code + chat text; `llama-perplexity --kl-divergence`; plus a small GSM8K/HumanEval subset
  via llama-server for finalists.

### Phase 1 — quant selection (quality vs size per tier)
- E1.1 Candidates: UD-IQ2_XXS, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL,
  ggml-org Q2_K, bartowski Q3_K_M / IQ3_XXS / IQ2_M (computed layouts), Strata Compact/Balanced (own engine).
- E1.2 Measure KLD/top-1 + speed of each in the tier it targets; pick the Pareto front.
- E1.3 Engram precision: IQ4_NL vs Q5_1 vs Q8_0 table (quality gain vs disk/page-cache cost).

### Phase 2 — llama.cpp placement / runtime tuning (on the Phase-1 winners)
- E2.1 Baselines: `-ngl 99 --cpu-moe` vs `--n-cpu-moe N` (max N that fits) vs `--moe-cache-mib` sweep
  (1–4.5 GB) x `--moe-cache-cpu-share` sweep.
- E2.2 Threads (4/6/8/10/12/13/14/20/28), `-tb`, CPU affinity, `--prio`, `-ub/-b` for prefill
  (512/1024/2048/4096), FA on/off, `--no-op-offload` vs offload (prefill uses GPU for CPU experts?).
- E2.3 Load mode mmap vs none vs dio; lazy-mode on/auto/off for engram; hugepages (THP) effect.
- E2.4 Tensor placement: output/lm_head (0.5B params) GPU vs CPU; token_embd CPU; shared experts GPU;
  MTP head GPU.
- E2.5 CPU repack (`--repack` / extra buffer types) for Q4_0/IQ4_NL/Q8_0 on AVX2.
- E2.6 KV cache: f16 vs q8_0 vs q4_0 (K and V separately); KV on GPU vs CPU (`-nkvo`).

### Phase 2b — PREFILL (user priority, 2026-12-04: "best prefill speed, not just decoding")
With routed experts in host RAM, prefill of a batch either (a) uploads every used expert to the GPU per
micro-batch (op offload, PCIe-bound: ~15 GiB of experts / ~12 GB/s pinned ≈ 1.3 s per ubatch) or (b) runs
experts on the CPU (compute-bound). Levers to test:
- E2.7 `-ub/-b` 512 → 1024 → 2048 → 4096 → 8192 (amortizes the expert upload over more tokens).
- E2.8 pinned host experts (`-lm none` / `mlock` / `dio`) vs mmap (pageable → slow uploads).
- E2.9 build variants: FORCE_MMQ (+46% already measured), ik_llama.cpp (fused MoE, sparse-FA prefill for QSA,
  `-amb`, `-prexp`), `GGML_CUDA_*` options; op-offload threshold (`--no-op-offload` comparison).
- E2.10 KV/attention at long prompts: FA on, KV f16 vs q8_0 (q8 FA kernels on Turing), QSA cost vs depth.
- E2.11 prompt caching (`--cache-reuse`, slot save/restore, `--cache-ram`) → avoid re-prefilling system
  prompts / chat history; this is the biggest practical prefill win for chat and agents.
- E2.12 quant type effect on prefill (MMQ kernels differ per type: IQ3_S/IQ2 vs Q4_K/Q5_K).
- E2.13 speculative-free prompt lookup is n/a; but check `-ub` vs VRAM headroom vs MoE-cache size trade-off.

### Phase 3 — speculative decoding
- E3.1 MTP depth 1/2/3, prose vs code vs thinking, with CPU experts + MoE cache.
- E3.2 MTP head precision (Q4_0 vs Q4_K vs Q8_0 sidecar), MTP on GPU vs CPU.
- E3.3 n-gram lookup (`ngram-mod` etc.) alone and stacked with MTP.
- E3.4 Greedy vs sampling (temp 0.7/1.0) acceptance.

### Phase 4 — context window push
- E4.1 Max context per tier with f16/q8_0/q4_0 KV, KV on GPU vs RAM: 32K → 64K → 128K → 256K → 512K → 1M.
- E4.2 Decode and prefill speed vs depth (`llama-bench -d 0,8K,32K,128K`); check the indexer cost.
- E4.3 Needle-in-haystack / retrieval sanity at the max context with quantized KV.

### Phase 5 — new engine-level optimizations (our fork)
Candidate ideas, ranked by expected payoff; each gets an experiment if Phase 2–4 show headroom:
- E5.1 **Usage-aware static expert pinning**: profile routing frequencies on a calibration set, pin the
  hottest experts on the GPU (per layer), rest on CPU — compare with the dynamic `--moe-cache`.
- E5.2 **Frequency-aware mixed-precision experts** (Strata-like, but in GGUF): cold experts 2-bit, hot experts
  4-bit; needs per-expert quant types or split tensors (hot/cold) + a remapped router.
- E5.3 **Router look-ahead prefetch**: predict layer L+1 experts from layer L hidden state (or the MTP draft)
  and upload them to the GPU cache asynchronously while layer L computes.
- E5.4 **Adaptive expert reduction** (top-k 8 → 6/7 when router mass is concentrated): speed vs KLD.
- E5.5 **Engram/PLE**: lazy SSD reads vs RAM; prefetch next token's 16 rows; `madvise(RANDOM)` to stop
  read-ahead wasting page cache on SATA; small LRU row cache.
- E5.6 CPU hot path: fused gate/up expert matmul, AVX2 kernel choice for the quant types we ship,
  thread pinning to physical cores, overlapping CPU expert compute with GPU attention.
- E5.7 Speculative: adaptive MTP depth based on running acceptance; MTP + n-gram hybrid.
- E5.8 Prompt processing: GPU-side expert compute for large batches (stream experts over PCIe) — tune the
  batch threshold (`--op-offload` heuristics) for 4–6 GB cards.

### Phase 6 — deliverable
- A llama.cpp fork build ("engine") + our chosen/custom quant(s) per tier + `run.sh` launcher that detects
  VRAM/RAM/disk and picks quant + flags; documented results tables.

---

## Cloud reference machine
Quality work (BF16 reference logits, KLD and task evals of every quant, router statistics) ran on a rented
RTX PRO 6000 96 GB box for a few hours; all speed numbers come from the GTX 1660 SUPER.

## 4. Progress log
(newest last; every experiment: ID, config, numbers, conclusion)

- 2026-12-04 15:00 — box inspected; research started; llama.cpp cloned (commit 7a7142b) and CUDA build started.
- 2026-12-04 15:10 — HF via `hf` CLI ≈ 1 MB/s; aria2c x16 ≈ 15–50 MB/s → all downloads via `scripts/dl.sh`.
  Downloading: unsloth engram IQ4_NL table + UD-Q3_K_XL main.

- 2026-12-04 15:35 — rented an RTX PRO 6000 for quality work; mainline 7a7142b built for sm_120;
  BF16 + 8 unsloth quants + ggml-org Q2_K downloaded there (~750 MB/s).
- 2026-12-04 15:41 — E0.3 BF16 reference logits: corpus = 260 KB wikitext-2 test + 140 KB Python
  (`data/kld_corpus.txt`), ctx 2048, 53 chunks = 108K tokens. BF16 PPL 3.6303. 27 GB logits.
- 2026-12-04 15:50 — E1.2 KLD done for 8 quants (table 5.1). Quants show PPL *below* BF16 on this corpus
  (imatrix calibration likely overlaps wiki/code) → use KLD/top-1, not PPL.
- 2026-12-04 16:00 — E0.1/E0.1b first end-to-end runs on the 1660 (table 5.2): mainline native sm_75 vs
  `61-virtual;80-virtual + FORCE_MMQ`: same decode, **FORCE_MMQ +46% prefill** → use the MMQ build.
  First load of the MMQ build takes 82 s (PTX JIT, cached afterwards).
- 2026-12-04 16:05 — E2.2 thread sweep (table 5.3): 12 threads best on this box; **13–14 threads collapse**
  because of the 13.44-CPU cgroup quota → never exceed 12 here.
- ik_llama.cpp 241f749 (has Qwen4 PR #3083) cross-built for sm_75 on the big box (local build too slow)
  → `ik_bin/`.
- Task evals round 1 (GSM8K-400 off, HumanEval off, GSM8K thinking): saturated (~96% / 92–93% / 98% for
  BF16, UD-IQ2_M, UD-Q3_K_XL) → not discriminative. Round 2 queued: MMLU-Pro 700 (off) + MATH-500 L5 (thinking).
- Unsloth engram table stamped as split 2/2 (`scripts/set_split.py`) and symlinked as `-00002-of-00002` into each
  quant dir → no `--ple` needed, one table file serves all ≤Q4 unsloth quants.

- 2026-12-04 16:30 — review #2 → changes: bench.py now uses a **different prompt per rep**, 512 tokens,
  logs every rep and the cgroup throttling delta (earlier cache numbers re-used identical greedy prompts
  → LRU may have been warmed → treat table 5.4 as optimistic until re-measured). Tier emulation script
  `scripts/tier_bench.sh` (balloon + VRAM hog incl. 500 MiB for a desktop display; 2.5 GiB extra hog for 4 GB tier;
  disk bytes read from cgroup io.stat). "CPU reads pinned memory slowly" is a HYPOTHESIS (think prompt hit
  21.7 t/s on the same config) — untested cell: mmap + cache + cpu-share 0.5–0.8.
- Decision rule for quants (set before round-2 results): if task evals are within noise (±4 pp MATH-L5,
  ±2 pp MMLU-Pro), take the **largest quant that fits the tier with the cache**; KLD only excludes the bottom
  (UD-IQ2_XXS, UD-IQ1_M).
- Big box queue: (a) custom quants from BF16 + unsloth imatrix — control replica of UD-Q3_K_XL, trunk Q8_0→Q6_K,
  trunk→Q5_K (frees ~0.4–0.6 GiB VRAM for cache) + KLD; (b) Q8_0 engram table KLD; (c) next: ~2.7 bpw expert mix
  via `llama-quantize --target-size` for the 4 GB tier.
- Round-1 task evals finished for all 8 quants + BF16: all within noise (GSM8K 96–97%, HumanEval 91–95%, even IQ1_M).

## 5. Results tables

### 5.1 E1.2 — quant quality vs BF16 (our corpus, 108K tokens, ctx 2048, all with IQ4_NL engram table)
| quant | main GiB | experts bpw | mean KLD | 99% KLD | same top-1 | RMS Δp |
|---|---|---|---|---|---|---|
| UD-IQ1_M | 10.07 | 2.10 | 0.1696 | | 86.06% | |
| UD-IQ2_XXS | 11.05 | 2.31 | 0.1381 | | 87.43% | |
| UD-IQ2_M | 14.05 | 3.10 | 0.0775 | 0.954 | 90.56% | 7.90% |
| UD-Q2_K_XL | 15.04 | 3.30 | 0.0679 | | 91.21% | |
| UD-IQ3_XXS | 16.02 | 3.52 | 0.0544 | | 92.03% | |
| UD-Q3_K_XL | 18.02 | 4.01 | 0.0412 | 0.510 | 93.14% | 5.87% |
| UD-IQ4_XS | 19.10 | 4.33 | 0.0387 | | 93.65% | |
| UD-Q4_K_XL | 23.01 | 5.31 | 0.0274 | | 94.47% | |

Task evals round 1 (BF16 / UD-IQ2_M / UD-Q3_K_XL): GSM8K-400 non-thinking 96.0 / 96.0 / 96.5%;
HumanEval non-thinking 92.1 / 92.7 / 93.3%; GSM8K thinking 97.9% all; no length-cap hits.

### 5.2 E0.1 — engine/build end-to-end (1660S, UD-Q3_K_XL, `-ngl 99 -cmoe -fa on -c 16384 -t 12`)
| build | tg prose | tg code | tg think | pp (2K) | VRAM |
|---|---|---|---|---|---|
| mainline native sm_75 | 21.53 | 21.60 | 19.64 | 139.6 | 3258 MiB |
| mainline 61v/80v + FORCE_MMQ | 20.05 | 20.53 | 21.18 | **204.1** | 3252 MiB |

### 5.4 E2.1 — expert placement / GPU MoE cache (mainline MMQ, UD-Q3_K_XL, c=16K, 1660S)
moe-cache-tune.py (12 thr, `-lm none`): cache 1536 MiB share 0 → 31.8 t/s (80% hits); 1920 MiB share 0 →
32.9 t/s (84% hits); share 0.5/0.95 → 9.6–22.6 t/s. **Any CPU share is harmful here** (CPU reading
pinned `-lm none` buffers is slow: no repacked CPU layout). Max cache that fits next to the trunk: ~1936 MiB.

| config | tg prose | tg code | tg think | pp 4K | VRAM | RSS |
|---|---|---|---|---|---|---|
| `-cmoe -lm none` t12 | 12.6 | 15.5 | 21.7 | 254.9 | 3278 | 17.1 |
| `-cmoe -lm none --moe-cache-mib 1920` t12 | **30.1** | **27.3** | **29.5** | 271.8 | 5228 | 17.1 |
| `-cmoe --moe-cache-mib 1920` (mmap) t12 | 25.1 | 22.7 | 24.8 | 220.2 | 5198 | 19.5 |
| `-ncmoe 35 -lm none` (5 layers on GPU) t12 | 23.6 | 14.5 | 23.7 | 268.8 | 5354 | 15.0 |
| `-cmoe -lm none` t6 | 18.0 | 16.3 | 13.4 | 251.6 | 3278 | 17.0 |
| `-cmoe -lm none --moe-cache-mib 1920` **t6** | **29.4** | **27.0** | **28.6** | 270.9 | 5228 | 17.0 |

Findings: (1) GPU MoE cache + pinned experts = **+35–40% decode vs best no-cache config, and almost
independent of CPU threads** (6 threads ≈ 12 threads) → excellent for weak desktop CPUs; bottleneck moves
to PCIe uploads of cache misses → hit rate (cache size) is the key lever → every MiB of VRAM freed
(smaller trunk quant, smaller compute buffers) converts into speed. (2) mmap'd experts upload slower
(pageable) → −17%. (3) static split loses to the cache. (4) no-cache `-lm none` runs are noisy (CPU path).

### 5.5 E2.7 — prefill vs micro-batch (8K prompt, cache 1920 MiB, `-lm none`, t12)
| -ub/-b | 512 | 1024 | 2048 | 4096 | 2048 + mmap |
|---|---|---|---|---|---|
| pp t/s | 262.7 | 368.7 | **467.4** | OOM (1.2 GB compute buffer) | 419.4 |
| VRAM MiB | 5200 | 5302 | 5668 | — | 5638 |
Decode unchanged by -ub. **-ub 2048 = +78% prefill vs default 512.** Cache size and -ub compete for VRAM.
Rough model: ~15 GiB of experts uploaded per ubatch at ~12 GB/s (≈0.63 ms/token at ub 2048) + GPU compute
≈ serial → overlapping layer L+1 expert upload with layer L compute (double buffering) is a candidate
engine optimization (E5.8).

### 5.6 E0.1c/d — build/engine re-pick under the cache regime (UD-Q3_K_XL, t6, `-cmoe`, new bench: 3 distinct prompts, 512 tok)
| engine/build | config | tg prose | tg code | tg think | pp 8K | VRAM |
|---|---|---|---|---|---|---|
| mainline native sm_75 | pin, cache 1400, ub 2048 | 26.48 | 24.80 | 26.87 | 197.7 | 5122 |
| **mainline FORCE_MMQ** | pin, cache 1400, ub 2048 | **26.72** | **25.33** | **27.05** | **458.9** | 5120 |
| mainline FORCE_MMQ | pin, cache 1400, ub 512 | 28.05 | 25.62 | 26.96 | 256.0 | 4652 |
| ik_llama.cpp sm_75 | `--no-mmap -dple`, cache 1400, ub 512 | 26.90 | 25.26 | 25.98 | 69.8 | 4810 |
| ik_llama.cpp | + `--moe-cache-policy classlru` | 27.44 | 26.33 | 27.75 | 76.1 | 4810 |
| ik_llama.cpp | cache 900, ub 1024 | 23.46 | 22.39 | 22.62 | 131.3 | 4830 |
| ik_llama.cpp | no cache, ub 2048 | 15.39 | 15.30 | 15.34 | 176.9 | 4956 |
Findings: FORCE_MMQ = **2.3x prefill** over native sm_75 under the cache regime, same decode → mainline MMQ build
is the engine base. ik_llama.cpp: decode on par (classlru +2–4%), prefill 3.4x worse (no dp4a MMQ path for these
types on a tensor-core-less Turing), its compute buffer at ub 2048 is ~2 GB (OOM next to the cache) and without
`-dple` it pins the 10.7 GiB engram table in RAM (fatal on 16 GB). → **ik_llama.cpp rejected for this hardware**;
classlru policy idea worth porting (E5.x). The varied-prompt bench gives ~10% lower decode than the first
cache numbers (table 5.4 was optimistic as suspected).

Round-2 evals — BF16 reference: **MMLU-Pro (700, non-thinking) 78.86%, MATH-500 L5 (134, thinking) 87.31%**
(cap-hit 2.2%, mean 1783 completion tokens). 42 min per model → only the 16 GB-tier contenders are evaluated
(UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL), in parallel on the big GPU.

### 5.7 E2.14 — mmap'd experts + GPU cache + CPU share of misses (UD-Q3_K_XL, ub 512, cache 1400, t6)
| config | tg prose | tg code | tg think | VRAM | RSS |
|---|---|---|---|---|---|
| mmap, share 0 | 23.20 | 20.89 | 22.41 | 4622 | 19.8 |
| mmap, share 0.5 | 24.84 | 22.00 | 24.59 | 4628 | 19.8 |
| mmap, share 0.8 | 25.63 | 25.34 | 27.01 | 4628 | 19.8 |
| (ref) pinned, share 0 (table 5.6) | 28.05 | 25.62 | 26.96 | 4652 | 20.7 |
→ With **mmap'd** (reclaimable, not pinned) experts, letting the CPU compute 80% of the misses (Strata-style
hybrid) recovers almost all of the pinned speed (−0…−9%). This is the mode to use when RAM is tight (16 GB tier),
because pinned memory cannot be reclaimed by the OS. (12-thread rows: see below when done.)

### 5.8 E5.0 — trunk precision (custom quants from BF16 + unsloth imatrix, UD-Q3_K_XL layout)
| variant | main GiB | mean KLD | 99% KLD | same top-1 |
|---|---|---|---|---|
| our replica of UD-Q3_K_XL (trunk Q8_0) | 18.02 | 0.0522 | 0.663 | 92.36% |
| trunk Q6_K | 17.73 | 0.0522 | 0.648 | 92.33% |
| trunk Q5_K | 17.57 | 0.0561 | 0.697 | 91.93% |
| (unsloth's own UD-Q3_K_XL) | 18.02 | 0.0412 | 0.510 | 93.14% |
→ **Trunk Q8_0 → Q6_K is free** (no KLD change) and frees ~0.3 GiB VRAM for the MoE cache; Q5_K costs +0.004.
Our from-BF16 pipeline is worse than unsloth's own files (0.052 vs 0.041) — unsloth's process is more than
"imatrix + types". → Our model variants are made by **re-quantizing unsloth files in place** (experts copied
byte-exact, only trunk Q8_0 → Q6_K) — running for UD-Q3_K_XL, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS.

### 5.9 Round-2 task evals (big box, llama.cpp, IQ4_NL table) — MMLU-Pro 700 non-thinking / MATH-500 L5 134 thinking
| model | main GiB | MMLU-Pro | MATH-L5 | cap-hit | mean toks |
|---|---|---|---|---|---|
| BF16 | 67 | 78.86% | 87.31% | 2.2% | 1783 |
| UD-IQ2_M | 14.05 | 77.71% | 88.06% | 0.7% | 1950 |
| UD-Q2_K_XL | 15.04 | 79.29% | 88.06% | 1.5% | 2009 |
| UD-IQ3_XXS | 16.02 | 78.43% | 85.82% | 0.0% | 1640 |
| UD-Q3_K_XL | 18.02 | 79.14% | 86.57% | 2.2% | 2020 |
| UD-IQ4_XS | 19.11 | 79.43% | 82.09% | 3.0% | 1953 |
| UD-Q4_K_XL | 23.02 | 79.43% | 84.33% | 1.5% | 1935 |
| UD-IQ2_XXS | 11.05 | 77.14% | **81.34%** | 3.0% | 2394 |
| UD-IQ1_M | 10.07 | 77.29% | 82.84% | 3.7% | 2781 |
| mixA (§5.15) | 12.11 | 75.14% | 83.58% | 3.7% | 2326 |
| mixB (§5.15) | 12.93 | 77.43% | 82.09% | 3.0% | 2012 |
Noise: ±2 pp (MMLU-Pro), ±4 pp (MATH-L5). **UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS and UD-Q3_K_XL are all statistically indistinguishable from
BF16** on these tasks (KLD 0.07–0.08 does not translate into task loss) → 2-bit-class unsloth quants are
viable for the 16 GB tier.
**UD-IQ2_XXS / UD-IQ1_M fall outside the noise band on MATH-L5 (−6.0 / −4.5 pp vs BF16, −6.7 pp vs UD-IQ2_M)** and
think 34–56% longer with more cap hits → measurable degradation on hard reasoning (MMLU-Pro still within noise).
SE of one MATH-L5 score ≈ 3.1 pp (n=134), so −6.7 pp ≈ 1.5σ — consistent with the KLD ranking, not conclusive alone.
**Grouped:** the 4 quants below UD-IQ2_M (IQ1_M, IQ2_XXS, mixA, mixB: experts 7.9–10.6 GiB) average **MATH-L5 82.5% /
MMLU-Pro 76.7%** vs **87.1% / 78.7%** for UD-IQ2_M and above (incl. BF16) → a real quality knee between ~10.5 and
11.6 GiB of routed experts. The splices do not buy back quality (mixB, KLD 0.109, is no better on tasks than IQ2_XXS).
**Update with the 4-bit rows (run last):** UD-IQ4_XS scores 82.1% and UD-Q4_K_XL 84.3% on MATH-L5 — *below* UD-IQ2_M
(88.1%) although their KLD is 2× lower. So a single MATH-L5 score swings ±4 pp by chance (as the SE said), and the
IQ2_XXS MATH-L5 drop alone proves nothing. What survives: (a) **MMLU-Pro**: the 4 sub-knee quants average 76.7%
vs **78.9%** for the 7 models at UD-IQ2_M and above (BF16 incl.; range 77.7–79.4) — 2.2 pp, every sub-knee quant is
below every quant ≥ Q2_K_XL; (b) **thinking length**: sub-knee quants think 2378 tokens per MATH problem on average
(2012–2781) vs 1899 (1640–2020) for all others (IQ4_XS 1953, Q4_K_XL 1935) — +25%, a steadier signal than accuracy
(and ~25% more decode time per answer, which eats part of IQ2_XXS's speed advantage); (c) KLD (§5.2). Conclusion unchanged but stated honestly: **UD-IQ2_XXS costs ~2 pp
of MMLU-Pro and ~25% longer reasoning; it is the speed pick, UD-IQ2_M+ the quality pick**; above UD-Q2_K_XL the
task evals cannot separate the quants at all (4-bit buys nothing measurable over 2.5–3-bit here).

Trunk Q8_0→Q6_K by in-place requant of unsloth files (experts byte-exact):
UD-Q3_K_XL 0.0412→0.0428 KLD (−0.29 GiB), UD-IQ2_M 0.0775→0.0784 (−0.07 GiB), UD-Q2_K_XL 0.0679→0.0685 (−0.12 GiB),
UD-IQ3_XXS 0.0544→0.0554 (−0.12 GiB). Small savings for the 2–3-bit quants (their trunks are already mostly <Q8).

### 5.10 Phase 3 — speculative decoding under the cache regime (UD-Q3_K_XL, pinned, cache 1000, t6, 3 prompts x 512 tok)
| config | prose (acc) | code (acc) | think (acc) |
|---|---|---|---|
| no spec | 24.80 | 23.84 | 24.12 |
| MTP n=1 | 18.27 (0.74) | 18.74 (0.93) | 19.25 (0.93) |
| MTP n=2 | 20.51 (0.50) | 18.91 (0.68) | 17.31 (0.70) |
| MTP n=3 | 15.02 (0.35) | 16.98 (0.50) | 19.37 (0.52) |
| ngram-mod | 25.37 | 24.28 | 24.00 |
| ngram-mod + MTP n=1 | 21.41 | 22.19 | 24.31 |
→ **MTP is a net loss (−20…−30%) in this regime despite 74–93% acceptance.** With `-cmoe` the MTP layer's own
256 experts are on the CPU, so every draft costs a CPU MoE layer, and verifying 2 tokens touches ~2x the
uncached experts. No crash at n_max ≥ 2 on this build.

E3.2 — MTP layer's experts forced onto the GPU (`-ot blk\.40\.ffn_(up|down|gate)_exps=CUDA0` before `-cmoe`, +~690 MiB),
cache 600 so that VRAM stays ≈ the c1000 runs:
| config | VRAM MiB | prose (acc) | code (acc) | think (acc) |
|---|---|---|---|---|
| no spec, c600 | 3854 | 21.61 | 20.90 | 20.81 |
| MTP n=1, GPU MTP experts, c600 | 4540 | 22.45 (0.74) | 24.02 (0.93) | 23.42 (0.93) |
| MTP n=2, GPU MTP experts, c600 | 4542 | 18.37 (0.50) | 20.86 (0.68) | 20.97 (0.70) |
| (no spec, c1000, from above) | 4254 | 24.80 | 23.84 | 24.12 |
→ Moving the MTP experts to the GPU turns MTP n=1 from −25% into +4…+15% **at the same cache size**, but at equal
VRAM a bigger cache without MTP is still better (24.8/23.8/24.1 at less VRAM). **Decision: no MTP for the 6 GB
tiers** — on 4–6 GB cards VRAM is worth more as MoE cache than as an MTP head; the 2-token verify doubles the
uncached-expert traffic. (MTP n=1 with GPU experts stays an option for ≥ 8 GB cards; noted for run.sh.)

### 5.11 E2.6/E4 — KV-cache quantization quality (big box, UD-Q3_K_XL, KLD vs BF16, ctx 2048)
| K / V | f16 | q8_0 / q8_0 | q8_0 / q4_0 | q4_0 / q4_0 |
|---|---|---|---|---|
| mean KLD | 0.0412 | 0.0412 | 0.0422 | 0.0431 |
| same top-1 | 93.14% | 93.05% | 93.07% | 92.93% |
→ q8_0 KV is free at short context; q4_0 costs +0.002 KLD. Long-context retrieval (E4.3) still to check.

### 5.12 E1.3 — engram (PLE) table precision (big box, UD-Q3_K_XL)
| table | file GiB | mean KLD | same top-1 |
|---|---|---|---|
| IQ4_NL (unsloth) | 10.73 | 0.0412 | 93.14% |
| Q8_0 | ~20.5 | 0.0400 | 93.23% |
→ Q8_0 table gains 0.001 KLD for 2x the SSD reads/page cache → **keep IQ4_NL** on all tiers.

### 5.3 E2.2 — threads (mainline MMQ, UD-Q3_K_XL, all experts on CPU, pinned to physical cores)
| threads | 4 | 6 | 8 | 10 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|
| tg prose | 11.42 | 15.45 | 17.97 | 20.43 | **21.95** | 16.53 | 10.80 |
| tg code | 11.42 | 15.52 | 17.39 | 17.88 | **21.94** | 17.37 | 8.21 |
| pp 2K | 180.5 | 197.9 | 198.4 | 189.9 | 200.2 | 198.0 | 191.9 |

### 5.13 E5.3 — router look-ahead (pre-gating) study (big box; `examples/router-dump` dumps router input x_L + W_L per MoE layer; UD-Q3_K_XL, 10,240 tokens of wiki+code; `scripts/pregate.py`, `scripts/pregate_sim.py`)
Recall of layer L+d's true top-8 experts from the router input of layer L (held-out 30% of tokens; mean over 38 layer pairs):
| predictor | k=8 | k=12 | k=16 | k=24 |
|---|---|---|---|---|
| W_{L+1}·x_L (no training) | 62.6% | 73.9% | 80.0% | 86.4% |
| learned ridge map B_{L+1}·x_L (2048x256 per layer, 1 MiB f16) | **74.1%** | **85.1%** | **89.8%** | 94.1% |
| learned map, 2 layers ahead (B_{L+2}·x_L) | 68.2% | 78.9% | 84.2% | 89.7% |
| previous token's experts (what LRU exploits) | 49% | | | |
(layer 1 from layer 0 is the hardest: 23% untrained → 67% learned.)

Cache + prefetch simulation (global LRU like llama.cpp's shared slot pool, decode order, learned predictor, per token, 39 layers x 8 = 312 expert uses):
| slots (≈ MiB of Q3_K_XL experts) | demand misses, no prefetch | demand misses, prefetch k=8 | total uploads k=8 | demand k=16 | total k=16 |
|---|---|---|---|---|---|
| 400 (~600) | 161.4 | 70.0 | 242 | 47.4 | 655 |
| 650 (~1000) | 123.0 | 54.9 | 182 | 31.9 | 380 |
| 930 (~1400) | 98.7 | 45.3 | 146 | 28.8 | 327 |
| 1200 (~1800) | 83.6 | 38.6 | 122 | 25.2 | 278 |
→ At cache 1400 MiB, **~99 demand misses/token ≈ 148 MiB/token ≈ 12 ms of PCIe 3.0 x16 per token** — a third of
the ~37 ms token. A learned look-ahead with k=8 cuts the misses the GPU waits on by ~55% for +48% total link traffic
(which can overlap compute if issued on a second stream). This is the design of fork feature **F2 (look-ahead prefetch)**:
predictor matvec+top-k computed in the same split as layer L's router (no extra sync), prefetch for L+1 issued on a
second CUDA stream at layer L's slot-map callback, event-wait before L+1's lookup. Expected decode gain ≈ 10–20%.

### 5.14 Tier emulation fix (2026-12-04 18:40)
First tier-B attempt was invalid: the RAM balloon was **OOM-killed** (cgroup `oom_kill 1`) because pinned
UD-IQ2_M (`-lm none`) needs **13.9 GiB RSS** (pinned host memory shows up as shmem) > the 12.5 GiB tier-B budget.
`tier_bench.sh` now logs `oom_kills` + `balloon_alive`; `run_bench.sh` sets the server's `oom_score_adj=1000` so the
model, not the balloon, dies when a config does not fit (cannot lower the balloon's score unprivileged).

### 5.15 E1.4 — spliced 2.6–2.8 bpw quants for the 16 GB tiers (`scripts/gguf_splice.py`: tensors copied byte-exact from unsloth files)
| quant | routed experts GiB (bpw) | main GiB | mean KLD | same top-1 |
|---|---|---|---|---|
| UD-IQ2_XXS (gate/up IQ2_XXS, down IQ2_XS) | 8.67 (2.31) | 11.05 | 0.138 | 87.4% |
| **mixA** = UD-IQ2_XXS + down from UD-IQ2_M (IQ3_S) | 9.73 (2.60) | 12.11 | 0.1187 | 88.39% |
| **mixB** = UD-IQ2_XXS + gate/up from UD-IQ2_M (IQ3_XXS) | 10.55 (2.81) | 12.93 | 0.1090 | 88.77% |
| UD-IQ2_M | 11.61 (3.10) | 14.05 | 0.0775 | 90.6% |
→ KLD is ~linear in expert GiB between the two unsloth files (no free lunch from the split by role); per GiB the
IQ3_S down projections are worth the most (mixB→IQ2_M: −0.031 for +1.06 GiB). Kept as candidates if UD-IQ2_XXS fails
the task evals.

### 5.16 Tier B (6 GB VRAM / 16 GB RAM), calibrated emulation — UD quants, `-ngl 99 -fa on -c 16384 -t 6 -b 2048 -ub 2048`
Balloon = 42.5 − 12.5 − cgroup baseline (1.68 GiB: IDE server, agent, services) → 12.5 GiB for model + its page cache.
| config | decode prose / code / think (each rep) | pp 8K | RSS GiB | VRAM MiB | disk GiB read | cache hit |
|---|---|---|---|---|---|---|
| UD-IQ2_M mmap, `-cmoe`, c1400, share 0.8 | 8.8, 26.2 / 19.0, 23.3 / 21.9, 25.9 | 301 | 12.08 | 5102 | 27.7 | 70.0% |
| UD-IQ2_M mmap, `-ncmoe 36` (4 layers GPU-only), c300, share 0.8 | 19.7, 21.8 / 19.0, 21.5 / 21.2, 23.1 | 376 | 12.31 | 5226 | 14.5 | 39.3% |
| **UD-IQ2_XXS pinned (`-lm none`), `-cmoe`, c1400** | **39.3, 39.4 / 37.1, 36.7 / 36.9, 40.0** | **501** | 11.77 | 5074 | 11.5 | **81.2%** |
| UD-IQ2_XXS mmap, `-cmoe`, c1400, share 0.8 | 28.4, 32.6 / 26.7, 8.9 / 29.6, 33.8 | 438 | 11.93 | 5040 | 12.7 | 75.7% |
| UD-IQ2_M pinned, `-cmoe`, c1400 | **OOM-killed** (pinned RSS 13.9 GiB > 12.5) | | | | | |
| UD-IQ2_M mmap, `-ncmoe 38`, c800, share 0.8 | 19.1, 22.4 / 20.1, 22.3 / 21.0, 23.7 | 307 | 11.96 | 5114 | 24.8 | 60.3% |
| UD-Q2_K_XL mmap, `-cmoe`, c1400, share 0.8 | 7.6, 25.2 / 20.1, 7.8 / 20.8, 24.5 | 258 | 11.9 | 5352 | 34.1 | 68.6% |
| UD-IQ2_XXS pinned, `-ncmoe 37` (3 layers GPU-only), c600 | 32.1, 33.4 / 31.7, 32.4 / 31.6, 35.2 | 493 | 11.05 | 5034 | 11.4 | 65.6% |
(uncalibrated first attempt, 2 GiB less RAM: UD-IQ2_M mmap c1400 → pp 130, 63.6 GiB read from disk.)
→ At 16 GB the experts must stay **resident**: mmap'd experts that do not fit thrash the page cache (single reps
drop to 9 t/s, prefill re-reads all experts per ubatch from SSD). **UD-IQ2_XXS pinned is 1.7x faster than UD-IQ2_M
here** (smaller experts → 81% cache hit at 1400 MiB, pinned → full-speed PCIe uploads, nothing to page in).
→ The dynamic cache beats static GPU-only layers at equal VRAM (IQ2_XXS: c1400 37–40 t/s vs `-ncmoe 37`+c600 32–35).

### 5.17 Tier A (4 GB VRAM: 2548 MiB hog on the 6 GB card / 16 GB RAM), UD-IQ2_XXS pinned, `-cmoe -lm none -c 16384 -t 6`
| config | decode prose / code / think (each rep) | pp 8K | VRAM used by server MiB | cache hit |
|---|---|---|---|---|
| no cache, ub 1024 | 14.4, 14.4 / 14.4, 14.6 / 14.3, 14.4 | **386** | 2746 | – |
| cache 300, ub 512 | 26.8, 28.0 / 26.1, 26.2 / 25.8, 27.6 | 293 | 2928 | 44.4% |
| **cache 600, ub 256** | **31.6, 32.5 / 29.7, 29.8 / 29.5, 32.6** | 209 | 3200 | 63.0% |
→ The model runs on a GTX 1650-class 4 GB card at ~27–32 t/s decode. On 4 GB, VRAM is a direct decode↔prefill
trade (MoE cache vs compute buffer of the micro-batch); run.sh picks ub by free VRAM.

### 5.18 E5.0b/c — decode anatomy (where do the ~26–36 ms per token go?)
GPU busy fraction sampled every 100 ms during steady decode (pinned, cache 1400, no emulation):
| model | decode t/s | `utilization.gpu` | `utilization.memory` |
|---|---|---|---|
| UD-IQ2_XXS | 37.7 | 88.7% | 33.2% |
| UD-Q3_K_XL | 28.0 | 93.0% | 34.9% |
→ **Hypothesis "per-layer host sync dominates" is rejected**: the GPU is busy ~90% of the time but uses only a third
of its memory bandwidth. The decode graph has **~3,200 non-view ops per token** (5,390 nodes incl. views; big box
`llama-eval-callback`, 1 token — NB the callback evaluates node by node, so this is an upper bound: ggml-cuda fuses
e.g. the router softmax/argsort/get_rows/sum/clamp/div chain and rms_norm+mul; real kernel launches per token come
from the nvprof run): MUL_MAT 516 (13/layer: hyper-connection up/down/inject, GDN qkvz + beta/alpha,
QSA q/k/v + indexer q/k, router, 3 shared-expert + its gate), ADD 385, MUL 308, SCALE 233, RMS_NORM 214, SIGMOID 192,
CPY 183, GET_ROWS 127, MUL_MAT_ID 120, SILU 112, FILL 91, SWIGLU 80, DSV4_HC_PRE/POST 80+80, ... At ~5–7 µs per small
kernel on Turing that is ~20 ms — the "base" of the time model (§5.13 fit: base ≈ 22 ms, uploads ≈ 0.1 ms/MiB).
Consequence for the fork: the zero-sync/UVA design and the look-ahead prefetch attack only the upload share
(~5 ms/token for IQ2_XXS at 81% hit, ~15 ms for Q3_K_XL); **kernel count is the bigger lever** — nvprof per-kernel
profile queued (E5.0c) to pick fusion targets.
Same-input matmuls that could be merged (concatenated weights): GDN layers qkvz+beta_alpha (2→1), every layer
router+shexp gate/up+shexp gate (4→1–2), QSA q/k/v/idx_q/idx_k (5→1) → ~190 kernels/token (6%).

### 5.19 Phase 4 — context push on tier B (UD-IQ2_XXS pinned, `scripts/longctx.py`: wikitext doc + 3 passcodes at 10/50/90% depth; answer non-thinking; then 256 tokens generated at depth with the document cached)
VRAM accounting (6 GB card, 500 MiB display): model 1699 + compute(ub 2048) 603 (+28 MiB per 16K ctx) + KV 25 KiB/token f16
(20 main + 5 f16 indexer keys; q8_0 15.6, q4_0 10.6) + RS 63 + **~800 MiB CUDA context/slack** (cache 2400 at 16K OOMs, 2000 fits).
Cache-size point at 16K: **c2000 → 41.2 / 39.1 / 40.4 t/s decode, hit 87.5%, pp 435** (c1400: 39 / 37 / 38, 81%).
| ctx (doc tokens) | KV | cache MiB | pp avg t/s | prefill wall | needles | decode at depth t/s |
|---|---|---|---|---|---|---|
| 32K (29.2K) | f16 | 1600 | 356 | 83 s | 3/3 | 31.0 |
| 64K (58.5K) | f16 | 750 | 253 | 232 s | 3/3 | 23.2 |
| 64K (58.5K) | q8_0 | 1350 | 254 | 235 s | 3/3 | 21.3 |
| 128K | q4_0 | 900 | **OOM at runtime** (prefill start) | | | |
| 128K | q8_0 | 250 | **failed at load** (compute buffer) | | | |
| **256K (230.7K)** | q4_0 | 0 (ub 512) | 81 | **47.5 min** | **3/3** | 6.0 |
→ **Max context on a 6 GB card: 256K tokens** (q4_0 KV incl. indexer keys, no MoE cache, ub 512; VRAM 4.9 GiB of 5.6),
retrieval still perfect at 230K depth. Practical limits are time, not memory: prefill falls from ~500 t/s (8K) to
356 (32K avg), 253 (64K avg), 81 (230K avg); decode at 230K depth is 6 t/s (≈95 ms/token of attention/indexer over
230K q4_0 keys in 10 layers ≈ 41 ns per key — far below what the GPU can do → **engine target: the QSA indexer and
quantized-KV attention kernels at long context** (prefill and decode)). Recommended defaults: 32K (f16 KV, 1.6 GB
cache, 31 t/s at depth), up to 64K f16 interactively; 128K–256K only for batch/offline use.
**VRAM model corrections from these logs:** (1) the indexer key cache follows `-ctk` (q4_0: 180 MiB at 128K, not 640);
per token f16 25 KiB, q8_0 13.3 KiB, q4_0 7.0 KiB. (2) the compute buffer grows with context and **much more with a
quantized KV** (dequant temporaries): ub 2048 → 16K f16 603, 32K f16 631, 64K f16 694, **64K q8_0 886, 128K q4_0 1464**;
256K q4_0 at ub 512: 1090 MiB. (3) the CUDA pool grows further at runtime with long prompts (128K q4_0 c900 passed
reserve but OOMed at the start of prefill). → hand-written formulas are fragile: run.sh now asks llama.cpp itself
(`llama-fit-params --fit-print`, a no-alloc dry run) for model/context/compute MiB of each candidate (ub, KV type)
and gives the MoE cache what is left minus a slack of 450 MiB + 1 MiB per 1K context.
Quantized KV does not make decode faster here: 64K q8_0 c1350 decodes at 21.3 vs f16 c750 23.2 t/s at depth (the
dequant work offsets the bigger cache) — use it only when f16 does not fit.
Prefill slows with depth (QSA indexer scores every earlier token); a follow-up turn on the cached document re-processes
only ~2K tokens (server prompt cache works with the hybrid recurrent memory).

### 5.20 Phase 5 — decode anatomy with nvprof + the run.sh VRAM planner
**nvprof** (`scripts/prof.sh`, tier B, pinned, cache 1400 MiB, 16K ctx, 300 decoded tokens, per-token averages;
logs/prof_*.csv):
| | UD-IQ2_XXS | UD-Q3_K_XL |
|---|---|---|
| wall per token | 28.5 ms | 39.5 ms |
| GPU kernels (sum) | 19.0 ms in 2552 launches (avg 7.4 µs) | 19.5 ms |
| mul_mat_vec_q (all types) | 13.3 ms, 493 calls (avg 27 µs) | 13.8 ms |
| ↳ output head (1 call, Q5_K/Q6_K 248K×2048) | **1.33 ms** | **1.92 ms** |
| ↳ Q8_0 matvecs (GDN/attn/shared, ~190 calls) | 1.7 ms | 7.4 ms (Q3_K_XL keeps these at Q8_0) |
| memcpy HtoD (expert uploads on misses) | **6.55 ms**, 253 copies | **17.8 ms**, 391 copies (avg 46 µs) |
| quantize_q8_1 / mul_mat_vec_f / gated_delta_net / rms_norm | 0.90 / 0.80 / 0.47 / 0.40 ms | similar |
Findings: (1) **expert uploads are serialized with compute** (the cache copy callback syncs per layer and the upload
sits on the compute stream): kernels + HtoD ≈ wall − CPU/sync gaps. Overlapping them (2nd stream + lookahead prefetch
from the pre-gating predictor of §5.13, 74% recall@8 / 90% @16) can hide up to 6.5 ms/token on IQ2_XXS (→ ~45 t/s)
and much more on the bigger quants (Q3_K_XL: up to 17.8 ms → would close most of the gap to IQ2_XXS). This is the
#1 engine target. (2) the routed-expert matvecs themselves are small (8 experts × 768 rows); the matvec total is
~40% of what the 1660's bandwidth allows — launch-bound (2552 launches/token even with CUDA graphs).
(3) the 248K-vocab output head costs 1.3–1.9 ms/token (5–7% of decode) — a candidate for a smaller-vocab head
quant or skipping it for MTP drafts.

**run.sh VRAM planner.** `llama-fit-params --fit-print on` overestimated the compute buffer by ~1.5 GiB at ub 2048
because it reserves logits for every ubatch token (248K vocab × 2048 × 4 B = 1.9 GiB), while llama-server reserves
one output row (`n_outputs_max = 1`). **patches/02-fit-params-server-outputs.patch** makes fit-params use the server's
output limits; the estimates then match the measured buffers to ±1 MiB (16K/32K/64K f16 602/631/694; 64K q8_0 886;
128K q4_0 1463; 256K q4_0 ub 512 1089; ub 512 16K 172). Note: rebuilding fit-params rebuilt the shared
libllama-common in build-mmq, so build-mmq now also carries patch 01 (harmless: it only adds `-ot ...=CUDA_Host`).
Slack (CUDA context + runtime pool + CUDA-graph instantiation) calibrated on every run so far — headroom left after
model+context+compute+cache: worked at 881/852/839/792 (ub 2048), 963/989 (ub 512), 745 (ub 256); failed at 758
(ub 2048 16K: OOM in cudaGraphInstantiate at the first decoded token), 615 (128K q4_0 c900, at prefill start),
467 (load). → **slack = 650 + ub/8 + ctx/2048 MiB**. Plans it produces (6 GB card, 500 MiB display):
| ctx | plan | check |
|---|---|---|
| 16K | f16, ub 2048, cache 1967 | **TB_runsh_ctx16k: pp 444, decode 35.3 t/s at 15K depth, 3/3 needles, 5620 MiB used** |
| 32K | f16, ub 2048, cache 1530 | ≈ measured TB_ctx32k c1600 (31 t/s) |
| 64K | f16, ub 1024, cache 1089 | |
| 128K | q4_0, ub 1024, cache 1254 | **TB_runsh_ctx128k: 110.8K-token doc, pp 154 avg (12.0 min), 3/3 needles, decode 14.8 t/s at depth, 5596 MiB** (the old 128K q4_0 c900 ub 2048 config OOMed) |
| 256K | q4_0, ub 256, cache 427 | |
| 16K, 4 GB card (tier A) | f16, ub 512, cache 541 | ≈ measured tier A best (c300–600, ub 256–512) |

### 5.21 Phase 5 — F2 router look-ahead prefetch (patches/03-moe-cache-prefetch.patch)
**Go/no-go simulation first** (`scripts/prefetch_sim.py`, big box, CPU only): router-dump routing (10K tokens), the
Python replica of llama.cpp's ClassLRU, the real slot counts of the run.sh plans, and a timeline model with one
FIFO PCIe link (µs per expert from the measured MiB/miss and 8.4 GB/s effective HtoD) and the measured GPU time per
layer (0.55 ms). Calibration with k=0 reproduces the measured decode: IQ2_XXS c1400 27.4 ms (real 28.5), Q3_K_XL c1400
37.7 ms (real 39.5), IQ2_XXS c1967 39.5 t/s (real ~40).
| quant, cache | no prefetch | untrained W_{L+1}·x_L, best k | learned B_{L+1}·x_L, best k |
|---|---|---|---|
| UD-IQ2_XXS c1967 (2268 slots) | 39.5 t/s, 36.8 misses/tok | 42.0 (+6.4%, k=12; k=8 +6.1%) | 43.0 (+9.1%, k=12) |
| UD-IQ2_M c1907 (1642) | 34.1, 54.6 | 37.3 (+9.4%, k=8) | 38.8 (+13.8%, k=8) |
| UD-Q3_K_XL c1341 (893) | 26.2, 91.3 | 28.8 (+10.2%, k=4) | 30.0 (+14.7%, k=8) |
| UD-Q4_K_XL c1341 (673) | 20.6, 109.2 | 22.7 (+10.1%, k=4) | 23.7 (+15.2%, k=4) |
Too large a k saturates the link and loses badly (Q3_K_XL k=16: −43%) → k must be small for big experts.
Gain is moderate for the speed pick (uploads are only ~15% of its token) and larger for the quality quants.

**Engine implementation** (env-gated, default off):
- `LLAMA_MOE_CACHE_PREFETCH=k`: `build_moe_ffn` → `llama_moe_cache::build_prefetch` adds `top-k(W_{L+1}·x_L)` (I32,
  marked output) to the graph *before* layer L's slot lookup, so it is computed in the router's split — no extra
  sync: layer L's copy callback reads it with the same `get_async` + synchronize it already does for the router ids.
- After the demand uploads of layer L, the guessed experts of L+1 that are not cached get slots (ClassLRU victim
  that never evicts layer L's selected experts; a guess is not a "use": CRF kept, new keys go to class 0) and are
  uploaded on a **second CUDA backend instance (own stream)**; the next callback synchronizes that stream before it
  plans. Decode only (≤4 tokens/ubatch), one GPU, no CPU share, **pinned experts only** (async copies from pageable
  mmap memory would block the host).
- Stats in the exit log: prefetched experts, MiB, % used before eviction.
- `LLAMA_MOE_CACHE_PREFETCH_MAP=file.gguf` (stage 2): learned ridge maps B_{L+1} (38 layers, F16, 38 MiB,
  `scripts/pregate_export.py` from the router dump) loaded into the cache device buffer (taken from the cache budget,
  so run.sh's VRAM plan stays valid) and used instead of W_{L+1}. Build: `build-f2/` (both stages, env-gated).

**F2 measured** (tier B IQ2_XXS c1967 / tier C Q3_K_XL c1341, `bench.py` 3 classes × 2 reps × 512 tokens, t6; base =
unpatched build-mmq; logs/batch_f2*.out):
| config | IQ2_XXS prose / code / think | hit rate | Q3_K_XL prose / code / think | hit rate |
|---|---|---|---|---|
| base (no patch) | 41.52 / 38.93 / 40.24 | 87.2% | 27.41 / 25.21 / 26.55 | 68.1% |
| patch, prefetch off | 41.25 / 38.86 / 40.09 | 87.2% | | |
| k=4, in callback | 40.22 / 37.78 / 38.96 | 89.3% | 28.71 / 26.37 / 27.20 (+3.7%) | 74.7% |
| k=8, in callback | 40.94 / 39.14 / 40.33 | 91.6% | 27.45 / 24.45 / 24.86 | 79.6% |
| k=12, in callback | 40.50 / 37.67 / 38.83 | 92.8% | | |
| **k=4, worker thread (final)** | | | **29.28 / 26.66 / 27.52 (+5.4%)** | 74.7% |
| k=8, worker thread | 41.58 / 39.58 / 40.30 (+0.6%) | 91.6% | 27.38 / 24.30 / 25.57 | 79.6% |
| k=12, worker thread | 41.31 / 38.55 / 39.63 | 92.8% | | |
| learned map k=8/12 (worker) | 41.59 / 35.67 / 37.60 (k=12) | 92.3% | 29.34 / 20.64 / 21.98 | 78.6% |
| k=4/8 + F16 router copies + bitonic argsort | 40.42 / 38.34 / 39.62 (k=8) | 91.4% | 27.61 / 25.73 / 26.71 (k=4) | 74.1% |
- **Correctness:** greedy (temp 0) texts of 3 prompts × 384 tokens are byte-identical with the prefetch off/on
  (in-callback, threaded and F16 variants; `scripts/textdump.py`, results/text_*.json).
- The cache behaves exactly as simulated (IQ2_XXS k=8: 69.0K prefetched vs 69.1K simulated, demand misses −35%,
  40% of the prefetched experts used), but **the wall-clock gain is far below the simulation** for IQ2_XXS (≈0 vs +6%)
  and about half of it for Q3_K_XL (+5.4% vs +10% at k=4). k=8 on Q3_K_XL already saturates the link (worse than
  base), as the simulation predicted for k≥12. Moving the plan + `cudaMemcpyAsync` calls off the critical path into a
  worker thread gave +1.5 pp; a cheaper guess (F16 router, bitonic argsort) gave nothing and its 39 MiB of cache cost
  Q3_K_XL 2 pp. Remaining gap to the model: not identified (candidates: the guess kernels, DMA/compute interference,
  CUDA driver lock contention between the worker's copies and the main thread's graph launches) — needs an nsys
  timeline.
- **Learned maps generalize badly**: on chat/thinking prompts they prefetch more and are used less (31–34% vs
  37–40% untrained) and cost Q3_K_XL code/think −20%. 524K parameters per layer fit on 10K wiki+code tokens
  over-fit; the simulation tested on held-out tokens of the *same* text. Would need router dumps of diverse
  chat-formatted generations and stronger regularization. Kept as an experimental option, not used.
- **Shipped:** engine/bin = mainline 7a7142b + patches 00–03, threaded F2 with the untrained guess; run.sh sets
  `LLAMA_MOE_CACHE_PREFETCH=4` for pinned quants other than UD-IQ2_XXS (off for UD-IQ2_XXS, where it is neutral).

### 5.22 Tiers C (6 GB / 24 GB) and D (6 GB / 32 GB) — pinned experts, 16K ctx, ub 2048, caches from run.sh's planner, unpatched engine (no prefetch)
| tier | quant | cache MiB | decode prose / code / think | pp 8K | hit rate | RSS GiB | MMLU-Pro / MATH-L5 (§5.9) |
|---|---|---|---|---|---|---|---|
| B | UD-IQ2_XXS (ref., §5.21 base) | 1967 | 41.52 / 38.93 / 40.24 | 444 | 87.2% | 11.4 | 77.1 / 81.3 |
| B | mixA | 1967 | 38.28 / 35.63 / 36.41 | 466 | 84.6% | 12.27 | 75.1 / 83.6 |
| B | mixB | 1967 | **OOM-killed** (pinned 10.55 GiB of experts > 16 GB tier) | | | | |
| C | **UD-IQ2_M** | 1907 | **34.42 / 32.44 / 33.62** | **476** | 80.9% | 14.75 | 77.7 / 88.1 |
| C | UD-Q2_K_XL | 1656 | 32.22 / 30.71 / 31.09 | 464 | 77.0% | 15.48 | 79.3 / 88.1 |
| C | UD-IQ3_XXS | 1516 | 29.94 / 27.35 / 29.12 | 456 | 72.9% | 16.34 | 78.4 / 85.8 |
| C | UD-Q3_K_XL | 1341 | 27.47 / 25.12 / 26.58 | 448 | 68.1% | 18.15 | 79.1 / 86.6 |
| C | UD-IQ4_XS | 1650 | 28.01 / 26.20 / 28.07 | 436 | 70.4% | 19.44 | 79.4 / 82.1 |
| D | UD-Q4_K_XL | 1341 | 21.52 / 20.03 / 20.94 | 415 | 60.4% | 23.05 | 79.4 / 84.3 |
| D | **UD-IQ2_M** (2026-12-05, prefetch 4) | 1907 | **36.00 / 33.53 / 33.70** | 464 | 84.5% | 14.71 | 77.7 / 88.1 |
→ Decode speed falls monotonically with routed-expert GiB (hit rate 81% → 60%), prefill barely moves (415–476: the
large-batch path streams the experts anyway). Since the task evals cannot separate UD-IQ2_M … UD-Q4_K_XL from BF16,
**UD-IQ2_M is the pick for 24 and 32 GB** (fastest quant at BF16-level task quality; +17% decode vs UD-Q3_K_XL,
+60% vs UD-Q4_K_XL); UD-Q2_K_XL (−7%) for the best KLD/MMLU-Pro of the class (`run.sh --quality quality`).
Bigger quants only make sense for users who value KLD over speed — RAM beyond ~20 GB buys page cache for the engram
table, not speed. Pinned RSS = routed experts + 3.1 GiB for every quant.

### 5.23 E2.7b — ub 4096 under the cache regime ("prefill first"), 16K ctx, pinned, t6
| tier | quant | cache MiB | ub | decode prose / code / think | pp 8K |
|---|---|---|---|---|---|
| B | UD-IQ2_XXS | 1967 | 2048 | 41.52 / 38.93 / 40.24 | 444 |
| B | UD-IQ2_XXS | 1000 | 4096 | 36.61 / 34.31 / 35.81 (−11%) | **533 (+20%)** |
| C | UD-Q3_K_XL | 1341 | 2048 | 27.47 / 25.12 / 26.58 | 448 |
| C | UD-Q3_K_XL | 450 | 4096 | 20.12 / 19.31 / 19.68 (−27%) | 500 (+12%) |
→ ub 4096 needs ~900 MiB more compute buffer, which comes out of the MoE cache. It trades decode for prefill at
roughly 1:1 (IQ2_XXS) to 2:1 (Q3_K_XL). It's not the default; `run.sh --prefill-first` selects it when ≥ 5 GB VRAM is free
(for RAG/long-document workloads where prefill dominates).

### 5.24 E2.15 — partial pinning on tier B (UD-IQ2_M: experts of layers 0..N-1 pinned, rest mmap'd + CPU share 0.8)
**v1 (batch_partpin.sh) is INVALID — nothing was pinned.** `-ot blk\.(…)\.ffn_*_exps=CUDA_Host` was parsed, but
`llama_model_loader::create_tensor` replaces any host buffer type with plain CPU when mmap is on ("avoid using a host
buffer when using mmap"), so all experts ended up `CPU_Mapped`. The v1 rows are therefore 4 repeats of the same
mmap + share-0.8 config, and they show how unstable mmap is on 16 GB:
| tag (v1) | decode prose / code / think | per-rep spread | pp 8K | disk read GiB |
|---|---|---|---|---|
| pin24 (really mmap) | 30.80 / 27.33 / 29.76 | 25–32.5 | 322 | 28.0 |
| pin28 (really mmap) | 23.70 / 23.44 / 25.80 | 22–27.9 | 300 | 18.1 |
| pin32 (really mmap) | 22.54 / 11.27 / 26.41 | 9.4–28.3 | 300 | 19.0 |
| mmap (control) | 10.76 / 24.96 / 29.45 | 7.9–31.7 | 289 | 16.7 |
Fix (patch 01 v2): an explicit `-ot …=<host buft>` now survives under mmap (`buft_overridden` flag in
llama-model-loader.cpp). The data is memcpy'd from the mapping into the pinned buffer at load. Rerun: batch_partpin2.sh.

**v2 (batch_partpin2.sh, fixed loader; verified: `CUDA_Host model buffer size = 6992 MiB` for pin24):**
| tag (v2) | pinned GiB | decode prose / code / think | mean | per-rep spread | pp 8K | disk read GiB |
|---|---|---|---|---|---|---|
| pin24, share 0.8 | 6.8 | 30.48 / 16.61 / 25.09 | 24.1 | 9.2–31.4 | 319 | 33.1 |
| pin28, share 0.8 | 8.0 | 19.77 / 15.67 / 14.56 | 16.7 | 6.1–30.2 | 260 | 38.5 |
| pin32, share 0.8 | 9.1 | 26.39 / 23.65 / 22.01 | 24.0 | 21.6–28.1 | 281 | 44.0 |
| pin28, share 0 | 8.0 | 33.48 / 26.94 / 25.14 | 28.5 | 25.1–34.4 | 271 | 41.6 |
| ref: UD-IQ2_XXS fully pinned (§5.16) | 8.7 | 41.52 / 38.93 / 40.24 | 40.2 | tight | 444 | ~11 |
→ **Negative result.** On 16 GB, pinning part of UD-IQ2_M shrinks the page cache that the rest of the mmap'd experts
need. Every variant re-reads 33–44 GiB from the SSD per run (UD-IQ2_XXS pinned: 11 GiB = the one-time load). The best
variant is ~30% slower than UD-IQ2_XXS pinned and less stable. **The 16 GB pick stays UD-IQ2_XXS fully pinned.**
The loader fix stays in patch 01: it makes `-ot …=CUDA_Host` do what it says.

### 5.25 F2 prefetch on the tier C/D pick (UD-IQ2_M pinned, cache 1907, 16K, ub 2048, engine/bin = patches 00–03)
| k | decode prose / code / think | mean | pp 8K | demand hit rate | demand MiB | prefetch MiB (used before eviction) |
|---|---|---|---|---|---|---|
| 0 | 34.70 / 32.41 / 33.09 | 33.40 | 472 | 80.9% | 243K | – |
| 4 | 34.81 / 33.23 / 33.86 | 33.97 (+1.7%) | 467 | 84.5% | 198K | 112K (51%) |
| 8 | 36.23 / 32.66 / 33.58 | 34.16 (+2.3%) | 473 | 87.8% | 155K | 314K (39%) |
→ k=0 reproduces §5.22 (34.42/32.44/33.62). Prefetch moves 19–36% of the demand uploads off the critical path, but
total PCIe traffic grows 1.3–1.9x, so the gain is +2% (≈ noise). Same picture as UD-IQ2_XXS. Only UD-Q3_K_XL (+5.4%,
68% hit rate, more misses to hide) clearly profits. run.sh keeps k=4 for pinned quants > UD-IQ2_XXS: within noise here
(one run per k), +5% on UD-Q3_K_XL, output identical.

### 5.26 Final run.sh validation (engine/bin, exactly what run.sh plans, under tier emulation; `scripts/runsh_test.sh`)
| tier | ctx / prompt tokens | run.sh plan | prefill | needles | decode at depth | VRAM MiB (incl. hog) | RSS GiB |
|---|---|---|---|---|---|---|---|
| A (4 GB / 16 GB) | 16K / 14,965 | UD-IQ2_XXS, ub 512, cache 541 | 277 | 3/3 | 28.0 | 5714 | 10.4 |
| B (6 GB / 16 GB) | 16K / 14,965 (earlier) | UD-IQ2_XXS, ub 2048, cache 1967 | 444 | 3/3 | 35.3 | 5620 | – |
| B `--prefill-first` | 16K / 14,965 | UD-IQ2_XXS, ub 4096, cache 1109 | **477–482 (+8%)** | 3/3* | 31.5 | 5502 | 10.6 |
| B | 32K / 28,243 | UD-IQ2_XXS, ub 2048, cache 1530 | 362 | 3/3 | 30.8 | 5608 | 11.0 |
| C (6 GB / 24 GB) | 32K / 28,243 | UD-IQ2_M, ub 2048, cache 1499, prefetch 4 | 350 | 3/3 | 28.0 | 5620 | 13.9 |
| B | 128K / 110.8K (earlier) | UD-IQ2_XXS, q4_0 KV, ub 1024, cache 1254 | 154 | 3/3 | 14.8 | 5596 | – |
\* The first run scored 2/3: the verbose answer format ("**Red door:** 960791 … **Blu") ran into the 48-token answer
budget. Rerun with a 96-token budget (scripts/longctx.py now uses 96 for every run): 3/3, prefill 482.
→ No OOM in any planned config. `--prefill-first` gains less on a real 15K prompt (+7%) than on the 8K bench (+20%),
probably because attention cost grows with depth while the expert-streaming share that ub 4096 amortizes does not
(untested).

- 2026-12-05 00:40 — engine/bin/libllama.so replaced by the local rebuild with patch 01 v2 (loader fix) + 02 + 03
  (RUNPATH `$ORIGIN` via patchelf). Identity check: greedy output of the 3 bench prompts with prefetch k=8 is byte-identical
  to the pre-F2 baseline (results/text_TB_engid_pf8.json == text_TB_f2id_off.json), 40.4 t/s.
  All 4 patches `git apply` cleanly on a pristine 7a7142b checkout and reproduce the working tree byte for byte.
  build-p01 (stale staging copy) deleted.

### 5.27 E5.4 probe — fewer routed experts per token (`--override-kv qwen4exp.expert_used_count=int:K`), UD-IQ2_XXS, tier B, cache 1967
Quality = KLD against the **same quant at top-8** (the BF16 logits left with the rented box), 12 × 1024 tokens of
data/prefill.txt. The override was verified: `print_info: n_expert_used = 7 / 6`, and the cache accesses per run fell to
972K / 833K from ~1.11M.
| top-k | decode prose / code / think | mean | pp 8K | KLD vs top-8 | same top-1 | PPL ratio |
|---|---|---|---|---|---|---|
| 8 (§5.16) | 41.52 / 38.93 / 40.24 | 40.23 | 444 | – | – | – |
| 7 | 42.29 / 40.27 / 42.25 | 41.60 (+3.4%, within run-to-run noise: baseline from an earlier session) | 500 | 0.031 | 92.4% | 1.021 |
| 6 | 46.55 / 44.80 / 46.08 | 45.81 (+13.9%) | 525 | 0.072 | 88.3% | 1.056 |
→ **Not a default.** Per unit of KLD it seems to buy less speed than a smaller quant. Roughly (different corpus and
reference than §5.1): top-6 adds about as much KLD as the UD-IQ2_M→BF16 gap (0.078) for +14%, while UD-IQ2_M→UD-IQ2_XXS
adds 0.06 for +20%. It's an opt-in "turbo" knob only (`./run.sh -- --override-kv
qwen4exp.expert_used_count=int:6`). An *adaptive* top-k (drop experts only when the router mass is concentrated) would
need a graph change and task evals to justify it. Not built.

## 6. Phase 5 idea status (final)
| idea | status | where |
|---|---|---|
| E5.1 usage-aware static expert pinning | superseded: ClassLRU's frequency classes do this dynamically; static GPU layers (`-ncmoe`) were −15% vs the cache; Belady bound shows policy headroom ≤ 35% | §5.4, §5.13 |
| E5.2 hot/cold mixed-precision experts | **quantified, not implemented**: router dump + cache simulation; usage is very skewed (top 12.5% of experts = 55% of routed weight). IQ2_XXS + hottest 12.5% at IQ4_XS = 9.6 GiB (fits 16 GB pinned) with a KLD proxy near UD-IQ2_M, at UD-IQ2_M's PCIe traffic; cold downgrades buy nothing. Needs a two-tensor MoE path + typed cache slots (multi-day) | §5.32 |
| E5.3 router look-ahead prefetch | **done**, patch 03: +5.4% UD-Q3_K_XL, +2% UD-IQ2_M, 0 UD-IQ2_XXS; learned maps over-fit | §5.21, §5.25 |
| E5.4 adaptive expert reduction | static top-7/6 probed: +3.4% / +14%, KLD 0.031 / 0.072; opt-in only; adaptive variant not built | §5.27 |
| E5.5 engram prefetch / madvise / row cache | **measured + tried**: upstream already does `MADV_RANDOM` + per-ubatch `madvise(WILLNEED)`; decode reads 54 KiB/token, cold = warm; prefill cold costs 2.3–3.4% on NVMe; a whole-batch look-ahead prefetch (patch 06) gained 0.1% and was reverted | §5.29, §5.30, §5.33 |
| E5.6 CPU hot path | partly: thread count/pinning (§5.3), CPU share of misses (§5.7, §5.24); with pinned experts and the GPU cache, decode is GPU/PCIe-bound, so CPU kernels were not tuned | §5.3, §5.7 |
| E5.7 adaptive MTP / MTP + n-gram | **not run**: plain MTP is −20–30% on 4–6 GB (draft/verify touch uncached experts), n-gram ±2%; adaptive depth cannot fix a negative base | §5.10 |
| E5.8 large-batch expert streaming | done as ub tuning + FORCE_MMQ (+46% prefill) + `--prefill-first` | §5.5, §5.23 |
| kernel fusion (2552 launches/token, §5.20) | analyzed against upstream: shexp gate/up+SwiGLU and rms_norm+mul are already fused; the only same-type merge left (attention q/k/v) is ≤ 1% → **not implemented** (would need a GGUF change) | §5.20, §5.29 |
| **new: QSA gather attention (patch 04)** | **done**: decode no longer O(context): 128K 14.8 → 31.2 t/s, 256K 6 → 24.6–26.6 t/s; 256K prefill 81 → 249 t/s (run.sh plan after §5.35: ub 1024); compute buffer at 512K 2.0 → 0.6 GB | §5.31, §5.34 |
| **new: -nkvo keeps recurrent state + indexer on the GPU (patch 05)** | **done**: KV in RAM decode 5.8 → 18.4 t/s at 64K; enables 512K/1M on 6 GB + 32 GB | §5.31 |

### Phase 0–4 plan items not logged under their own ID
| idea | status | where |
|---|---|---|
| E0.2 tier-emulation tools | done (balloon, VRAM hog, tier_bench.sh, bench.py; emulation fix) | §5.14 |
| E0.4 component sizes | done | §2.1 |
| E1.1 quant candidates | done (8 UD quants + 2 splices: KLD, task evals, tier speed) | §5.1, §5.9, §5.15, §5.16, §5.22 |
| E2.3 load modes | mmap vs none done (pinned wins); **dio / THP / engram lazy-off not run** (pinned + lazy engram already removed the paging problem) | §5.7, §5.16, §5.24 |
| E2.4 tensor placement (head/token_embd/shared experts) | **not run separately**: everything except routed experts and engram is on the GPU with `-ngl 99` and fits on 4–6 GB | – |
| E2.5 CPU repack | **N/A**: ggml has no CPU repack for the IQ2 types, and the plans compute no expert on the CPU (CPU share 0; share 0.3 is fragile, §5.28) | §5.28 |
| E2.8 pinned vs mmap | done | §5.7, §5.16 |
| E2.9 build variants | done (FORCE_MMQ +46% prefill; ik_llama.cpp) | §5.2, §5.6 |
| E2.10 KV types / long prompts | done | §5.11, §5.19 |
| E2.11 prompt caching | `cache_prompt` reuse measured (only new tokens processed, `reprocessed_n`); **slot save/restore and `--cache-ram` not run** | §5.19 |
| E2.12 quant type vs prefill | done (415–476 t/s across quants) | §5.22 |
| E2.13 ub vs MoE-cache trade-off | done (planner + `--prefill-first`) | §5.20, §5.23 |
| E3.1 / E3.3 MTP depth, n-gram (+MTP) | done: all negative or ±2% | §5.10 |
| E3.4 greedy vs sampling acceptance | done: temp 0.7 acceptance 0.69–0.90 ≈ greedy; MTP still −19% | §5.28 |
| E4.1 max context | done: **usable maximum 256K on 6 GB** (249 t/s prefill / 24.6 t/s decode, tier B; 237 / 21.9 tier C) and **64K on 4 GB** (220 / 22.1), picked by `./run.sh --ctx max`; 512K and 1M fit with the KV in RAM (32 GB) but are not practical (59 min / 16 t/s; 1M ≈ 4 h fill, stopped) | §5.19, §5.30, §5.31, §5.34, §5.35 |
| E4.2 speed vs depth | done; patch 04 removed most of the depth slowdown (decode at 128K 14.8 → 31.2 t/s) | §5.19, §5.31, §5.34 |

### 5.28 Closing plan gaps (2026-12-05): tier D, E3.4, tier A CPU share, GTX 1650 compute emulation
**Tier D (32 GB) measured on its own:** UD-IQ2_M, cache 1907, prefetch 4: 36.00 / 33.53 / 33.70, pp 464, RSS 14.7 GiB,
which matches tier C (§5.25). Extra RAM does not add speed.

**E3.4 MTP acceptance with sampling** (tier B, UD-IQ2_XXS, cache 1200 so the MTP draft context fits; at 1700 MTP OOMs):
| config | prose / code / think t/s | acceptance prose / code / think |
|---|---|---|
| no spec, temp 0.7 | 37.22 / 35.17 / 35.61 | – |
| MTP n=1, greedy | 26.35 / 22.79 / 30.54 | 0.71 / 0.89 / 0.92 |
| MTP n=1, temp 0.7 | 21.90 / 31.62 / 33.72 | 0.69 / 0.90 / 0.88 |
→ Sampling does not hurt acceptance (same within noise), but MTP stays a net loss (−19% mean at temp 0.7), and it costs
~500 MiB of MoE cache. Closed: MTP off on every tier.

**Tier A CPU share of the misses** (run.sh plan: UD-IQ2_XXS, cache 541, ub 512; misses computed by the CPU from pinned RAM):
| share | run 1 mean (prose/code/think) | run 2 mean |
|---|---|---|
| 0 | 30.46 (31.28/29.50/30.61) | 30.24 |
| 0.3 | 32.39 (+6%) | 26.03 (code/think reps 23→30, 16→21 t/s: identical cache stats, so CPU contention) |
| 0.6 | 30.83 | – |
→ +6% when the CPU is idle, −14% when it is not: too fragile to be a default. Opt-in: `./run.sh -- --moe-cache-cpu-share 0.3`.
CPU repack (E2.5) does not apply: ggml has no CPU repack for the IQ2 types, and the plans compute no expert on the CPU.

**GTX 1650 compute emulation** (`scripts/mps_sm.sh 64`: CUDA MPS `ACTIVE_THREAD_PERCENTAGE=64` = 14 of the 1660 SUPER's 22 SMs,
which is a GTX 1650; tier A memory emulation as above):
| | decode prose / code / think | mean | pp 8K |
|---|---|---|---|
| 22 SMs (1660 SUPER, 4 GB emulation) | 31.28 / 29.50 / 30.61 | 30.46 | 295 |
| **14 SMs (GTX 1650 compute)** | **25.09 / 24.26 / 24.99** | **24.78 (−19%)** | **224 (−24%)** |
| 14 SMs + CPU share 0.3 | 26.20 / 25.84 / 26.07 | 26.04 | 220 |
Not emulated: memory bandwidth (1650 GDDR5 128 GB/s, GDDR6 192 GB/s, vs 336). Decode mat-vecs read ~1.8 GB per token
(§5.20: 13.3 ms at ~40% of 336 GB/s). At 128 GB/s that needs ≥ 14 ms, about what the 14-SM kernels already take, so the
bandwidth floor adds little. **Projection for a real GTX 1650: ~20–25 t/s decode, ~200–220 t/s prefill (UD-IQ2_XXS, 16 GB).**
It still needs validation on real hardware (see §5.36).

### 5.29 E5.5 engram (PLE) disk traffic + kernel-fusion check
**How Qwen4 reads the 10.7 GB engram table** (src/models/qwen4exp.cpp): one PLE layer (`ple.layers = [1]`), 3-gram hashing,
8 heads per n-gram = 16 rows per token. In `set_input` the row ids are hashed, and `llama_prefetch_rows` issues
`madvise(WILLNEED)` for all of them (upstream already does this). The table range is `MADV_RANDOM` (no read-ahead), so
each missing row costs one 4 KiB read, and the reads of a ubatch go out in parallel before the graph runs.
**Measured decode traffic** (tier B, UD-IQ2_XXS, cache 1967, `scripts/engram_io.py`, 3 prompts × 256 tokens):
| page cache | decode t/s | disk read per token | major faults per token |
|---|---|---|---|
| as left by the 16 GB tier | 39.07 | 54.3 KiB (~13.6 × 4 KiB) | 0 |
| engram evicted first (`posix_fadvise DONTNEED`) | 38.87 | 54.4 KiB | 0 |
→ On a 16 GB machine almost every row comes from the SSD (the page cache is too small to keep hot rows). That's
~14 parallel 4 KiB reads per token = 2.2 MB/s at 40 t/s, trivial bandwidth even for SATA. Latency: one parallel batch of
~14 reads per token, ~0.1 ms on NVMe and ~0.3–0.5 ms on a SATA SSD (QD≈14, 40–90K IOPS): ≤ 2% of a 25 ms token.
→ **SATA does not matter for decode.** For prefill, the ~16 rows × 2048 tokens of a ubatch (~27K reads) are issued just
before that ubatch computes. Projection: +1–2% on NVMe, up to +15% prefill time on a DRAM-less SATA SSD (~37K IOPS).
The fix would be prefetching ubatch N+1's rows while N computes (the prompt is known in advance). Prefill read
counts are measured in §5.30. SATA itself could not be emulated: the cgroup io.max is read-only in this container.

**Kernel fusion** (2552 launches/token, §5.20): upstream ggml-cuda already fuses the shared expert's gate/up mat-vecs
with SwiGLU (fusion.cu) and rms_norm+mul(+rope). The remaining same-input/same-type merge is attention q/k/v (Q6_K,
10 attention layers): ≤ 40 launches (q8_1 input quantization included), ≈ 0.2 ms of ~25 ms ≈ 1%. GDN qkvz (Q4_K) vs
beta/alpha (Q8_0) and indexer q/k (BF16) differ in type and cannot merge without re-quantizing. **Not implemented: ≤ 1%,
and it would need a GGUF format change.**

### 5.30 E4.1 512K context on 6 GB / 32 GB (KV in RAM) + E5.5b engram reads during prefill
**512K** (tier D emulation: 6 GB card with 500 MiB display reserve, 32 GB RAM; UD-IQ2_M pinned, `-c 524288 -nkvo -ctk q4_0
-ctv q4_0 -ub 256 --moe-cache-mib 500`, mask path = the engine before patch 04):
| doc tokens | prefill avg | prefill wall | needles | decode at depth | VRAM | RSS |
|---|---|---|---|---|---|---|
| 444,457 | 37.6 t/s (113 t/s at 25K → 22 t/s at 430K) | 3 h 17 min | **3/3** | **1.11 t/s** | 5.0 GiB | 23.0 GiB |
KV buffers in RAM: 2880 MiB attention + 720 MiB indexer keys (q4_0); CUDA compute buffer 2001 MiB at ub 256. The
document repeats its ~300K-token source text past that point, so retrieval is from a partly repeated text (the 3 passcodes
are unique). → **512K works on 6 GB + 32 GB with KV in RAM and retrieval stays perfect, but at this depth the engine is
O(context) per token**: decode = dense flash attention over all 444K cells under an n_kv-wide mask, computed by the CPU
because the KV lives there (the CUDA sparse path exists only in the MMA kernel for F16 K/V; quantized K and the CPU
backend run dense). That is fixed by patch 04 (§5.31).
**1M:** `llama-fit-params` at 1M with KV in RAM: CUDA0 model 1758 + compute 2962 MiB at ub 64 (2943 at ub 32), and
KV ≈ 7.0 GiB in RAM. It fits only on a headless 6 GB card (~280 MiB margin), with no MoE cache. run.sh now tries ub 256 → 128 → 64
for the `-nkvo` fallback. 1M with the final engine (patches 04/05) loads and runs, but the fill was stopped at 46%: see §5.34.

**E5.5b engram reads during prefill** (`scripts/engram_io.py --prefill 7000`, two ~7K-token documents, UD-IQ2_XXS, cache 1967):
| run | prefill t/s | 4 KiB reads per prompt token |
|---|---|---|
| no emulation, engram evicted first | 499.6 | 10.3 (48 / 36 KiB per token) |
| no emulation, warm page cache | 517.2 | 0.01 |
| tier B (16 GB), engram evicted first | 499.6 | 10.3 |
→ Cold engram rows cost **3.4% of prefill on this NVMe** (≈21K random 4 KiB reads per 2048-token ubatch, issued with
`madvise(WILLNEED)` just before the ubatch computes). Projection for a DRAM-less SATA SSD (~40K IOPS at QD32): ~0.5 s per
ubatch vs ~4 s compute → up to ~12%. Fix idea (not implemented): prefetch the rows of ubatch N+1 while N computes.
Worth ≤ 3.4% on NVMe, and decode is unaffected (§5.29).

### 5.31 Engine patches 04 (QSA gather attention) + 05 (-nkvo keeps the recurrent state and indexer on the GPU)
**Diagnosis.** Qwen4's QSA layers pick the top-512 blocks of 4 cells (+ the 3-cell tail) = 2051 cells per token, but
upstream builds an n_kv-wide additive mask and runs flash attention over the whole cache. CUDA has a "sparse" FA path
(mask compaction), but only in the MMA kernel; with a quantized KV (q8_0/q4_0, the long-context configs) a single query
always takes the dense vec kernel (fattn.cu kernel selection), and the CPU backend (KV in RAM) is dense too. So decode
is O(context) per token (§5.19: 6 t/s at 230K; §5.30: 1.1 t/s at 444K). Even with F16 KV, where the sparse path can
apply, gather measured +12–26% decode (table below).
**Patch 04** (`src/models/qwen4exp.cpp`): when the cache is deep enough, the selected cells are gathered
(`ggml_get_rows` on the K/V cache, any KV type, any backend; dead slots → cell 0 with a −inf mask; padded to 2304 =
the FA KV stride). Then flash attention runs over those cells only, with the tokens of a group of G=16 in the stream
dim (each token its own K/V set). Policy (env-overridable): decode ubatches (≤ 8 tokens) gather from n_kv ≥ 4096
(`LLAMA_QSA_GATHER_MIN_KV`), prefill ubatches from n_kv ≥ 32768 (`LLAMA_QSA_GATHER_PREFILL_KV`, the measured crossover),
`LLAMA_QSA_GATHER=0` turns it off. Single KV stream only (unified cache or one sequence), else the mask path.
**Patch 05** (`llama-memory-hybrid*.cpp`, `llama-context.cpp`): `-nkvo` used to move the delta-net recurrent state and
the indexer key cache to RAM together with the attention KV (decode graph 336 splits instead of 42). `LLAMA_NKVO_KEEP_GPU`
(default `rs,idx`; `none` = upstream behavior) keeps them on the GPU. With the KV in RAM, the decode gather is pinned to the CPU
(tensors named `qsa_gather*`): op offload had moved it to the GPU, which copied the whole K/V cache over PCIe every token.

**A/B, tier X (no memory emulation, 6 GB card), UD-IQ2_XXS, `scripts/longctx.py` (needles 3/3 with the same answer string in every run):**
| config | doc tokens | prefill avg t/s | decode at depth t/s |
|---|---|---|---|
| GPU f16 KV, 32K, cache 1200: mask | 31.8K | 349 | 28.6 |
| same, gather everywhere | 31.8K | 247 | 32.1 (+12%) |
| GPU f16 KV, 64K, cache 750: mask | 61.8K | 247 | 22.8 |
| same, gather decode only | 61.8K | 249 | 28.3 (+24%) |
| same, gather everywhere | 61.8K | 247 | 28.8 (+26%) |
| KV in RAM (q4_0), 64K, cache 1100–1200, ub 256: mask, all in RAM | 61.8K | 124 | 5.8 |
| gather, all in RAM | 61.8K | 130 | 5.2 |
| gather, recurrent state on the GPU | 61.8K | 148 | 7.0 |
| gather, recurrent state + indexer on the GPU | 61.8K | 161 | 7.3 |
| mask, recurrent state on the GPU | 61.8K | 134 | 4.2 |
| **gather pinned to the CPU, state + indexer on the GPU (final)** | 61.8K | **160** | **18.4 (3.2×)** |
| gather pinned to the CPU, state only on the GPU | 61.8K | 154 | 5.4 |
Prefill per ubatch (GPU f16, ub 2048): the mask path falls with depth (551 t/s at 4K, 255 at 30K, 156 at 62K), while
gather stays flat (250 → 243): hence gather prefill only from 32K. With the KV in RAM the indexer key cache must be on
the GPU (~1.4 KiB/token at q4_0: ~722 MiB at 512K, 785 MiB together with the recurrent state), otherwise the indexer drags it over PCIe every token.
**Compute buffer** (llama-fit-params, UD-IQ2_M, KV in RAM, q4_0): 512K ub 256: 2001 → 604 MiB; 1M ub 256: 1217 MiB
(was ~2.9 GB at ub 64). The n_kv-wide mask temporaries are gone, which is what makes 1M fit on a 6 GB card
(run.sh at the time: 512K → MoE cache 1559 MiB, ub 256; 1M → cache 252 MiB, ub 128 with 500 MiB display reserve, 470 MiB headless).
**256K rerun** (tier B, UD-IQ2_XXS, the exact §5.19 config: q4_0 KV on the GPU, ub 512, no MoE cache):
| engine | doc tokens | prefill avg | prefill wall | needles | decode at depth |
|---|---|---|---|---|---|
| before (§5.19) | 230.7K | 81 t/s | 47.5 min | 3/3 | 6.0 t/s |
| **patches 04+05** | 241.4K | **202.6 t/s (2.5×)** | **19.9 min** | 3/3 | **13.05 t/s (2.2×)** |
Prefill per ubatch stays ~200–220 t/s through 240K (the old run: 120 at 68K, 73 at 133K, 53 at 199K). No graph
reallocation changed size during the run (`graph reallocs … 0 (changed size)`), so the planner reserves the right
buffer although the shallow part of the fill runs the mask graph. Decode here still has no MoE cache (this config was
sized before the compute buffer shrank); the run.sh plans below get one.
**Shallow depth** (does the default hurt the common case?), tier B run.sh 32K plan (f16, ub 2048, cache 1511) and
tier A run.sh 32K plan (q4_0, ub 512, cache 638, 2548 MiB hog):
| config | depth | decode mask | decode gather | prefill |
|---|---|---|---|---|
| tier B f16 | 7.6K | 34.81 | 34.17 (−1.8%, noise level) | 480 / 488 |
| tier B f16 | 16.4K | 33.82 | 34.14 (+0.9%) | 436 / 437 |
| tier A q4_0 | 16.4K | 27.39 | **29.58 (+8%)** | 271 / 271 |
→ neutral for f16, a gain for quantized KV: the 4096-cell decode threshold stays.
**Greedy text:** needle answers are identical in every pair; the 256-token essays diverge after word 64 (8K f16), word 6
(16K f16) and word 53 (16K q4_0), into different but equally fluent paraphrases ("share a common thread" / "share an
underlying thread"). Gather changes the summation order of the softmax over the same cells, so near-ties in greedy
decoding can flip. The logit-level check is the KLD below.

### 5.32 E5.2 hot/cold mixed-precision experts — quantified (router dump + cache simulation), not implemented
`llama-router-dump` (patch 00) on UD-IQ2_XXS, 10,240 tokens of wikitext (5 chunks × 2048), all 39 MoE layers with
router input; `scripts/e52_sim.py`: expert usage profiled on the first 70% of tokens, everything measured on the
held-out 30%. GPU cache = byte-budgeted global LRU in decode order with per-expert sizes. Its hit rate for uniform
UD-IQ2_XXS at 1967 MiB is 85.9%, against the measured 85–87% (ClassLRU), so the cost side is calibrated.
**Usage skew:** the most used 5 / 12.5 / 25 / 50% of each layer's experts carry **32 / 55 / 75 / 93%** of the routed
weight; the least used half carries 7%.
| variant | experts bpw | experts GiB | KLD proxy | hit / MiB uploaded per token, cache 1967 | 1200 | 541 |
|---|---|---|---|---|---|---|
| UD-IQ2_XXS (uniform) | 2.31 | 8.66 | 0.138 | 85.9% / 38.2 | 76.0% / 64.8 | 59.6% / 109.2 |
| UD-IQ2_M (uniform) | 3.10 | 11.63 | 0.078 | 79.9% / 72.8 | 70.4% / 107.3 | 51.6% / 175.7 |
| **IQ2_XXS + hottest 12.5% at IQ4_XS** | 2.56 | **9.61** | **0.084** | 80.3% / 64.7 | 70.2% / 102.8 | 50.1% / 182.1 |
| IQ2_XXS + hottest 25% at IQ4_XS | 2.81 | 10.56 | 0.064 | 77.3% / 89.2 | 67.4% / 132.5 | 48.7% / 216.0 |
| IQ2_XXS + hottest 25% at IQ2_M | 2.51 | 9.40 | 0.093 | 82.0% / 56.5 | 72.2% / 89.2 | 55.1% / 147.2 |
| IQ2_XXS, coldest 50% at IQ1_M | 2.21 | 8.27 | 0.140 | 86.1% / 36.7 | 76.3% / 63.3 | 59.8% / 107.3 |
| IQ2_M, coldest 50% at IQ2_XXS | 2.71 | 10.14 | 0.082 | 80.5% / 67.5 | 70.9% / 101.7 | 52.7% / 166.6 |
| IQ2_M + hottest 25% at IQ4_XS | 3.41 | 12.78 | 0.049 | 75.7% / 106.8 | 65.9% / 152.5 | 48.4% / 234.2 |
KLD proxy = Σ over expert sets (held-out routed-weight share × the whole-model KLD of that set's UD quant, §5.1). It is
first order: it assumes the error is additive in routed mass and the trunk is the same in all of them.
**Reading.** (1) Downgrading cold experts buys nothing: they are rarely uploaded and hold 7% of the mass (−0.4 GiB,
−4% traffic). (2) The useful direction is the 16 GB tier: **IQ2_XXS with the hottest 12.5% at IQ4_XS needs 9.6 GiB
of experts, so it fits pinned in 16 GB (UD-IQ2_M's 11.6 does not), with a KLD proxy near UD-IQ2_M (0.084 vs 0.078)**.
Its upload traffic (65 MiB/token at cache 1967) is about UD-IQ2_M's (73), so decode would sit near UD-IQ2_M's tier C
speed (~34 t/s) instead of UD-IQ2_XXS's ~39, a ~2 pp MMLU-Pro gap (§5.9) traded for ~10–13% decode on 16 GB machines. (3) Upgrading
hot experts always raises the traffic, because the hot ones are the cached ones, so their bigger slots shrink the cache.
**Why not implemented:** GGUF stores each layer's 256 experts as one tensor of one type. The exact way to do it without
a new format: permute each layer's experts so the hot ones come first (an exact model transform: the router rows and
the expert slices move together), then store two tensors per projection (hot IQ4_XS [H experts] + cold IQ2_XXS
[256−H]). The engine then needs a two-tensor `mul_mat_id` path in `build_moe_ffn` (ids < H → hot, else cold, id − H) and
typed slots in the MoE cache. That is a multi-day change to the MoE path and the cache patch, and the quality gain is
a proxy estimate. Next step if pursued: build the GGUF with `scripts/gguf_splice.py`-style tensor surgery and
measure real KLD before touching the engine.
**Group size and prefill threshold** (tier X, 64K doc, ub 2048, cache 750):
| KV | config | prefill avg | decode at depth |
|---|---|---|---|
| f16 | mask (`LLAMA_QSA_GATHER=0`) | 246.7 | 22.8 |
| f16 | G=16, gather prefill from 32K | 246.6 | 28.8 |
| f16 | G=16, gather prefill from 8K | 257.9 | 29.0 |
| f16 | **G=32**, from 32K | **292.9 (+19%)** | 29.0 |
| f16 | G=8 | server died: `GGML_ASSERT(obj_new)`, graph too big (~49K nodes) | |
| q4_0 | mask | 247.9 | 18.7 |
| q4_0 | G=16, from 32K | **309.9 (+25%)** | **29.1 (+55%)** |
| q4_0 | G=16, from 8K | 289.8 | 29.4 |
→ default **G=32**, with at most 64 groups per layer (G ≥ n_tokens/64). ub 4096 at 32K with G=16 died the same way; with
the cap it loads and runs (24K doc: pp 423, decode 31.5, 3/3). The prefill threshold stays at 32K (8K is worse for q4_0).
`-fa off` falls back to the mask path (8K doc, 3/3).
**Numerics (`llama-perplexity --kl-divergence`, 8K wiki chunk, second half scored, f16 KV unless noted):**
| comparison | mean KLD | same top-1 |
|---|---|---|
| mask vs mask (two runs) | 0.000000 | 100% |
| non-fused mask vs fused `top_k_mask` | 0.000000 | 100% |
| gather (forced at every ubatch) vs mask, f16 | 0.0050 | 96.8% |
| same, q4_0 KV | 0.0077 | 96.6% |
| gather G=1 vs mask | 0.0051 | 96.7% |
| 4K chunk, ub 1: gather vs mask (both the single-query vec kernel) | 0.0070 | 96.3% |
| **4K chunk: mask ub 512 vs mask ub 1 (upstream's own prefill vs decode path)** | **0.0081** | 96.2% |
PPL gather/mask = 1.0001 ± 0.0018. The selection is the same (the fused and plain mask builders agree exactly, and the
gather uses the plain builder's indices). The gather path's deviation is below the one between upstream's own prefill and
decode kernels on the same text: in this 2-bit hybrid model (30 recurrent delta-net layers carry state across
tokens) any change of kernel or summation order compounds to KLD ~0.005–0.008 over a few thousand tokens. Hence
the greedy essays diverge too. No quality cost is measurable (PPL equal, needles 3/3 at every depth up to 241K).

### 5.33 E5.5c engram batch prefetch (tried as patch 06, reverted: no gain)
Idea from §5.30: `madvise(WILLNEED)` the engram rows of the whole batch when `llama_decode` receives it (n-gram hashes
computed from the batch tokens), so with `-b 8192 -ub 2048` the rows of ubatches 2–4 load while ubatch 1 computes.
Tier X, UD-IQ2_XXS, cache 1700, `scripts/engram_io.py --prefill 7000` (two ~7K-token documents), engram evicted before each:
| config | prefill t/s (run 1 / run 2) | 4 KiB reads per token |
|---|---|---|
| batch prefetch off, cold | 503.0 / 502.8 | 10.3 |
| batch prefetch on, cold | 503.5 / 503.4 | 10.3 |
| warm page cache | 514.6 | 0 |
→ +0.1%: the ~2.3% cold-cache cost is not I/O wait that look-ahead can hide (`set_input` already issues each ubatch's
reads before its graph runs, and NVMe completes them in time); what remains is page-fault/mapping work on the first
touch. Reverted to keep the engine lean. A DRAM-less SATA SSD might behave differently; untested (no SATA here).

### 5.34 Final run.sh validation on the final engine (engine/bin = patches 00–05; `scripts/runsh_test.sh`, 3 needles each)
Engine swap check: greedy texts at 16K identical to the pre-04/05 engine (`text_sha dba743019bea`, 40.3 t/s); short
contexts stay below the 4096-cell gather threshold.
| tier | ctx | run.sh plan | doc tokens | prefill avg | needles | decode at depth | before 04/05 (§5.19/§5.26) |
|---|---|---|---|---|---|---|---|
| B | 32K | UD-IQ2_XXS, f16, ub 2048, cache 1511 | 31.8K | 347 | 3/3 | **34.4** | 362 / 30.8 |
| C | 32K | UD-IQ2_M, f16, ub 2048, cache 1479, prefetch 4 | 31.8K | 334 | 3/3 | **30.5** | 350 / 28.0 |
| B | 128K | UD-IQ2_XXS, q4_0, ub 2048, cache 1262 | 112.8K | **293** | 3/3 | **31.2** | 154 / 14.8 |
| B | 256K | UD-IQ2_XXS, q4_0, ub 256, cache 850 (superseded: §5.35 plan ub 1024 / cache 587 = 249 / 24.6) | 230.7K | **161** | 3/3 | **26.6** | 81 / 6.0 |
| D | 512K | UD-IQ2_M, q4_0 KV in RAM (`-nkvo`, state + indexer on GPU), ub 256, cache 1463, prefetch 4 | 444.5K | **125.2** (59 min) | 3/3 | **16.2** | 37.6 (3 h 17 min) / 1.11 (§5.30) |
512K: VRAM 5530 MiB, RSS 22.2 GiB, no graph realloc of changed size. Note: the server's compute buffer was 701 MiB while
the planner's fit-params dry run (taken with the G=16 build) said 604; the 6 GB plan still had room. Rechecked with the final engine: `llama-fit-params` now gives CUDA0 compute 700 MiB at 512K / ub 256, matching the server's 700.76 MiB (the 604 came from the older build); run.sh's 512K plan with the final engine is cache 1463, the value that ran.
| D | 1M | UD-IQ2_M, q4_0 KV in RAM, ub 128, cache 220, prefetch 4 | stopped at 462.9K of ~1.0M | 87 avg, 73 and falling | – | – | did not fit |

1M: loads (compute buffer 984 MiB, KV 5760 MiB in RAM, indexer cache 1440 MiB on the GPU, VRAM 5.3 GB) and runs steadily
(no graph realloc of changed size), but the fill rate was 87 t/s average and ~73 t/s and falling at 46% after 88 min:
a projected 3.5–4 h cold fill. Stopped as not usable. 512K (59 min fill, 16 t/s decode) is
likewise **fits, not practical**. Follow-up: what is the largest *usable* context (§5.35).

### 5.35 Maximum *usable* context (user: "1M is not usable, I want the maximum context that is usable")
Criterion: a cold fill of a near-full window in roughly a quarter hour (the 256K runs filled 213K tokens in 14–15 min;
a completely full 262K window would take ~18 min) and decode at full depth of ~20+ t/s (interactive). Follow-up
turns reuse the cached prompt, so only a first, full-document fill pays the prefill time.

**Finding: at 256K run.sh's plan was ub-bound, not depth-bound.** In the 256K run (ub 256, cache 850), the prefill rate
was flat from 100K to 227K tokens (166 → 155 t/s). No candidate reached the decode-cache target (1000 MiB), so the
planner fell back to "largest cache", which meant the smallest ub. Tier B, UD-IQ2_XXS, q4_0 KV on the GPU, 3/3 needles
everywhere (`scripts/batch_usable.sh`):
| ctx | ub | MoE cache | doc tokens | prefill avg | cold fill | decode at depth |
|---|---|---|---|---|---|---|
| 128K (§5.34) | 2048 | 1262 | 112.8K | 293 | 6.4 min | 31.2 |
| 192K | 1024 | 1101 | 161.0K | 254 | 10.6 min | **28.8** |
| 256K | 1024 | 587 | 212.8K | **249** (259 → 234 with depth) | **14.3 min** | 24.6 |
| 256K | 512 | 763 | 212.8K | 208 | 17.1 min | 26.0 |
| 256K (old plan) | 256 | 850 | 230.7K | 161 | 24 min | 26.6 |
Changing ub 256 → 1024 gives +55% prefill for −8% decode; ub 512 sits between them. run.sh selection rule (final):
the *big* micro-batches are ub ≥ 1024 (ub 512 on 4 GB cards, whose max ub is 512). (1) The first big-ub candidate
in preference order that reaches the cache target; else (2) the big-ub candidate with the largest cache, if that is
≥ 40% of the target; else (3) a small-ub candidate that reaches the target; else (4) the biggest cache. The old rule
was "first to reach the target, else biggest cache", which gave 256K ub 256 / cache 850 and 224K ub 512 / cache 1012.
A first version of (2) took the *first* qualifying candidate, which put 208K–224K on ub 2048 with a 400–490 MiB cache
(found by a finer dry-run sweep, `logs/plan_sweep3.txt`); taking the largest cache fixed it. Final plans on 6 GB
(tier B; C/D are ~80 MiB less): 192K → ub 1024 / 1101, 208K → 973, 224K → 844, 256K → 587; 288K and 320K still fit on
the GPU but only at ub 256 (cache ~600/360); the KV goes to RAM beyond that. Unchanged up to 160K. On 4 GB (tier A):
32K → q4_0 ub 512 / cache 458 (was q4_0 ub 256 / 518), 64K → ub 512 / 209 (was ub 256 / 273).

**Tier A (4 GB, emulated with a GTX 1660's compute; `scripts/batch_usableA.sh`, run.sh plans):**
| ctx | plan | doc tokens | prefill avg | cold fill | decode at depth |
|---|---|---|---|---|---|
| 16K (§5.34) | f16, ub 512, cache 541 | 15.0K | 277 | 0.9 min | 28.0 |
| 32K (old plan) | q4_0, ub 256, cache 518 | 29.2K | 181 | 2.7 min | 27.8 |
| **32K (new plan, default ctx)** | q4_0, **ub 512**, cache 458 | 29.2K | **241** | **2.0 min** | 27.3 |
| 64K (old plan) | q4_0 on GPU, ub 256, cache 273 | 56.7K | 168 | 5.6 min | 23.7 |
| **64K (new plan)** | q4_0 on GPU, **ub 512**, cache 209 | 56.7K | **220** | **4.3 min** | 22.1 |
| 128K | q4_0 KV **in RAM**, ub 256, cache 493 | 112.8K | 150 | 12.6 min | 17.2 |
Same trade on 4 GB: at 64K ub 512 / cache 209 gives +31% prefill for −7% decode, so the selection rule treats ub 512 as
the big micro-batch on 4 GB cards and accepts 40% of the cache target (changes only tier A 32K and 64K). All needles 3/3. The default 32K plan was
A/B-tested on the short-prompt bench too (`scripts/batch_usableA4.sh`): old ub 256 / cache 518 → prefill 213 t/s,
decode 30.7 / 29.0 / 29.8 (prose/code/think); new ub 512 / cache 458 → **309 t/s (+45%)**, 29.9 / 27.8 / 28.7 (−3%).
(An intermediate rule picked q8_0 / ub 512 / cache 258 at 32K: 239 / 24.4 at depth; superseded.)
On a real GTX 1650 (14 SMs: ~0.75–0.8× the 1660's compute, §5.19), 64K would be ~17–18 t/s and a ~5–6 min fill (just
under the 20 t/s bar, still the best 4 GB choice), and 128K ~13 t/s and a ~16 min fill (not usable).
At 96K the KV stays on the GPU but no MoE cache is left.

**Why 256K is the wall on 6 GB:** it is the largest context whose q4_0 KV (1.87 GiB) still fits on the GPU next to the
trunk (1.7 GiB), a ub 1024 compute buffer and a ~600 MiB MoE cache. At 320K the KV still fits, but only at ub 256
(prefill ≤ 160 t/s, ~31 min fill) with a 350 MiB cache. Beyond that the KV goes to RAM (`-nkvo`): 512K = 125 t/s, a
59 min fill and 16 t/s decode; 1M = ~73 t/s and falling, a 3.5–4 h fill (§5.34). The model itself is trained to 1M
(`n_ctx_train` 1048576), so the limit is the hardware, not the model.

**Tier C (UD-IQ2_M, 24 GB) at 256K, new run.sh plan** (q4_0, ub 1024, cache 503, prefetch 4): 212.8K tokens, prefill
237 t/s (15.0 min), 3/3 needles, decode at depth 21.9 t/s, VRAM 5570 MiB, RSS 18.4 GiB.

**Result: usable maximum = 256K on 6 GB cards (tiers B/C/D), 64K on 4 GB (tier A; 128K runs with the KV in RAM at 17 t/s, ~13 on a real GTX 1650: not usable).** New option
`./run.sh --ctx max` picks the largest context from {256K, 192K, 128K, 96K, 64K, 32K, 16K} whose plan keeps the KV on
the GPU with a MoE cache left (B/C/D → 262144, A → 65536). run.sh also prints a note when a context puts the KV in RAM.

### 5.36 Real GTX 1650 / SATA SSD validation: not done (2026-12-05)
A real GTX 1650 + SATA machine was not available, so the project closed without it:
the 4 GB (tier A) numbers stay emulated on the GTX 1660 SUPER (VRAM hog + MPS SM limit; expect ~20–25% less on a real
1650), and the SATA numbers stay projected from measured disk reads (§5.29/§5.30: decode unaffected; prefill up to ~15%
slower on a DRAM-less SATA SSD; cold start ~25–30 s longer). GTX 1660 + NVMe results are real measurements.
