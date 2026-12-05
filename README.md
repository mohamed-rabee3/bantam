# Bantam 🥊

**Run Qwen4-35B-A3B, a 35-billion-parameter mixture-of-experts model, on a 4–6 GB gaming GPU with 16–32 GB of RAM.**

Bantam is a tuned build of [llama.cpp](https://github.com/ggml-org/llama.cpp) (6 patches) plus a launcher that
measures your machine and plans every megabyte of VRAM for you. On a GTX 1660 SUPER it writes **~40 tokens/s**,
reads prompts at **~450–500 tokens/s**, and handles contexts up to **256K tokens**. That is a 35B model on a card
that sells for about $150 used.

| | GTX 1660 / 6 GB, 16 GB RAM | GTX 1660 / 6 GB, 24–32 GB RAM | GTX 1650 / 4 GB, 16 GB RAM ¹ |
|---|---|---|---|
| model file | UD-IQ2_XXS (2.3 bpw experts) | UD-IQ2_M (3.1 bpw experts) | UD-IQ2_XXS |
| decode (writing) | **~40 t/s** | **~34 t/s** | ~20–25 t/s |
| prefill (reading) | **445–500 t/s** | **~475 t/s** | ~220–300 t/s |
| usable context | **256K** | **256K** | **64K** |
| quality vs the full BF16 model | −2 pts MMLU-Pro | **same as BF16** on our task evals | −2 pts MMLU-Pro |

¹ The 4 GB numbers were measured on the GTX 1660 SUPER with 2.5 GB of VRAM held back and the compute capped to a
GTX 1650's 14 SMs (CUDA MPS). Expect a real GTX 1650 within ~20–25% of them. See [Limitations](#limitations).

## Quick start

```bash
git clone https://github.com/mohamed-rabee3/bantam && cd bantam
./build.sh                                   # llama.cpp at a pinned commit + patches/ → llama.cpp/build/bin
scripts/setup_models.sh UD-IQ2_XXS           # 16 GB RAM (needs aria2c). With 24+ GB: UD-IQ2_M
./run.sh                                     # OpenAI-compatible server on http://127.0.0.1:8080, 32K context
```

That's it. `run.sh` detects your VRAM, RAM, CPU cores and disk, picks the model file and the memory layout, prints
the plan and starts `llama-server`. Other modes:

```bash
./run.sh --ctx max          # the largest *usable* context for this machine (256K on 6 GB, 64K on 4 GB)
./run.sh --ctx 131072       # any length; KV type, micro-batch and cache are re-planned
./run.sh --cli              # interactive llama-cli instead of the server
./run.sh --dry-run          # only print the plan and the command
./run.sh --quality fast     # smallest model file even when more RAM is available
./run.sh --quality quality  # UD-Q2_K_XL if it fits (best quality of the fast files, ~7% slower)
./run.sh --prefill-first    # bigger micro-batch: +8–20% prefill, −11–27% decode (RAG, long documents)
```

Environment knobs: `Q4_DISPLAY_MIB` (VRAM left for your desktop, default 500; use `0` on a headless box),
`Q4_MODELS`, `Q4_BIN`, `Q4_RAM_GIB`, `Q4_PREFETCH`.

**Requirements:** Linux, an NVIDIA GPU with 4+ GB (Pascal/sm_61 or newer), 16+ GB of RAM, CUDA 12.x toolkit to build,
~23 GB of SSD space for the 16 GB setup (an 11 GB model file + a 10.7 GB n-gram table), ~26 GB for the 24 GB setup.
An NVMe or SATA SSD is fine; a hard disk is not. The first start JIT-compiles the GPU kernels (~80 s); later starts
take 15–20 s.

## Long context

Three secret numbers were hidden at 10%, 50% and 90% of a long document; the model found all three at every length
below. Times are for reading the whole document from scratch. In a conversation, earlier turns are cached and only
your new message is processed.

| context | card | prefill | time to read the document | decode at full depth |
|---|---|---|---|---|
| 32K | 6 GB | 347 t/s | 1.5 min | 34.4 t/s |
| 128K | 6 GB | 293 t/s | 6.4 min (113K tokens) | 31.2 t/s |
| 192K | 6 GB | 254 t/s | 10.6 min (161K tokens) | 28.8 t/s |
| **256K** (`--ctx max`) | 6 GB | **249 t/s** | **14.3 min** (213K tokens) | **24.6 t/s** |
| 32K (default) | 4 GB ¹ | 241 t/s | 2 min | 27.3 t/s |
| **64K** (`--ctx max`) | 4 GB ¹ | **220 t/s** | **4.3 min** | **22.1 t/s** |
| 512K | 6 GB + 32 GB RAM | 125 t/s | 59 min | 16.2 t/s |
| 1M | 6 GB + 32 GB RAM | ~73–87 t/s | ~3.5–4 h (projected) | – |

The model is trained for 1M tokens; the limit here is the hardware. 512K and 1M run (the KV cache moves to RAM), but
they are not practical, so `--ctx max` stops at the largest context that keeps the KV cache on the GPU with a fast
micro-batch.

## How it works

A 35B MoE model only uses ~3B parameters per token, but which 3B changes every token. Bantam keeps the dense part on
the GPU, keeps all 256 experts per layer in RAM, and works hard to make the GPU wait as little as possible.

1. **Dense trunk on the GPU, experts in pinned RAM, plus a GPU expert cache.** Attention, routers and shared experts
   live in VRAM; every routed expert lives in page-locked RAM; whatever VRAM is left becomes an expert cache
   (llama.cpp's `--moe-cache-mib`). With a 2 GB cache, 87% of expert lookups hit the GPU. This beat placing whole
   layers on the GPU by ~15%.
2. **Pinned, not memory-mapped.** Pinned experts upload at full PCIe speed. With 16 GB of RAM, a bigger memory-mapped
   model thrashes the page cache and drops to 9 t/s. That is why the 16 GB pick is the file whose experts fit pinned.
3. **The 10.7 GB n-gram table stays on the SSD.** Qwen4's per-layer n-gram embeddings are a pure lookup (16 rows per
   token), so they are read lazily from disk. One copy serves every model file.
4. **MMQ kernels compiled for sm_61/sm_80 PTX:** +46% prefill on a Turing card compared with the default cuBLAS path.
5. **An exact VRAM planner** (patch 02). Stock `llama-fit-params` over-estimated the compute buffer by 1.9 GB, because
   it reserved logits for every token of a 248K vocabulary. Fixed, it matches the real buffers to ±1 MiB, and
   `run.sh` gives every spare megabyte to the expert cache.
6. **Router look-ahead prefetch** (patch 03). While layer L computes, a second CUDA stream uploads the experts that
   layer L+1's router will most likely pick (guessed from layer L's input). Output is token-identical; +5% decode on
   the bigger model files.
7. **Sparse attention that is actually sparse** (patch 04). Qwen4's QSA layers attend to ~2K selected positions per
   token, but upstream ran dense attention over the whole cache under a mask, so decode slowed down linearly with
   context. Bantam gathers just the selected rows. At 256K: prefill 81 → 249 t/s and decode 6 → 25 t/s.
8. **KV cache in RAM done right** (patch 05). For contexts that don't fit on the GPU, only the big attention cache
   moves to RAM; the recurrent state and the small indexer cache stay on the GPU: 5.8 → 18.4 t/s decode at 64K.
9. **A planner that knows what matters** (`run.sh`). For each candidate micro-batch and KV type it asks the engine
   for an exact memory estimate, then trades prefill speed against expert-cache size using measured curves.

### Patches (against llama.cpp `7a7142b`)

| patch | what it does |
|---|---|
| `00-router-dump-tool` | `llama-router-dump`: dumps router inputs and weights per MoE layer (research tool) |
| `01-ot-host-buffer-types` | `-ot <regex>=CUDA_Host`: pin selected tensors in page-locked host memory |
| `02-fit-params-server-outputs` | `llama-fit-params` reserves logits like `llama-server`, so its estimate is exact |
| `03-moe-cache-prefetch` | router look-ahead prefetch into the MoE cache (second stream, worker thread) |
| `04-qsa-gather-attention` | QSA attention over the gathered ~2K selected K/V rows instead of the whole cache (`LLAMA_QSA_GATHER=0` disables) |
| `05-nkvo-keep-recurrent-on-gpu` | with `-nkvo`, keep the recurrent state and indexer cache on the GPU (`LLAMA_NKVO_KEEP_GPU`) |

## Quality

Measured against the BF16 model on a rented 96 GB GPU: MMLU-Pro (700 questions), MATH-500 level 5 (134 problems,
thinking) and KL divergence of the output distributions, across 8 unsloth quantizations.

- **UD-IQ2_M and every larger file score the same as BF16** on the task evals (77.7–79.4% MMLU-Pro vs 78.9%).
  4-bit files measured no better than the 2.5–3-bit ones.
- **UD-IQ2_XXS** (the only file whose experts fit pinned in 16 GB) costs ~2 points of MMLU-Pro (77.1%) and thinks
  ~25% longer on hard math.
- Patch 04 is not bit-identical to upstream's masked attention (different summation order): KLD 0.005, smaller than
  the 0.008 between upstream's own prefill and decode paths.

## What didn't help (measured, so you don't have to)

- **MTP speculative decoding:** −20 to −30% on 4–6 GB cards. Draft and verify touch experts that aren't cached.
- **n-gram speculation:** ±2%.
- **Quantized KV for speed:** q8_0/q4_0 is not faster than f16. Use it only to fit long contexts (q4_0: +0.002 KLD).
- **Custom spliced 2.6–2.8 bpw files:** quality tracks size; no gain on task evals.
- **Learned router look-ahead maps:** over-fit; worse than the simple W·x guess on chat prompts.
- **Smarter cache replacement:** LRU is within 35% of the offline optimum; prefetch is the bigger lever.
- **Partially pinning a bigger model in 16 GB:** erratic 17–28 t/s vs a steady 40 t/s for the smaller file fully pinned.
- **Using 6 of 8 experts per token:** +14% decode, but a quality loss as large as the whole IQ2_M→BF16 gap.

## Limitations

- **GTX 1650 not tested on real hardware.** Its 4 GB VRAM and 14 SMs were emulated on a GTX 1660 SUPER; its lower
  memory bandwidth (128–192 vs 336 GB/s) was not. Expect ~20–25% below the 4 GB numbers above.
- **SATA SSDs not tested physically.** From measured disk reads: decode is unaffected (~14 small reads per token),
  prefill may be up to ~15% slower on a DRAM-less SATA SSD, and startup ~25–30 s longer.
- RAM tiers (16/24/32 GB) were emulated with a memory balloon, leaving 3.5 GB for the OS and desktop.
- Tested on Linux, CUDA 12.8, NVIDIA driver 610. Windows is untested.
- 16 GB machines are tight: the engine uses ~11–12 GB, so close heavy apps while it runs.

Reports from real GTX 1650 / 1660 / SATA machines are very welcome. Please open an issue with `./run.sh --dry-run`
output and your speeds.

## Reproducing the numbers

Every run behind these tables is in [`results/bench.jsonl`](results/bench.jsonl), and every experiment (including the
failed ones) is written up in the [lab notebook](docs/lab-notebook.md).

- `scripts/tier_bench.sh TIER TAG BIN MODEL args…`: emulates a hardware tier (RAM balloon + VRAM hog) and runs a benchmark
- `scripts/runsh_test.sh TIER CTX TOKENS`: runs exactly what `run.sh` would plan, under emulation, with the long-context test
- `scripts/bench.py`: decode/prefill benchmark (prose, code and thinking prompts)
- `scripts/longctx.py`: long-context needle test with decode at depth
- `scripts/mps_sm.sh PCT cmd…`: caps GPU SMs with CUDA MPS (GTX 1650 compute emulation)
- `scripts/cache_sim.py`, `scripts/prefetch_sim.py`, `scripts/e52_sim.py`: offline cache, prefetch and mixed-precision simulators

The VRAM hog needs compiling once: `nvcc -o scripts/vram_hog scripts/vram_hog.cu`. The tier scripts were written for a
cgroup-v2 container; adjust `CG_LIMIT_GIB` in `scripts/tier_bench.sh` for your machine.

## Credits and licenses

- **Model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team. Use it under its license.
- **Model files:** the GGUF quantizations are [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
  (Unsloth Dynamic quants), downloaded unmodified by `scripts/setup_models.sh`. Bantam does not redistribute weights.
- **Engine:** [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors (MIT). Bantam's patches and
  scripts are MIT as well, see [LICENSE](LICENSE).
- **Benchmark text:** WikiText-2 (CC BY-SA 3.0), see [data/README.md](data/README.md).
