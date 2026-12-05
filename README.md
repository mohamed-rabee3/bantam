# Bantam

Bantam runs [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on consumer GPUs with 4–6 GB of VRAM and
16–32 GB of system RAM. It consists of six patches to [llama.cpp](https://github.com/ggml-org/llama.cpp), a launcher
that sizes the memory layout for the host machine, and the benchmark tooling used to tune both.

Reference results on a GTX 1660 SUPER (6 GB, PCIe 3.0 x16, 6 CPU threads):

| Configuration | Model file | Decode | Prefill | Usable context | MMLU-Pro (BF16: 78.9%) |
|---|---|---|---|---|---|
| 6 GB GPU, 16 GB RAM | UD-IQ2_XXS | 40 tok/s | 445–500 tok/s | 256K | 77.1% |
| 6 GB GPU, 24–32 GB RAM | UD-IQ2_M | 34 tok/s | 475 tok/s | 256K | 77.7% |
| 4 GB GPU, 16 GB RAM (emulated) | UD-IQ2_XXS | 25 tok/s | 224 tok/s | 64K | 77.1% |

Decode is measured at 16K context on short prompts. The 4 GB row was measured on the same card with 2.5 GB of VRAM
reserved and the SM count capped at 14, matching a GTX 1650. Memory bandwidth was not reduced, so a real GTX 1650 may
be somewhat slower. See [Limitations](#limitations).

## Requirements

- Linux with an NVIDIA GPU, compute capability 6.1 or newer, 4 GB VRAM minimum
- 16 GB RAM minimum; 24 GB or more enables the higher-quality model file
- CUDA toolkit 12.x, CMake 3.18+, a C++17 compiler, `aria2c` for downloads
- 23–26 GB of SSD space (NVMe or SATA); hard disks are not supported

Tested on Ubuntu with CUDA 12.8 and driver 610. Windows has not been tested.

## Installation

```bash
git clone https://github.com/mohamed-rabee3/bantam && cd bantam
./build.sh                          # clones llama.cpp at the pinned commit, applies patches/, builds
scripts/setup_models.sh UD-IQ2_XXS  # for 16 GB RAM; use UD-IQ2_M with 24 GB or more
```

The model files are the unmodified [Unsloth Dynamic GGUF quantizations](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
The setup script also downloads the 10.7 GB n-gram embedding table shared by all quantizations.

## Usage

```bash
./run.sh                    # OpenAI-compatible server on 127.0.0.1:8080, 32K context
./run.sh --ctx max          # largest context that stays fast on this machine
./run.sh --ctx 131072       # explicit context length
./run.sh --cli              # llama-cli instead of llama-server
./run.sh --dry-run          # print the memory plan and the command, then exit
./run.sh --quality fast     # force UD-IQ2_XXS
./run.sh --quality quality  # prefer UD-Q2_K_XL when it fits in RAM
./run.sh --prefill-first    # larger micro-batch: faster prompt processing, slower decode
```

`run.sh` detects VRAM, RAM, CPU cores and the disk type, selects the model file, and queries `llama-fit-params` for
the exact memory cost of each candidate configuration (micro-batch size, KV cache type). The remaining VRAM is
assigned to the GPU expert cache. Extra llama.cpp arguments can be passed after `--`.

Environment variables: `Q4_DISPLAY_MIB` (VRAM reserved for the display, default 500, use 0 on headless systems),
`Q4_MODELS`, `Q4_BIN`, `Q4_RAM_GIB`, `Q4_PREFETCH`.

## Long-context performance

Each run hides three numbers at 10%, 50% and 90% of a long document and asks the model to retrieve them; all runs
retrieved all three. Prefill is the average over the whole document; decode is measured after it. The 4 GB rows use
the test card's full SM count; on a GTX 1650 expect roughly 20–25% lower throughput.

| Context | GPU | Prefill | Document read time | Decode at depth |
|---|---|---|---|---|
| 32K | 6 GB | 347 tok/s | 1.5 min | 34.4 tok/s |
| 128K | 6 GB | 293 tok/s | 6.4 min (113K tokens) | 31.2 tok/s |
| 192K | 6 GB | 254 tok/s | 10.6 min (161K tokens) | 28.8 tok/s |
| 256K | 6 GB | 249 tok/s | 14.3 min (213K tokens) | 24.6 tok/s |
| 32K | 4 GB (emulated) | 241 tok/s | 2.0 min | 27.3 tok/s |
| 64K | 4 GB (emulated) | 220 tok/s | 4.3 min | 22.1 tok/s |
| 512K | 6 GB, 32 GB RAM | 125 tok/s | 59 min (444K tokens) | 16.2 tok/s |

The model supports 1M tokens. Beyond about 256K on a 6 GB card, the KV cache no longer fits on the GPU alongside a
useful expert cache and throughput drops by roughly half; 512K works but is slow, and a 1M fill was measured at
73–87 tok/s (an estimated 3.5–4 hours). `--ctx max` therefore selects 256K on 6 GB cards and 64K on 4 GB cards.
In multi-turn use, previously processed tokens are cached and only new input is prefilled.

## Design

Qwen4-35B-A3B activates about 3B of its 35B parameters per token, but the active experts change from token to
token. The approach is to keep everything that every token needs on the GPU and to make expert access from system
RAM as cheap as possible.

- **Placement.** Attention, routers and shared experts are on the GPU. All routed experts are held in page-locked
  system RAM. Remaining VRAM is used as an LRU expert cache (llama.cpp's `--moe-cache-mib`); with 2 GB of cache the
  decode hit rate is 87%. This was about 15% faster than offloading whole layers to the GPU.
- **Pinned memory instead of mmap.** Pinned experts transfer at full PCIe bandwidth. With 16 GB of RAM, a larger
  memory-mapped file thrashes the page cache (9 tok/s), which is why the 16 GB configuration uses the largest file
  whose experts fit pinned.
- **N-gram table on disk.** The per-layer n-gram embedding table is a lookup of 16 rows per token and is read lazily
  from the SSD.
- **Kernel selection.** Building with `GGML_CUDA_FORCE_MMQ` for `61-virtual;80-virtual` improved prefill by 46% on
  Turing compared with the cuBLAS path.
- **Accurate memory planning** (patch 02). Upstream `llama-fit-params` over-estimated the compute buffer by 1.9 GB
  because it reserved logits for every token of the 248K vocabulary. With the fix, estimates match measured buffers
  to within 1 MiB.
- **Expert prefetch** (patch 03). Layer L+1's experts are predicted from layer L's hidden state and uploaded on a
  second CUDA stream while layer L computes. Output is unchanged; decode improves about 5% on the larger model files.
- **Sparse attention** (patch 04). Qwen4's QSA layers select about 2K positions per query, but upstream computed
  dense attention over the full cache with a mask. The patch gathers only the selected K/V rows. At 256K this raised
  prefill from 81 to 249 tok/s and decode from 6 to 25 tok/s.
- **KV cache in host memory** (patch 05). When the KV cache must move to RAM (`-nkvo`), the recurrent state and the
  indexer cache stay on the GPU. Decode at 64K improved from 5.8 to 18.4 tok/s.
- **Launcher heuristics.** Micro-batch size is traded against expert-cache size using measured curves; for example,
  at 256K a 1024-token micro-batch with a 587 MiB cache was 55% faster at prefill and 8% slower at decode than a
  256-token micro-batch with an 850 MiB cache.

### Patches

All patches apply to llama.cpp commit `7a7142b`.

| Patch | Description |
|---|---|
| `00-router-dump-tool` | `llama-router-dump`, which exports router inputs and weights per MoE layer (research only) |
| `01-ot-host-buffer-types` | allows `-ot <regex>=CUDA_Host` to place selected tensors in page-locked host memory |
| `02-fit-params-server-outputs` | makes `llama-fit-params` reserve output buffers the same way `llama-server` does |
| `03-moe-cache-prefetch` | router look-ahead prefetch into the MoE cache (`LLAMA_MOE_CACHE_PREFETCH=k`) |
| `04-qsa-gather-attention` | QSA attention over gathered K/V rows instead of the masked full cache (`LLAMA_QSA_GATHER=0` disables it) |
| `05-nkvo-keep-recurrent-on-gpu` | keeps recurrent state and indexer cache on the GPU under `-nkvo` (`LLAMA_NKVO_KEEP_GPU`) |

## Quality evaluation

Eight Unsloth quantizations were compared against BF16 on MMLU-Pro (700 questions), MATH-500 level 5 (134 problems,
with reasoning) and KL divergence of the output distributions.

- UD-IQ2_M and all larger files were within noise of BF16 on both task benchmarks. The 4-bit files did not score
  higher than the 2.5–3-bit files.
- UD-IQ2_XXS scored 77.1% on MMLU-Pro and produced about 25% longer reasoning traces on MATH level 5.
- Patch 04 changes floating-point summation order relative to upstream (KL divergence 0.005, compared with 0.008
  between upstream's own prefill and decode paths). Perplexity is unchanged.

## Approaches that did not help

| Approach | Result |
|---|---|
| MTP speculative decoding | 20–30% slower: draft and verification steps touch uncached experts |
| N-gram speculative decoding | within ±2% |
| Quantized KV cache for speed | no faster than f16; used only to fit long contexts |
| Custom mixed 2.6–2.8 bpw files | quality scaled with size; no gain on task benchmarks |
| Learned expert-prediction maps | over-fit; worse than the linear predictor on chat prompts |
| Alternative cache replacement policies | LRU was within 35% of the offline optimum |
| Partially pinning a larger file in 16 GB | 17–28 tok/s with high variance, versus 40 tok/s |
| 6 instead of 8 active experts | 14% faster decode, with a quality loss comparable to the IQ2_M–BF16 gap |

## Limitations

- No physical GTX 1650 was available. VRAM capacity and SM count were emulated; memory bandwidth (128–192 GB/s
  versus 336 GB/s on the test card) was not.
- No physical SATA SSD was tested. Based on measured I/O, decode should be unaffected (about 14 random 4 KiB reads
  per token); prefill may be up to 15% slower on DRAM-less SATA drives, and startup 25–30 s longer.
- RAM sizes of 16, 24 and 32 GB were emulated with a memory balloon, leaving 3.5 GB for the operating system.
- With 16 GB of RAM the process uses 11–12 GB, leaving little headroom for other applications.

Benchmark results from real GTX 1650/1660 systems and SATA drives are welcome as issues; please include the output of
`./run.sh --dry-run`.

## Reproducing the results

All benchmark runs are recorded in [`results/bench.jsonl`](results/bench.jsonl). The full experiment log, including
negative results, is in [`docs/lab-notebook.md`](docs/lab-notebook.md).

| Script | Purpose |
|---|---|
| `scripts/tier_bench.sh` | emulates a hardware configuration (RAM balloon, VRAM reservation) and runs a benchmark |
| `scripts/runsh_test.sh` | runs the configuration `run.sh` would choose, under emulation, with the long-context test |
| `scripts/bench.py` | decode and prefill benchmark over prose, code and reasoning prompts |
| `scripts/longctx.py` | long-context retrieval test with decode at depth |
| `scripts/mps_sm.sh` | limits the GPU's SM count with CUDA MPS |
| `scripts/cache_sim.py`, `scripts/prefetch_sim.py`, `scripts/e52_sim.py` | offline cache, prefetch and mixed-precision simulations |

The VRAM reservation helper must be compiled once (`nvcc -o scripts/vram_hog scripts/vram_hog.cu`). The emulation
scripts assume a cgroup v2 environment; adjust `CG_LIMIT_GIB` in `scripts/tier_bench.sh` for other systems.

## Acknowledgements and licenses

- Qwen4-35B-A3B by the Qwen team; use of the model is subject to its license.
- GGUF quantizations by Unsloth; this repository does not redistribute model weights.
- llama.cpp by the ggml authors, MIT License.
- WikiText-2 (used as benchmark text) by Merity et al., CC BY-SA 3.0; see [`data/README.md`](data/README.md).

Bantam's patches and scripts are released under the MIT License; see [`LICENSE`](LICENSE).
