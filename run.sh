#!/bin/bash
# run.sh — Bantam launcher: run Qwen4-35B-A3B on a small NVIDIA GPU (4–8 GB) + 16–32 GB RAM with the tuned llama.cpp build.
# Detects VRAM / RAM / cores / disk, picks the quant (see docs/lab-notebook.md §6) and sizes the GPU MoE cache, KV cache and
# micro-batch so that everything fits, then starts llama-server (OpenAI API) or llama-cli.
#
# usage: ./run.sh [--ctx N] [--cli] [--port P] [--quant NAME] [--quality balanced|quality|fast] [--prefill-first] [--dry-run] [-- extra llama args]
#   --ctx N        context length (default 32768; the KV type is lowered to q8_0/q4_0 automatically for long contexts)
#                  --ctx max: the largest *usable* context for this machine: KV cache still on the GPU and a MoE cache
#                  left and a big micro-batch (256K on 6 GB, 64K on 4 GB; docs/lab-notebook.md §5.35). Larger contexts
#                  still run (ub 256, then KV in RAM), but prefill and decode drop: 512K = ~1 h cold fill / 16 t/s, 1M = ~4 h.
#   --quant NAME   force a quant (UD-IQ2_XXS, mixA, mixB, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL)
#   --quality      balanced (default: UD-IQ2_M if it fits pinned, else UD-IQ2_XXS) | quality (UD-Q2_K_XL first) | fast (UD-IQ2_XXS)
# env: Q4_MODELS (default ./models/unsloth), Q4_BIN (default ./llama.cpp/build/bin, see build.sh), Q4_DISPLAY_MIB (VRAM kept
#      free for the desktop, default 500; use 0 on a headless box), Q4_PREFETCH (router look-ahead prefetch k, 0 = off),
#      Q4_RAM_GIB (RAM to plan for, default: MemTotal; for containers/cgroups)
set -e
here=$(cd "$(dirname "$0")" && pwd)
MODELS=${Q4_MODELS:-$here/models/unsloth}
BIN=${Q4_BIN:-$here/llama.cpp/build/bin}
DISPLAY_MIB=${Q4_DISPLAY_MIB:-500}
ctx=32768; mode=server; port=8080; quant=""; quality=balanced; dry=0; prefill=0; extra=()
while [ $# -gt 0 ]; do
  case $1 in
    --ctx) ctx=$2; shift 2 ;;
    --cli) mode=cli; shift ;;
    --port) port=$2; shift 2 ;;
    --quant) quant=$2; shift 2 ;;
    --quality) quality=$2; shift 2 ;;
    --dry-run) dry=1; shift ;;
    --prefill-first) prefill=1; shift ;;
    --) shift; extra=("$@"); break ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done

if [ "$ctx" = max ]; then
  # largest usable context: KV on the GPU (no -nkvo fallback) with a MoE cache left; beyond 256K a 6 GB card needs
  # ub 256 (prefill <= 160 t/s), so the search stops there
  pass=(); [ -n "$quant" ] && pass+=(--quant "$quant"); pass+=(--quality "$quality"); [ $prefill = 1 ] && pass+=(--prefill-first)
  for c in 262144 196608 131072 98304 65536 32768 16384; do
    p=$("$here/run.sh" --dry-run --ctx $c "${pass[@]}" 2>/dev/null | grep '^plan' || true)
    [ -n "$p" ] || continue
    [[ $p == *"in RAM"* ]] && continue
    [[ $p == *"MoE cache 0 MiB"* ]] && continue
    ctx=$c; break
  done
  [ "$ctx" = max ] && { echo "--ctx max: no context from 16K to 256K fits with the KV on the GPU (run ./run.sh --dry-run --ctx 16384 to see why)"; exit 1; }
  echo "context : --ctx max -> $ctx"
fi

# ---------- hardware ----------
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
ram_gib=${Q4_RAM_GIB:-$(awk '/MemTotal/{printf "%d", $2/1048576 + 0.5}' /proc/meminfo)}
cores=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l); [ "$cores" -gt 0 ] || cores=$(nproc)
threads=$(( cores < 8 ? cores : 8 ))
dev=$(df --output=source "$MODELS" 2>/dev/null | tail -1 | sed -E 's#/dev/##; s#p?[0-9]+$##')
disk="unknown"; [ -e /sys/block/$dev/queue/rotational ] && { [ "$(cat /sys/block/$dev/queue/rotational)" = 1 ] && disk=HDD || { [[ $dev == nvme* ]] && disk=NVMe || disk=SATA-SSD; }; }

# ---------- model table (measured: docs/lab-notebook.md §2.1/§5) ----------
# name -> routed-expert GiB (what is pinned in host RAM)
declare -A EXP=( [UD-IQ2_XXS]=8.67 [mixA]=9.73 [mixB]=10.55 [UD-IQ2_M]=11.61 [UD-Q2_K_XL]=12.36 [UD-IQ3_XXS]=13.20 [UD-Q3_K_XL]=15.03 [UD-IQ4_XS]=16.25 [UD-Q4_K_XL]=19.92 )
# pinned host experts + ~2.5 GiB (host buffers, CUDA context, engram working set) must fit in RAM - 3.5 GiB (OS/desktop)
host_budget=$(python3 -c "print($ram_gib - 3.5 - 2.5)")
model_path() { if [[ $1 == mix* ]]; then echo "$MODELS/../custom/$1/Qwen4-35B-A3B-$1-00001-of-00002.gguf"; else echo "$MODELS/$1/Qwen4-35B-A3B-$1-00001-of-00002.gguf"; fi; }
fits() { python3 -c "import sys; sys.exit(0 if ${EXP[$1]} <= $host_budget else 1)"; }
if [ -z "$quant" ]; then
  # task evals cannot separate UD-IQ2_M .. UD-Q4_K_XL from BF16, while bigger experts decode slower (docs/lab-notebook.md §5.9, §5.22):
  #   balanced (default): UD-IQ2_M, the fastest quant at the quality level of BF16, if it fits pinned, else UD-IQ2_XXS
  #   quality: UD-Q2_K_XL (lowest KLD per speed, best MMLU-Pro of the 2-bit class, ~7% slower than UD-IQ2_M)
  #   fast: UD-IQ2_XXS (smallest experts, highest cache hit rate; ~2 pp MMLU-Pro and ~25% longer reasoning)
  case $quality in
    fast) order="UD-IQ2_XXS" ;;
    quality) order="UD-Q2_K_XL UD-IQ2_M UD-IQ2_XXS" ;;
    *) order="UD-IQ2_M UD-IQ2_XXS" ;;
  esac
  best=""
  for q in $order; do
    fits $q || continue
    [ -n "$best" ] || best=$q
    if [ -f "$(model_path $q)" ]; then quant=$q; break; fi
  done
  [ -n "$best" ] || { echo "not enough RAM for any quant (need >= 15 GB)"; exit 1; }
  if [ -z "$quant" ]; then quant=$best
  elif [ "$quant" != "$best" ]; then echo "note    : $best would be the pick for this RAM but is not downloaded (scripts/setup_models.sh $best); using $quant"; fi
fi
model=$(model_path $quant)
[ -f "$model" ] || { echo "missing $model -- run: scripts/setup_models.sh $quant"; exit 1; }
load=(-lm none); fits $quant || load=()   # pinned experts when they fit, otherwise mmap (+ CPU share of the misses)

# ---------- VRAM plan ----------
# For each candidate (micro-batch, KV type) in order of preference, llama.cpp itself estimates the GPU memory of the
# model, the KV/recurrent state and the compute buffer (llama-fit-params --fit-print: a no-alloc dry run). The MoE cache
# gets what is left minus a slack for the CUDA context, the runtime pool and CUDA-graph instantiation:
# 650 MiB + ub/8 + ctx/2048 (calibrated on a 6 GB card, docs/lab-notebook.md §5.20: at ub 2048 / 16K, 881 MiB left worked and
# 758 MiB failed in cudaGraphInstantiate at the first decoded token).
# Needs the patched llama-fit-params (patches/02: reserve the logits like llama-server, else +1.9 GiB at ub 2048).
# Preference: prefill speed (big ub) and an unquantized KV first, as long as the cache keeps >= target MiB (decode
# speed); see the selection rule below. cache < 150 MiB -> no cache.
free=$(( vram - DISPLAY_MIB ))
estimate() {  # ub kv -> GPU MiB (model + context + compute), or 999999 if the dry run fails
  local out
  out=$("$BIN/llama-fit-params" -m "$model" -ngl 99 -cmoe -fa on -c $ctx -ctk $2 -ctv $2 -b $(( $1 > 2048 ? $1 : 2048 )) -ub $1 --fit-print on 2>/dev/null | awk '$1 ~ /^CUDA0$/{print $2+$3+$4}')
  echo ${out:-999999}
}
target=$(( (free - 900 - ctx / 2048 - 1000) * 3 / 10 )); [ $target -gt 1000 ] && target=1000; [ $target -lt 150 ] && target=150
max_ub=2048; [ $free -lt 5000 ] && max_ub=1024; [ $free -lt 3600 ] && max_ub=512
pairs="2048:f16 1024:f16 2048:q8_0 1024:q8_0 512:f16 512:q8_0 2048:q4_0 1024:q4_0 512:q4_0 256:f16 256:q8_0 256:q4_0"
# --prefill-first: ub 4096 with a smaller cache (UD-IQ2_XXS 16K: prefill 533 vs 444 t/s, decode -11%; docs/lab-notebook.md §5.23)
if [ $prefill = 1 ] && [ $free -ge 5000 ]; then max_ub=4096; target=300; pairs="4096:f16 4096:q8_0 $pairs"; fi
# Selection: the first candidate (in the order above) that reaches the target, among the big micro-batches
# (ub >= 1024, or ub 512 on 4 GB cards). If none does (long contexts): the big-ub candidate with the largest cache,
# if it keeps 40% of the target, before a small-ub one that reaches it, before the biggest cache. On 6 GB at 256K ub 1024 / cache 587
# gave 249 t/s prefill / 24.6 decode, ub 512 / cache 763 208 / 26.0, ub 256 / cache 850 (the old "biggest cache"
# fallback) 161 / 26.6; on 4 GB at 64K ub 512 / cache 209 gave 220 / 22.1 vs ub 256 / cache 273 168 / 23.7 (§5.35).
big=$(( max_ub < 1024 ? max_ub : 1024 ))   # 4 GB cards (max ub 512): ub 512 is the big one
best=""; best_cache=-99999; half="0 0 -99999"; small=""; pick=""
for pair in $pairs; do
  ub_try=${pair%%:*}; kv_try=${pair##*:}
  [ $ub_try -gt $max_ub ] && continue
  c=$(( free - 650 - ub_try / 8 - ctx / 2048 - $(estimate $ub_try $kv_try) ))
  if [ $ub_try -ge $big ]; then
    if [ $c -ge $target ]; then pick="$ub_try $kv_try $c"; break; fi
    if [ $c -ge $(( target * 2 / 5 )) ] && [ $c -gt ${half##* } ]; then half="$ub_try $kv_try $c"; fi
  else
    [ -z "$small" ] && [ $c -ge $target ] && small="$ub_try $kv_try $c"
  fi
  if [ $c -gt $best_cache ]; then best_cache=$c; best="$ub_try $kv_try $c"; fi
done
[ "$half" = "0 0 -99999" ] && half=""
for x in "$pick" "$half" "$small"; do [ -n "$x" ] && { best=$x; break; }; done
read ub kv cache <<< "$best"
nkvo=()
if [ $cache -lt 0 ]; then
  # beyond ~320K on 6 GB (~96K on 4 GB) the attention KV cache no longer fits next to the model: keep it (q4_0) in RAM (-nkvo).
  # Engine patch 05 keeps the delta-net state and the QSA indexer key cache (~1.4 KiB/token) on the GPU anyway, and
  # decode gathers only the ~2K selected K/V rows from RAM (patch 04), so decode stays O(top-k) instead of O(context)
  # (docs/lab-notebook.md §5.31). Without the indexer cache on the GPU decode collapses (5 vs 18 t/s at 64K), so it is required.
  export LLAMA_NKVO_KEEP_GPU=rs,idx
  for ub_try in 256 128 64; do
    out=$("$BIN/llama-fit-params" -m "$model" -ngl 99 -cmoe -fa on -c $ctx -nkvo -ctk q4_0 -ctv q4_0 -b 2048 -ub $ub_try --fit-print on 2>/dev/null)
    gpu=$(awk '$1 ~ /^CUDA0$/{print $2+$3+$4}' <<< "$out"); host_kv=$(awk '$1 ~ /^Host$/{print $3}' <<< "$out")
    [ -n "$gpu" ] || continue
    c=$(( free - 650 - ub_try / 8 - ctx / 2048 - gpu ))
    room=$(python3 -c "print(int(($host_budget - ${EXP[$quant]}) * 1024 - ${host_kv:-0}))")
    if [ $c -ge 0 ] && [ $room -ge 0 ]; then ub=$ub_try; kv=q4_0; cache=$c; nkvo=(-nkvo); break; fi
  done
  if [ $cache -lt 0 ]; then echo "context $ctx does not fit in ${vram} MiB VRAM (or its KV cache in RAM) next to the model; use a smaller --ctx"; exit 1; fi
fi
[ $cache -lt 150 ] && cache=0
share=(); [ ${#load[@]} -eq 0 ] && share=(--moe-cache-cpu-share 0.8)
# router look-ahead prefetch (engine patch 03, docs/lab-notebook.md §5.21): +5% decode for the bigger quants with pinned experts,
# neutral for UD-IQ2_XXS (its uploads are small); needs pinned experts (async copies)
pf=0; [ ${#load[@]} -gt 0 ] && [ $cache -gt 0 ] && [ "$quant" != UD-IQ2_XXS ] && pf=4
export LLAMA_MOE_CACHE_PREFETCH=${Q4_PREFETCH:-$pf}

args=(-m "$model" -ngl 99 -cmoe "${load[@]}" "${nkvo[@]}" -fa on -c $ctx -ctk $kv -ctv $kv -b $(( ub > 2048 ? ub : 2048 )) -ub $ub -t $threads --fit off
      --moe-cache-mib $cache "${share[@]}" --jinja "${extra[@]}")
echo "hardware: ${vram} MiB VRAM, ${ram_gib} GiB RAM, $cores cores, models on $disk"
echo "plan    : $quant ($([ ${#load[@]} -gt 0 ] && echo pinned || echo mmap) experts), ctx $ctx ($kv KV$([ ${#nkvo[@]} -gt 0 ] && echo " in RAM")), MoE cache $cache MiB, ub $ub, $threads threads, prefetch k=$LLAMA_MOE_CACHE_PREFETCH"
[ ${#nkvo[@]} -gt 0 ] && echo "note    : ctx $ctx keeps the KV cache in RAM: prefill and decode are ~2x slower than at the usable maximum (512K: ~1 h cold fill, 16 t/s); see ./run.sh --ctx max"
[ "$disk" = HDD ] && echo "warning : models on a hard disk — the 10.7 GiB engram table is read lazily per token; use an SSD"
if [ $mode = cli ]; then cmd=("$BIN/llama-cli" "${args[@]}"); else cmd=("$BIN/llama-server" "${args[@]}" --host 127.0.0.1 --port $port -np 1); fi
echo "command : LLAMA_MOE_CACHE_PREFETCH=$LLAMA_MOE_CACHE_PREFETCH${LLAMA_NKVO_KEEP_GPU:+ LLAMA_NKVO_KEEP_GPU=$LLAMA_NKVO_KEEP_GPU} ${cmd[*]}"
[ $dry = 1 ] && exit 0
exec "${cmd[@]}"
