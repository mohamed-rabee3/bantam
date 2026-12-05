#!/bin/bash
# usage: runsh_test.sh TIER CTX TOKENS [run.sh args]  -- runs the configuration run.sh plans for this VRAM, under tier emulation,
# with the long-context benchmark (prefill of TOKENS + needles + decode at depth)
cd "$(dirname "$0")/.."
tier=$1; ctx=$2; tok=$3; shift 3
disp=500; [ $tier = A ] && disp=2548
case $tier in A|B) export Q4_RAM_GIB=16 ;; C) export Q4_RAM_GIB=24 ;; D) export Q4_RAM_GIB=32 ;; esac
cmdline=$(Q4_DISPLAY_MIB=$disp ./run.sh --dry-run --ctx $ctx "$@" -- -t 6 | sed -n 's/^command : //p')
echo "$cmdline"
read -ra a <<< "$cmdline"
while [[ ${a[0]} == *=* ]]; do export "${a[0]}"; a=("${a[@]:1}"); done   # env prefix (LLAMA_MOE_CACHE_PREFETCH=k)
model=${a[2]}; args=(); i=3
while [ $i -lt ${#a[@]} ]; do case ${a[$i]} in --host|--port|-np) i=$((i+2));; --jinja) i=$((i+1));; *) args+=("${a[$i]}"); i=$((i+1));; esac; done
CPUS=${CPUS:-0-5} BENCH_SCRIPT=scripts/longctx.py BENCH_ARGS="--tokens $tok" scripts/tier_bench.sh $tier runsh_ctx$((ctx/1024))k$(echo "$*" | tr -cd "a-z0-9" | sed "s/^./_&/") "${a[0]}" "$model" "${args[@]}"
