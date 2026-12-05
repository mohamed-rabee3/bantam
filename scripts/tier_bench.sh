#!/bin/bash
# usage: tier_bench.sh TIER TAG BIN MODEL [server args...]
# TIER: A (4GB VRAM/16GB RAM), B (6GB/16GB), C (6GB/24GB), D (6GB/32GB), E (6GB headless/32GB), X (no emulation)
# Emulates the tier with an anonymous RAM balloon (no swap in this cgroup) + a VRAM hog, then runs run_bench.sh.
# RAM left for the model process = tier RAM - 3.5 GiB (OS + desktop + browser). VRAM: 500 MiB held for the display.
cd "$(dirname "$0")/.."
tier=$1; tag=$2; shift 2
CG_LIMIT_GIB=42.5
case $tier in
  A) ram=16; hog=2548 ;;
  B) ram=16; hog=500 ;;
  C) ram=24; hog=500 ;;
  D) ram=32; hog=500 ;;
  E) ram=32; hog=0 ;;     # 32 GB, headless (no display on the GPU)
  X) ram=0;  hog=0 ;;
esac
pids=(); bpid=""
if [ "$hog" != 0 ]; then
  scripts/vram_hog $hog > logs/hog.log 2>&1 & pids+=($!)
  until grep -q holding logs/hog.log; do sleep 1; done
fi
if [ "$ram" != 0 ]; then
  # what already lives in the cgroup (IDE server, agent, services, kernel, the hog's CUDA context) is not part of the
  # tier's budget: RAM for the model process + its page cache = tier RAM - 3.5 GiB (OS/desktop/browser of a real PC)
  base=$(awk '/^(anon|shmem|kernel) /{s+=$2} END{printf "%.2f", s/2^30}' /sys/fs/cgroup/memory.stat)
  bal=$(python3 -c "print(round($CG_LIMIT_GIB - ($ram - 3.5) - $base, 2))")
  echo "tier $tier: cgroup baseline $base GiB -> balloon $bal GiB"
  python3 scripts/balloon.py $bal > logs/balloon.log 2>&1 & bpid=$!; pids+=($bpid)
  until grep -q holding logs/balloon.log; do sleep 1; if ! kill -0 $bpid 2>/dev/null; then echo "balloon failed"; exit 1; fi; done
fi
# disk reads by everything in this cgroup during the run (approximates SSD traffic)
oom0=$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events)
rd0=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^rbytes=/){split($i,a,"="); s+=a[2]}} END{print s+0}' /sys/fs/cgroup/io.stat 2>/dev/null)
TIERTAG="T${tier}_${tag}" scripts/run_bench.sh "T${tier}_${tag}" "$@"
rd1=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^rbytes=/){split($i,a,"="); s+=a[2]}} END{print s+0}' /sys/fs/cgroup/io.stat 2>/dev/null)
oom1=$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events)
alive=1; [ -n "$bpid" ] && ! kill -0 $bpid 2>/dev/null && alive=0
echo "{\"tag\":\"T${tier}_${tag}\",\"disk_read_gib\":$(python3 -c "print(round(($rd1-$rd0)/2**30,2))"),\"oom_kills\":$((oom1-oom0)),\"balloon_alive\":$alive}" | tee -a results/bench.jsonl
for p in "${pids[@]}"; do kill $p; done; wait 2>/dev/null
