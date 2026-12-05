#!/bin/bash
# usage: run_bench.sh TAG BIN MODEL [server args...]
# env: BENCH_ARGS (extra bench.py args), CPUS (taskset cpu list), PORT (default 8181)
# Starts llama-server, waits, benches, records VRAM/RSS, appends JSON line to results/bench.jsonl.
cd "$(dirname "$0")/.."
tag=$1; bin=$2; model=$3; shift 3
port=${PORT:-$((8200 + RANDOM % 700))}
mkdir -p logs results
pre=""; [ -n "$CPUS" ] && pre="taskset -c $CPUS"
$pre $bin -m $model --host 127.0.0.1 --port $port --jinja -np 1 -lv 4 "$@" > logs/srv_$tag.log 2>&1 &
pid=$!; echo 1000 > /proc/$pid/oom_score_adj 2>/dev/null  # under tier emulation the model, not the RAM balloon, must be OOM-killed
t0=$(date +%s)
until curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q '"ok"'; do
  sleep 2
  if ! kill -0 $pid 2>/dev/null; then echo "{\"tag\":\"$tag\",\"error\":\"server died\"}" | tee -a results/bench.jsonl; tail -5 logs/srv_$tag.log; exit 1; fi
done
load_s=$(( $(date +%s) - t0 ))
res=$(python3 ${BENCH_SCRIPT:-scripts/bench.py} --url http://127.0.0.1:$port $BENCH_ARGS)
vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
rss=$(ps -o rss= -p $pid | awk '{printf "%.2f", $1/1048576}')
kill -INT $pid; for i in $(seq 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill $pid 2>/dev/null; wait $pid 2>/dev/null
mc=$(grep -oE "ubatch <= 8: hits = [0-9]+, misses = [0-9]+ \([0-9]+ on the CPU\), hit rate = [0-9.]+%, uploaded = [0-9.]+ MiB" logs/srv_$tag.log | tail -1)
line=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d.update(tag=sys.argv[2], vram_mib=int(sys.argv[3]), rss_gib=float(sys.argv[4]), load_s=int(sys.argv[5]), args=sys.argv[6], moe_cache=sys.argv[7]); print(json.dumps(d))" "$res" "$tag" "$vram" "$rss" "$load_s" "$*" "$mc")
echo "$line" | tee -a results/bench.jsonl
