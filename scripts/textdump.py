#!/usr/bin/env python3
"""Greedy (temp 0) completions of the bench prompts, saved to results/text_<TIERTAG>.json: to check that an engine change
leaves the output token-identical. Prints one JSON line (decode speed + a hash of the texts) for run_bench.sh."""
import argparse, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import PROMPTS, chat  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8080"); ap.add_argument("--ntok", type=int, default=384)
a = ap.parse_args()
out, tps = {}, []
for cls, (effort, prompts) in PROMPTS.items():
    d = chat(a.url, prompts[0], effort, a.ntok)
    m = d["choices"][0]["message"]
    out[cls] = (m.get("reasoning_content") or "") + "\n----\n" + (m.get("content") or "")
    tps.append(d["timings"]["predicted_per_second"])
tag = os.environ.get("TIERTAG", "x")
json.dump(out, open(f"results/text_{tag}.json", "w"), indent=1)
print(json.dumps({"tg_mean": round(sum(tps) / len(tps), 2), "tg": [round(x, 2) for x in tps],
                  "text_sha": hashlib.sha1(json.dumps(out, sort_keys=True).encode()).hexdigest()[:12]}))
