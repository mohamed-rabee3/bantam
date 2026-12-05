#!/usr/bin/env python3
"""Decode/prefill benchmark against a running llama-server (OpenAI chat endpoint, server timings).

Every rep uses a DIFFERENT prompt (so the MoE cache is not warmed by identical tokens); all reps are logged.
usage: bench.py --url http://127.0.0.1:8080 [--ntok 512] [--reps 2] [--prefill 4096] [--skip-think]
Prints one JSON line: per-class mean decode tok/s, each rep, prefill tok/s, MTP acceptance, cgroup throttling.
"""
import argparse, json, statistics, time, urllib.request, os

PROMPTS = {
    "prose": ("off", [
        "Write a long, detailed essay about the history of the printing press, its inventors, and its effects on religion, science and politics in early modern Europe.",
        "Write a long, detailed travel guide to Kyoto covering its history, temples, food, seasons and etiquette tips for first-time visitors.",
        "Write a long, detailed explanation of how the human immune system works, from innate immunity to antibodies, vaccines and autoimmune disease.",
    ]),
    "code": ("off", [
        "Write a complete, well-documented Python module implementing a red-black tree with insert, delete, search, min/max, successor and in-order traversal, plus unit tests using unittest.",
        "Write a complete TypeScript implementation of an LRU cache with TTL support, an event emitter for evictions, full JSDoc comments, and Jest tests.",
        "Write a complete C program that parses a CSV file into a dynamic array of structs, sorts it by a chosen column with qsort, and prints summary statistics. Include error handling.",
    ]),
    "think": ("high", [
        "A tank fills through pipe A in 6 hours and pipe B in 9 hours, and drains through pipe C in 12 hours. Starting empty with all three open, after 2 hours pipe B breaks. How long in total until the tank is full? Explain carefully.",
        "How many 5-digit positive integers have digits that sum to 20 and contain no zero digit? Explain carefully.",
        "Three friends split a bill. Alice pays 40% more than Bob, Carol pays 25 dollars less than Alice, and the total is 263 dollars. How much did each pay? Verify your answer.",
    ]),
}
WIKI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "prefill.txt")

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

TEMP = 0.0

def chat(base, prompt, effort, ntok):
    return post(base + "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}], "max_tokens": ntok, "temperature": TEMP, "seed": 1234,
        "cache_prompt": False, "chat_template_kwargs": {"reasoning_effort": effort, "enable_thinking": effort != "off"}})

def throttled_usec():
    try:
        for l in open("/sys/fs/cgroup/cpu.stat"):
            if l.startswith("throttled_usec"): return int(l.split()[1])
    except OSError: pass
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--ntok", type=int, default=512)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--prefill", type=int, default=4096, help="approx prompt tokens for prefill test, 0=skip")
    ap.add_argument("--skip-think", action="store_true")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (E3.4); 0 = greedy")
    a = ap.parse_args()
    global TEMP
    TEMP = a.temp
    out = {}
    thr0 = throttled_usec(); t0 = time.time()
    chat(a.url, "Write a detailed story about a lighthouse keeper who finds a message in a bottle.", "off", 384)  # warm-up: fills the MoE cache (not measured)
    for name, (effort, ps) in PROMPTS.items():
        if name == "think" and a.skip_think: continue
        tps, acc, ns = [], [], []
        for i in range(a.reps):
            t = chat(a.url, ps[i % len(ps)], effort, a.ntok)["timings"]
            tps.append(round(t["predicted_per_second"], 2)); ns.append(t["predicted_n"])
            if t.get("draft_n"): acc.append(t["draft_n_accepted"] / t["draft_n"])
        out[f"tg_{name}"] = round(statistics.mean(tps), 2)
        out[f"tg_{name}_reps"] = tps
        out[f"n_{name}"] = ns
        if acc: out[f"acc_{name}"] = round(statistics.mean(acc), 3)
    if a.prefill:
        text = open(WIKI).read()[: int(a.prefill * 4.2)]
        t = chat(a.url, "Summarize the following text in one sentence.\n\n" + text, "off", 1)["timings"]
        out["pp"] = round(t["prompt_per_second"], 1); out["pp_n"] = t["prompt_n"]
    out["throttled_s"] = round((throttled_usec() - thr0) / 1e6, 2)
    out["bench_wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(out))

if __name__ == "__main__":
    main()
