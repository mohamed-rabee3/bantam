#!/usr/bin/env python3
"""E4: long-context benchmark against a running llama-server.
Builds a ~N-token wikitext document with 3 hidden passcodes (at 10%, 50%, 90% depth), then
  1) asks for the passcodes (non-thinking, 48 tokens): prefill speed + needle retrieval (E4.3)
  2) re-uses the cached document (cache_prompt) and generates 256 tokens: decode speed at depth (E4.2)
usage: longctx.py --url http://127.0.0.1:8080 --tokens 32768
"""
import argparse, json, os, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--tokens", type=int, default=32768)
ap.add_argument("--chars-per-token", type=float, default=4.0)
ap.add_argument("--gen", type=int, default=256)
ap.add_argument("--dump", default="", help="write the answer and the generated essay to this JSON file (greedy-equivalence checks)")
a = ap.parse_args()

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "prefill.txt")).read()
n_chars = int(a.tokens * a.chars_per_token)
text = (src * (n_chars // len(src) + 1))[:n_chars]
rng = random.Random(a.tokens)
codes = {c: rng.randint(100000, 999999) for c in ("red", "green", "blue")}
for frac, c in zip((0.9, 0.5, 0.1), ("blue", "green", "red")):  # insert from the back so earlier offsets stay valid
    pos = text.rfind("\n", 0, int(len(text) * frac)) + 1
    text = text[:pos] + f"The secret passcode for the {c} door is {codes[c]}.\n" + text[pos:]


def chat(prompt, ntok):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": ntok, "temperature": 0.0, "cache_prompt": True,
            "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=43200) as r:
        d = json.loads(r.read())
    return d, time.time() - t0


doc = "Read the following document carefully.\n\n" + text + "\n\n"
d1, w1 = chat(doc + "Question: what are the secret passcodes for the red, green and blue doors? Answer with just the three numbers, in that order.", 96)
ans = d1["choices"][0]["message"]["content"]
found = sum(str(v) in ans for v in codes.values())
t1 = d1["timings"]
d2, w2 = chat(doc + "Now write a long, detailed essay about the main topics of the document.", a.gen)
t2 = d2["timings"]
if a.dump:
    json.dump({"answer": ans, "essay": d2["choices"][0]["message"]["content"]}, open(a.dump, "w"))
print(json.dumps({"ctx_tokens": t1["prompt_n"] + t1.get("cache_n", 0), "pp": round(t1["prompt_per_second"], 1), "pp_wall_s": round(w1, 1),
                  "needles_found": found, "answer": ans[:120], "tg_at_depth": round(t2["predicted_per_second"], 2),
                  "tg_n": t2["predicted_n"], "reprocessed_n": t2["prompt_n"]}))
