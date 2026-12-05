#!/usr/bin/env python3
"""F2 go/no-go: llama.cpp's ClassLRU MoE cache + router look-ahead prefetch + a PCIe/compute timeline model.

Routing and predictor inputs come from llama-router-dump (x_L, W_L per MoE layer). True experts = top-8 of W_L x_L.
Predictor for layer L+1 from the router input of layer L:  untrained W_{L+1} x_L,  or a ridge map B_{L+1} x_L fit on
the first half of the tokens. The simulation runs on the second half in decode order.

Cache: Python replica of llama.cpp's ClassLRU (scripts/moe-cache-tune.py). Prefetched experts are inserted without a
"use" (they keep their CRF, a new key gets class 0 and age 0) and never evict the experts layer L just selected.

Timeline per layer (one HtoD link, FIFO; one GPU stream):
  router L done at R -> demand uploads of L on the link -> experts of L start when the demand uploads AND the
  prefetch issued at layer L-1 are done (event wait) -> c_exp -> c_pre (attention/GDN of L+1) + gap -> router L+1.
  The prefetch for L+1 is queued on the link right after the demand uploads of L.
usage: prefetch_sim.py rdump/ --quant NAME:SLOTS:UPLOAD_US:LAYER_MS [...] --k 0,2,4,8,12,16 [--pred untrained,learned]
"""
import argparse, importlib.util, json, os
import numpy as np

spec = importlib.util.spec_from_file_location("tune", os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe-cache-tune.py"))
tune = importlib.util.module_from_spec(spec); spec.loader.exec_module(tune)

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--quant", nargs="+", required=True, help="NAME:SLOTS:UPLOAD_US_PER_EXPERT:GPU_MS_PER_LAYER")
ap.add_argument("--k", default="0,2,4,8,12,16")
ap.add_argument("--pred", default="untrained,learned")
ap.add_argument("--tokens", type=int, default=2500)
ap.add_argument("--warm", type=int, default=300)
ap.add_argument("--exp-frac", type=float, default=0.35, help="share of the per-layer GPU time spent in the routed experts")
a = ap.parse_args()

meta = dict(l.split(None, 1) for l in open(os.path.join(a.dir, "meta.txt")))
E, NE = int(meta["n_embd"]), int(meta["n_expert"])
layers = [int(x) for x in meta["layers"].split()]
layers = [il for il in layers if os.path.getsize(os.path.join(a.dir, f"x_{il}.f32")) >= 1024 * E * 4]
X = {il: np.fromfile(os.path.join(a.dir, f"x_{il}.f32"), dtype=np.float32).reshape(-1, E) for il in layers}
T = min(len(x) for x in X.values()); half = T // 2
W = {il: np.fromfile(os.path.join(a.dir, f"w_{il}.f32"), dtype=np.float32).reshape(NE, E) for il in layers}
sl = slice(half, min(T, half + a.tokens))
kmax = 16
true, preds = {}, {"untrained": {}, "learned": {}}
for i, il in enumerate(layers):
    lg = X[il][:T] @ W[il].T
    true[il] = np.argsort(-lg[sl], axis=1)[:, :8]
    if i == 0:
        continue
    xprev = X[layers[i - 1]]
    preds["untrained"][il] = np.argsort(-(xprev[sl] @ W[il].T), axis=1)[:, :kmax]
    xp = xprev[:half].astype(np.float64)
    lam = 1e-2 * np.trace(xp.T @ xp) / E
    B = np.linalg.solve(xp.T @ xp + lam * np.eye(E), xp.T @ lg[:half].astype(np.float64)).astype(np.float32)
    preds["learned"][il] = np.argsort(-(xprev[sl] @ B), axis=1)[:, :kmax]
n = true[layers[0]].shape[0]
print(f"# layers {len(layers)}, simulated tokens {n} (warm-up {a.warm})", flush=True)


def prefetch(c, il_cur, il_next, experts):
    """insert the experts of il_next that are not cached; returns how many were uploaded"""
    slots = c.slot_map[il_next]
    up = 0
    for e in experts:
        e = int(e)
        if slots[e] < c.n_slots:
            continue
        s = c.victim(il_cur)  # protects the experts il_cur just selected
        key = c.key_of[s]
        if key >= 0:
            c.slot_map[key // c.n_expert][key % c.n_expert] = c.n_slots
        else:
            c.n_filled += 1
        key = il_next * c.n_expert + e
        c.key_of[s] = key
        slots[e] = s
        if key not in c.last_use:
            c.last_use[key] = c.clock[il_next]
        c.move(s, c.class_of(key) if c.crf.get(key, 0.0) > 0 else 0)
        up += 1
    return up


def run(slots, k, pred, up_us, layer_ms):
    c = tune.ClassLRU(layers, NE, slots)
    c_exp = layer_ms * a.exp_frac; c_rest = layer_ms - c_exp
    up = up_us / 1000.0
    dem = pre = 0; t_link = t = 0.0; t0 = None; pend = 0.0
    for tok in range(n):
        if tok == a.warm:
            t0 = t; dem = pre = 0
        for i, il in enumerate(layers):
            R = t
            d, _ = c.plan(il, [int(e) for e in true[il][tok]], 8, 0, lambda m: 0)
            dem += d
            t_link = max(t_link, R) + d * up
            start = max(R, t_link if d else R, pend)
            if k and i + 1 < len(layers):
                p = prefetch(c, il, layers[i + 1], preds[pred][layers[i + 1]][tok][:k])
                pre += p
                t_link = max(t_link, R) + p * up
                pend = t_link
            t = start + c_exp + c_rest
    m = n - a.warm
    return dem / m, pre / m, (t - t0) / m


for q in a.quant:
    name, slots, up_us, layer_ms = q.split(":"); slots = int(slots); up_us = float(up_us); layer_ms = float(layer_ms)
    base = None
    for pred in a.pred.split(","):
        for k in [int(x) for x in a.k.split(",")]:
            if k == 0 and base is not None:
                continue
            d, p, ms = run(slots, k, pred, up_us, layer_ms)
            if k == 0:
                base = ms
            print(json.dumps({"quant": name, "slots": slots, "pred": pred if k else "-", "k": k, "demand/tok": round(d, 1),
                              "prefetch/tok": round(p, 1), "ms/tok": round(ms, 2), "tok/s": round(1000 / ms, 1),
                              "gain": f"{100 * (base / ms - 1):+.1f}%"}), flush=True)
