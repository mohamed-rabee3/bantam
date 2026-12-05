#!/usr/bin/env python3
"""E5.2 hot/cold mixed-precision experts: what would per-expert precision by usage buy on 4-6 GB GPUs?
Input: a llama-router-dump directory (router input x_L and router weight W_L per MoE layer, decode-order tokens).
1. usage skew: profile expert counts per layer on the first 70% of tokens; hot = the most used experts of each layer,
   cold = the least used. Report the routed weight mass these sets carry on the held-out last 30%.
2. cost: simulate the GPU MoE cache as a byte-budgeted global LRU (decode order, token-major, 8 experts per layer) with
   per-expert sizes from each variant's bpw; report hit rate, uploaded MiB per token (the PCIe traffic that bounds
   decode, progress.md §5.18/§5.20) and the RAM of all routed experts.
3. quality proxy: mean KLD of a mix ~ sum over expert sets of (routed mass share x whole-model KLD of that set's
   quant) using the measured UD-quant KLDs (§5.1). First-order only: assumes expert error is additive in routed mass
   and the trunk is the same.
usage: e52_sim.py rdump/ [--cache-mib 1967] [--max-tok 10240]"""
import argparse, os
from collections import OrderedDict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--cache-mib", type=float, nargs="+", default=[1967, 1200, 541])
ap.add_argument("--max-tok", type=int, default=10240)
a = ap.parse_args()

meta = dict(l.split(None, 1) for l in open(os.path.join(a.dir, "meta.txt")))
E, NE = int(meta["n_embd"]), int(meta["n_expert"])
layers = [int(x) for x in meta["layers"].split()]
layers = [il for il in layers if os.path.getsize(os.path.join(a.dir, f"x_{il}.f32")) >= 1024 * E * 4]
K = 8
N_EXPERT_ALL = 40 * NE  # routed experts in the model (the dump may skip the last layer, sizes are per expert)
# measured (§5.1): experts bpw and whole-model mean KLD vs BF16 of the unsloth UD quants
Q = {"UD-IQ1_M": (2.10, 0.1696), "UD-IQ2_XXS": (2.31, 0.1381), "UD-IQ2_M": (3.10, 0.0775), "UD-IQ4_XS": (4.33, 0.0387)}
PARAMS = 3 * E * 512  # gate + up + down of one expert (expert_feed_forward_length 512)

top, wts = {}, {}
for il in layers:
    x = np.fromfile(os.path.join(a.dir, f"x_{il}.f32"), dtype=np.float32).reshape(-1, E)[: a.max_tok]
    w = np.fromfile(os.path.join(a.dir, f"w_{il}.f32"), dtype=np.float32).reshape(NE, E)
    lg = x @ w.T
    t = np.argpartition(-lg, K, axis=1)[:, :K]
    l8 = np.take_along_axis(lg, t, 1)
    p = np.exp(l8 - l8.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    top[il], wts[il] = t, p
T = min(len(top[il]) for il in layers)
split = int(T * 0.7)
print(f"{len(layers)} MoE layers, {T} tokens (profile {split}, test {T - split})")

# 1. usage skew
rank = {}
for il in layers:
    cnt = np.bincount(top[il][:split].ravel(), minlength=NE)
    rank[il] = np.argsort(-cnt, kind="stable")  # most used first
def mass(frac, hot=True):
    n = int(round(NE * frac)); m = 0.0
    for il in layers:
        s = set(rank[il][:n]) if hot else set(rank[il][NE - n:])
        sel = np.isin(top[il][split:T], list(s))
        m += (wts[il][split:T] * sel).sum()
    return m / ((T - split) * len(layers))
print("routed weight mass (held-out) carried by the most used experts of each layer:")
for f in (0.05, 0.125, 0.25, 0.5):
    print(f"  top {f:5.1%}: {mass(f):.1%}   (uniform would be {f:.1%})")
print(f"  least used 50%: {mass(0.5, hot=False):.1%}")

# 2. + 3. variants
def variant(name, base, hot=None, cold=None):
    # hot = (frac, quant) for the most used experts, cold = (frac, quant) for the least used
    size = {}
    bpw_b = Q[base][0]
    for il in layers:
        sz = np.full(NE, bpw_b)
        if hot: sz[rank[il][: int(round(NE * hot[0]))]] = Q[hot[1]][0]
        if cold: sz[rank[il][NE - int(round(NE * cold[0])):]] = Q[cold[1]][0]
        size[il] = sz * PARAMS / 8 / 2**20  # MiB
    mean_bpw = np.mean([size[il].mean() for il in layers]) * 2**20 * 8 / PARAMS
    ram = mean_bpw * PARAMS * N_EXPERT_ALL / 8 / 2**30
    mh = mass(hot[0]) if hot else 0.0
    mc = mass(cold[0], hot=False) if cold else 0.0
    kld = mh * (Q[hot[1]][1] if hot else 0) + mc * (Q[cold[1]][1] if cold else 0) + (1 - mh - mc) * Q[base][1]
    out = []
    for budget in a.cache_mib:
        lru, used, hits, miss, up = OrderedDict(), 0.0, 0, 0, 0.0
        for t in range(T):
            for il in layers:
                for e in top[il][t]:
                    k = (il, int(e)); s = size[il][e]
                    if k in lru:
                        lru.move_to_end(k)
                        if t >= split: hits += 1
                        continue
                    if t >= split: miss += 1; up += s
                    lru[k] = s; used += s
                    while used > budget:
                        _, s0 = lru.popitem(last=False); used -= s0
        out.append(f"{hits / (hits + miss):5.1%} {up / (T - split):6.1f}")
    print(f"| {name:44s} | {mean_bpw:4.2f} | {ram:5.2f} | {kld:.4f} | " + " | ".join(out) + " |")

print("\n| variant | experts bpw | experts GiB | KLD proxy | " + " | ".join(f"cache {c:.0f} MiB: hit, MiB up/token" for c in a.cache_mib) + " |")
print("|---|---|---|---|" + "---|" * len(a.cache_mib))
variant("UD-IQ2_XXS (uniform)", "UD-IQ2_XXS")
variant("UD-IQ2_M (uniform)", "UD-IQ2_M")
variant("IQ2_XXS + hottest 12.5% at IQ4_XS", "UD-IQ2_XXS", hot=(0.125, "UD-IQ4_XS"))
variant("IQ2_XXS + hottest 25% at IQ4_XS", "UD-IQ2_XXS", hot=(0.25, "UD-IQ4_XS"))
variant("IQ2_XXS + hottest 25% at IQ2_M", "UD-IQ2_XXS", hot=(0.25, "UD-IQ2_M"))
variant("IQ2_XXS, coldest 50% at IQ1_M", "UD-IQ2_XXS", cold=(0.5, "UD-IQ1_M"))
variant("IQ2_M, coldest 50% at IQ2_XXS", "UD-IQ2_M", cold=(0.5, "UD-IQ2_XXS"))
variant("IQ2_M + hottest 25% at IQ4_XS", "UD-IQ2_M", hot=(0.25, "UD-IQ4_XS"))
