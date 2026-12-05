#!/usr/bin/env python3
"""E5.3 router look-ahead (pre-gating) study on llama-router-dump output.
For each MoE layer L+d, how many of its actual top-8 experts can be predicted from the router input of layer L
(available ~1 layer of compute earlier -> time to prefetch the experts over PCIe)?
predictors:  same    : top-k of W_{L+d} x_L                      (no training)
             lsq     : top-k of B_{L+d} x_L, B fit by ridge least squares to the logits W_{L+d} x_{L+d} on the first 70% tokens
             prevtok : the experts layer L+d used for the previous token (what an LRU cache exploits), k = 8 only
reports mean recall of the true top-8 at prefetch budgets k = 8, 12, 16, 24, on the last 30% tokens.
usage: pregate.py rdump/ [--d 1]
"""
import sys, os, json, argparse
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--d", type=int, default=1); ap.add_argument("--max-tok", type=int, default=10240)
a = ap.parse_args()
meta = dict(l.split(None, 1) for l in open(os.path.join(a.dir, "meta.txt")))
E, NE = int(meta["n_embd"]), int(meta["n_expert"])
layers = [int(x) for x in meta["layers"].split()]
layers = [il for il in layers if os.path.getsize(os.path.join(a.dir, f"x_{il}.f32")) >= 1024 * E * 4]  # the last layer only computes output rows
K = 8
ks = [8, 12, 16, 24]


def X(il):
    x = np.fromfile(os.path.join(a.dir, f"x_{il}.f32"), dtype=np.float32).reshape(-1, E)
    return x[: a.max_tok]


def W(il):
    return np.fromfile(os.path.join(a.dir, f"w_{il}.f32"), dtype=np.float32).reshape(NE, E)


def topk(logits, k):
    return np.argpartition(-logits, k - 1, axis=1)[:, :k]


def recall(pred, true):
    # pred [T, k], true [T, 8]: mean fraction of true experts contained in pred
    hit = (pred[:, :, None] == true[:, None, :]).any(axis=1)
    return float(hit.mean())


rows = []
for i in range(len(layers) - a.d):
    L, L2 = layers[i], layers[i + a.d]
    x, x2, w2 = X(L), X(L2), W(L2)
    T = min(len(x), len(x2)); x, x2 = x[:T], x2[:T]
    true_logits = x2 @ w2.T
    true = topk(true_logits, K)
    n_tr = int(T * 0.7)
    te = slice(n_tr, T)
    r = {"layer": L2, "from": L}
    same = x[te] @ w2.T
    for k in ks:
        r[f"same@{k}"] = round(recall(topk(same, k), true[te]), 3)
    # ridge least squares B: [E, NE] so that x B ~ true_logits
    xtr = x[:n_tr].astype(np.float64)
    lam = 1e-2 * np.trace(xtr.T @ xtr) / E
    B = np.linalg.solve(xtr.T @ xtr + lam * np.eye(E), xtr.T @ true_logits[:n_tr].astype(np.float64))
    pred = x[te] @ B.astype(np.float32)
    for k in ks:
        r[f"lsq@{k}"] = round(recall(topk(pred, k), true[te]), 3)
    tt = true[te]
    r["prevtok@8"] = round(recall(tt[:-1], tt[1:]), 3)
    rows.append(r)
    print(json.dumps(r), flush=True)

avg = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0] if k not in ("layer", "from")}
print("MEAN", json.dumps(avg))
