#!/usr/bin/env python3
"""Fit the router look-ahead maps B_{L+1} (ridge, logits_{L+1} ~ B_{L+1} x_L) on all router-dump tokens and write them
as a GGUF sidecar for LLAMA_MOE_CACHE_PREFETCH_MAP: tensors blk.<L+1>.ffn_gate_inp_pred.weight, F16 [n_embd, n_expert].
usage: pregate_export.py rdump/ OUT.gguf"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402

d, out = sys.argv[1:3]
meta = dict(l.split(None, 1) for l in open(os.path.join(d, "meta.txt")))
E, NE = int(meta["n_embd"]), int(meta["n_expert"])
layers = [int(x) for x in meta["layers"].split()]
layers = [il for il in layers if os.path.getsize(os.path.join(d, f"x_{il}.f32")) >= 1024 * E * 4]
X = lambda il: np.fromfile(os.path.join(d, f"x_{il}.f32"), dtype=np.float32).reshape(-1, E)
W = lambda il: np.fromfile(os.path.join(d, f"w_{il}.f32"), dtype=np.float32).reshape(NE, E)
w = gguf.GGUFWriter(out, arch="moe-prefetch-map")
w.add_uint32("prefetch_map.n_embd", E); w.add_uint32("prefetch_map.n_expert", NE)
for a, b in zip(layers, layers[1:]):
    if b != a + 1:
        continue
    xa, xb = X(a), X(b)
    T = min(len(xa), len(xb)); xa = xa[:T].astype(np.float64)
    lg = (xb[:T] @ W(b).T).astype(np.float64)
    lam = 1e-2 * np.trace(xa.T @ xa) / E
    B = np.linalg.solve(xa.T @ xa + lam * np.eye(E), xa.T @ lg)  # [E, NE]
    w.add_tensor(f"blk.{b}.ffn_gate_inp_pred.weight", np.ascontiguousarray(B.T.astype(np.float16)))  # numpy [NE, E] = ggml ne [E, NE]
    print(f"layer {b} from {a}: {T} tokens", flush=True)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
