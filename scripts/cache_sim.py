#!/usr/bin/env python3
"""E5.1/E5.3 offline MoE-cache policy study on llama.cpp routing traces (LLAMA_MOE_CACHE_TRACE).

Replays the decode records (ubatch <= 32 tokens) of a test trace through several replacement policies with the
same slot budget as llama.cpp's --moe-cache-mib, and reports the experts uploaded per token (share 0).
  classlru : llama.cpp's policy (Python replica from scripts/moe-cache-tune.py)
  lru      : global LRU over (layer, expert)
  lfu<H>   : evict the lowest decayed frequency, half-life H tokens
  static   : top-N (layer, expert) by calibration-trace frequency pinned, every other expert uploaded and dropped
  hyb<F>   : fraction F of slots static (calibration), the rest LRU
  opt      : Belady with bypass (offline optimum, needs the future) -- upper bound for any policy
usage: cache_sim.py CALIB.mct TEST.mct --mib 600,1000,1400,1800 [--policies ...] [--skip 256]
"""
import argparse, heapq, importlib.util, json, os, sys
from collections import Counter, OrderedDict

spec = importlib.util.spec_from_file_location("tune", os.path.join(os.path.dirname(__file__), "..", "llama.cpp", "scripts", "moe-cache-tune.py"))
tune = importlib.util.module_from_spec(spec); spec.loader.exec_module(tune)
MAX_BATCH = tune.MAX_BATCH


def decode_records(trace, skip):
    """[(token_index, il, uniq_experts)] of the decode records after `skip` decode tokens, in order"""
    _, _, _, records = trace
    first = min(il for il, _, _ in records)
    out, tok = [], -1
    for il, n_used, ids in records:
        n = len(ids) // n_used
        if n > MAX_BATCH:
            continue
        if il == first:
            tok += n
        out.append((tok, il, n, list(dict.fromkeys(ids))))
    t0 = skip
    return out, t0


def n_slots(trace, mib):
    _, n_used, groups, _ = trace
    assert len(groups) == 1, "one GPU expected"
    return tune.n_slots_of(groups[0], mib, 0, n_used)


def run_classlru(trace, slots, recs, t0):
    g = trace[2][0]
    c = tune.ClassLRU(g.layers, g.n_expert, slots)
    up = 0
    for tok, il, n, uniq in recs:
        # ClassLRU.plan needs the full id list only for the CPU share (share 0 here) and n_tokens for the clock
        fill, _ = c.plan(il, uniq + [uniq[-1]] * (n * trace[1] - len(uniq)), trace[1], 0, lambda m: 0)
        if tok >= t0:
            up += fill
    return up


def run_lru(trace, slots, recs, t0):
    g = trace[2][0]; cache = OrderedDict(); up = 0
    for tok, il, n, uniq in recs:
        keys = [il * g.n_expert + e for e in uniq]
        for k in keys:
            if k in cache:
                cache.move_to_end(k)
        for k in keys:
            if k not in cache:
                if tok >= t0: up += 1
                if len(cache) >= slots:
                    # evict the LRU key that is not selected now
                    for v in cache:
                        if v not in keys:
                            del cache[v]; break
                cache[k] = 1
    return up


def run_lfu(trace, slots, recs, t0, half):
    g = trace[2][0]; score = {}; last = {}; cache = set(); up = 0; heap = []
    for tok, il, n, uniq in recs:
        keys = [il * g.n_expert + e for e in uniq]
        for k in keys:
            s = score.get(k, 0.0) * 2 ** (-(tok - last.get(k, tok)) / half) + 1.0
            score[k] = s; last[k] = tok
            # heap key: log-score normalised to time 0 -> comparable across time without re-decay
            if k in cache:
                heapq.heappush(heap, (s * 2 ** (tok / half), k))
        for k in keys:
            if k in cache:
                continue
            if tok >= t0: up += 1
            if len(cache) >= slots:
                keep = []
                while True:
                    v, k2 = heapq.heappop(heap)
                    if k2 not in cache or abs(v - score[k2] * 2 ** (last[k2] / half)) > 1e-6 * v:
                        continue  # stale entry
                    if k2 in keys:
                        keep.append((v, k2)); continue  # selected now, cannot be evicted
                    cache.discard(k2); break
                for e in keep:
                    heapq.heappush(heap, e)
            cache.add(k); heapq.heappush(heap, (score[k] * 2 ** (tok / half), k))
    return up


def static_set(calib, slots, layers=None):
    g = calib[2][0]; cnt = Counter()
    for tok, il, n, uniq in decode_records(calib, 0)[0]:
        if layers is None or il in layers:
            cnt.update(il * g.n_expert + e for e in uniq)
    return set(k for k, _ in cnt.most_common(slots))


def run_hybrid(trace, slots, recs, t0, calib, frac):
    g = trace[2][0]; ns = int(slots * frac); pinned = static_set(calib, ns, set(trace[2][0].layers)); dyn = slots - ns
    cache = OrderedDict(); up = 0
    for tok, il, n, uniq in recs:
        keys = [il * g.n_expert + e for e in uniq]
        for k in keys:
            if k in pinned:
                continue
            if k in cache:
                cache.move_to_end(k); continue
            if tok >= t0: up += 1
            if dyn <= 0:
                continue
            if len(cache) >= dyn:
                for v in cache:
                    if v not in keys:
                        del cache[v]; break
            cache[k] = 1
    return up


def run_opt(trace, slots, recs, t0):
    g = trace[2][0]
    acc = [(r, il * g.n_expert + e) for r, (tok, il, n, uniq) in enumerate(recs) for e in uniq]
    nxt = [0] * len(acc); seen = {}
    for i in range(len(acc) - 1, -1, -1):
        r, k = acc[i]; nxt[i] = seen.get(k, 10**12); seen[k] = r
    cache = {}; heap = []; up = 0; i = 0
    for r, (tok, il, n, uniq) in enumerate(recs):
        cur = set()
        while i < len(acc) and acc[i][0] == r:
            k = acc[i][1]; cur.add(k); nu = nxt[i]; i += 1
            if k not in cache:
                if tok >= t0: up += 1
                if len(cache) >= slots:
                    # bypass if this key is needed later than every cached key
                    while heap and (heap[0][1] not in cache or cache[heap[0][1]] != -heap[0][0]):
                        heapq.heappop(heap)
                    if heap and -heap[0][0] <= nu:
                        continue
                    keep = []
                    while True:
                        v, k2 = heapq.heappop(heap)
                        if k2 not in cache or cache[k2] != -v:
                            continue  # stale
                        if k2 in cur:
                            keep.append((v, k2)); continue
                        del cache[k2]; break
                    for e in keep:
                        heapq.heappush(heap, e)
            cache[k] = nu; heapq.heappush(heap, (-nu, k))
    return up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib"); ap.add_argument("test")
    ap.add_argument("--mib", default="600,1000,1400,1800")
    ap.add_argument("--policies", default="classlru,lru,lfu512,lfu4096,static,hyb0.5,opt")
    ap.add_argument("--skip", type=int, default=256, help="decode tokens of warm-up not counted")
    a = ap.parse_args()
    calib, test = tune.read_trace(a.calib), tune.read_trace(a.test)
    recs, t0 = decode_records(test, a.skip)
    ntok = recs[-1][0] + 1 - t0
    print(f"# test decode tokens counted: {ntok}; values = MiB uploaded per decode token (share 0)")
    _, n_used, groups, _ = test
    print("# groups:", [(len(g.layers), round(g.expert_bytes / 2**20, 3)) for g in groups])
    for mib in [int(x) for x in a.mib.split(",")]:
        row = {"mib": mib, "slots": []}
        mib_up = {}
        for g in groups:
            lay = set(g.layers)
            s = tune.n_slots_of(g, mib, 0, n_used)
            row["slots"].append(s)
            sub = (test[0], n_used, [g], test[3])
            rg = [r for r in recs if r[1] in lay]
            for p in a.policies.split(","):
                if s < n_used:
                    up = sum(len(r[3]) for r in rg if r[0] >= t0)
                elif p == "classlru": up = run_classlru(sub, s, rg, t0)
                elif p == "lru": up = run_lru(sub, s, rg, t0)
                elif p.startswith("lfu"): up = run_lfu(sub, s, rg, t0, float(p[3:]))
                elif p == "static": up = run_hybrid(sub, s, rg, t0, calib, 1.0)
                elif p.startswith("hyb"): up = run_hybrid(sub, s, rg, t0, calib, float(p[3:]))
                elif p == "opt": up = run_opt(sub, s, rg, t0)
                mib_up[p] = mib_up.get(p, 0.0) + up * g.expert_bytes / 2**20
        for p, v in mib_up.items():
            row[p] = round(v / ntok, 1)  # MiB uploaded per decode token
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
