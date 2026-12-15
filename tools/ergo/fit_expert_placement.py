"""Topic 054: per-layer greedy expert placement from topic 053's real-text routing counts (gsm8k train text).
Writes {layer prefix: [[experts of rank 0], ..., [experts of rank 7]]} and prints the fitted and contiguous max/mean."""
import json
import statistics as st
import sys
from collections import defaultdict

src, dst = sys.argv[1], sys.argv[2]
R = 8
tot = defaultdict(lambda: None)
for line in open(src):
    r = json.loads(line)
    if r["tag"] not in ("prefill-real", "c64-real"):
        continue
    c = r["counts"]
    tot[r["layer"]] = c if tot[r["layer"]] is None else [a + b for a, b in zip(tot[r["layer"]], c)]
table, before, after = {}, [], []
for layer, counts in sorted(tot.items()):
    E = len(counts); L = E // R
    order = sorted(range(E), key=lambda e: -counts[e])
    loads, held = [0] * R, [[] for _ in range(R)]
    for e in order:
        r = min((r for r in range(R) if len(held[r]) < L), key=lambda r: loads[r])
        held[r].append(e); loads[r] += counts[e]
    table[layer] = [sorted(h) for h in held]
    mean = sum(counts) / R
    before.append(max(sum(counts[r * L:(r + 1) * L]) for r in range(R)) / mean)
    after.append(max(loads) / mean)
json.dump(table, open(dst, "w"))
print(f"layers {len(table)} fitted max/mean median {st.median(before):.3f} -> {st.median(after):.3f}")
