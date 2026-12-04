#!/usr/bin/env python3
"""sample_batch2_topup.py — batch2 补采样（spark-855a）：再取 N 条候选，排除所有已用 key。

排除 = batch1 已用 + batch2 首轮 50 条。GAU 分桶策略同首轮（每桶最多 2 条）。
用法：python3 sample_batch2_topup.py --n 150 --out pool_batch2_topup.jsonl
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--out", default="pool_batch2_topup.jsonl")
args = ap.parse_args()

M8 = Path.home() / "m8_gold"
POOL = M8 / "pool_full_merged.jsonl"
EXCLUDE_FILES = [
    "oa_wave2_annotated.jsonl", "oa_wave3_annotated.jsonl", "oa_wave4_annotated.jsonl",
    "oa_103_v4_40.jsonl", "oa_103_v5_annotated.jsonl", "oa_103_v5nulls_annotated.jsonl",
    "oa_annotated_tech84.jsonl", "oa_103_v4_annotated.jsonl",
    "pool_batch2_50.jsonl", "oa_batch2_v6_annotated.jsonl",
]

used = set()
for f in EXCLUDE_FILES:
    p = M8 / f
    if p.exists():
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                used.add(d["patentApplicationNumber"] + "|" + str(d["position"]))
print(f"排除已用 key：{len(used)}", file=sys.stderr)

rng = random.Random(20261203 + args.n)  # 与首轮不同的 seed，避免重复抽样序列
buckets = defaultdict(list)
with open(POOL, encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        d = json.loads(line)
        key = d["patentApplicationNumber"] + "|" + str(d["position"])
        if key in used:
            continue
        buckets[d.get("groupArtUnitNumber", "?")].append(d)

keys = sorted(buckets)
rng.shuffle(keys)
picked = []
for k in keys:
    pool = buckets[k]
    rng.shuffle(pool)
    picked.extend(pool[:2])
if len(picked) < args.n:
    have = {d["patentApplicationNumber"] + "|" + str(d["position"]) for d in picked}
    for k in keys:
        for d in buckets[k][2:]:
            key = d["patentApplicationNumber"] + "|" + str(d["position"])
            if key not in have:
                picked.append(d)
                have.add(key)
            if len(picked) >= args.n:
                break
        if len(picked) >= args.n:
            break

picked = picked[:args.n]
rng.shuffle(picked)

out = M8 / args.out
with open(out, "w", encoding="utf-8") as f:
    for d in picked:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

gau_dist = defaultdict(int)
for d in picked:
    gau_dist[d.get("groupArtUnitNumber", "?")] += 1
print(f"补采样 {len(picked)} 条 -> {out}")
print(f"GAU 覆盖 {len(gau_dist)} 个")
