#!/usr/bin/env python3
"""sample_batch2_spark.py — batch2 候选取样（在 spark-855a 上运行，相对路径版）。

OA 池随机取 50 条：GAU 分桶（每桶最多 2 条，不足放宽到 4），排除 batch1 已用 key。
按 BATCH1_CLOSEOUT §五：批次 50 条，从 OA 池随机取（不再置信度排序）。
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

M8 = Path.home() / "m8_gold"
POOL = M8 / "pool_full_merged.jsonl"
BATCH1_FILES = [
    "oa_wave2_annotated.jsonl", "oa_wave3_annotated.jsonl", "oa_wave4_annotated.jsonl",
    "oa_103_v4_40.jsonl", "oa_103_v5_annotated.jsonl", "oa_103_v5nulls_annotated.jsonl",
    "oa_annotated_tech84.jsonl", "oa_103_v4_annotated.jsonl",
]

used = set()
for f in BATCH1_FILES:
    p = M8 / f
    if p.exists():
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                used.add(d["patentApplicationNumber"] + "|" + str(d["position"]))
print(f"排除 batch1 已用 key：{len(used)}", file=sys.stderr)

rng = random.Random(20261203)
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
if len(picked) < 50:
    have = {d["patentApplicationNumber"] + "|" + str(d["position"]) for d in picked}
    for k in keys:
        for d in buckets[k][2:]:
            key = d["patentApplicationNumber"] + "|" + str(d["position"])
            if key not in have:
                picked.append(d)
                have.add(key)
            if len(picked) >= 50:
                break
        if len(picked) >= 50:
            break

picked = picked[:50]
rng.shuffle(picked)

out = M8 / "pool_batch2_50.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for d in picked:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

gau_dist = defaultdict(int)
for d in picked:
    gau_dist[d.get("groupArtUnitNumber", "?")] += 1
print(f"取样 {len(picked)} 条 -> {out}")
print(f"GAU 覆盖 {len(gau_dist)} 个")
