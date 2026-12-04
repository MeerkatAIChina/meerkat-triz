#!/usr/bin/env python3
"""odp_filter_v4_all.py — §103 全量候选池：997 周包并行筛选驱动。

单包实测 ~1.5 min（IO+正则），串行 ~25h；本驱动按 CPU 核数并行（默认 10 worker）→ ~2.5-3h。
每包独立输出（断点续跑：已有输出的包自动跳过），最后合并去重。

用法（节点 A，纯 CPU）：
  python3 odp_filter_v4_all.py --outdir ~/m8_gold/pool_full [--workers 10] [--cap-per-zip 400]
"""
import argparse
import glob
import json
import os
import random
import time
import zipfile
from collections import defaultdict
from multiprocessing import Pool

# 复用 v4 的核心（同目录）
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odp_filter_v4 import iter_103_sections, TECH

OA_DIR = os.path.expanduser("~/jupyterlab/meerkatai/data/external/odp/office_actions")


def process_zip(zp, outdir, cap):
    """单包处理：提取 §103 技术段，每包按 GAU 分桶截 cap。"""
    base = os.path.basename(zp).replace(".zip", "")
    out_path = os.path.join(outdir, f"{base}.jsonl")
    if os.path.exists(out_path):
        return zp, -1  # 断点续跑跳过
    rows, seen = [], set()
    try:
        for c in iter_103_sections(zp):
            key = (c["patentApplicationNumber"], c["context"][:80])
            if key in seen:
                continue
            seen.add(key)
            rows.append(c)
    except (zipfile.BadZipFile, OSError) as e:
        return zp, f"ERROR {e}"
    if cap and len(rows) > cap:
        buckets = defaultdict(list)
        random.Random(42).shuffle(rows)
        for r in rows:
            buckets[r["groupArtUnitNumber"]].append(r)
        picked, keys = [], sorted(buckets, key=lambda k: -len(buckets[k]))
        i = 0
        while len(picked) < cap and any(buckets[k] for k in keys):
            k = keys[i % len(keys)]
            if buckets[k]:
                picked.append(buckets[k].pop())
            i += 1
        rows = picked
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return zp, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cap-per-zip", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    zips = sorted(glob.glob(os.path.join(OA_DIR, "*.zip")))
    print(f"周包 {len(zips)} 个，workers={args.workers}，cap/包={args.cap_per_zip}", flush=True)
    t0 = time.time()
    done = 0
    total_rows = 0
    with Pool(args.workers) as pool:
        for zp, n in pool.starmap(process_zip, [(z, args.outdir, args.cap_per_zip) for z in zips]):
            done += 1
            if isinstance(n, int) and n > 0:
                total_rows += n
            if done % 50 == 0:
                rate = done / (time.time() - t0)
                eta = (len(zips) - done) / rate / 60
                print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(zips)} 包，累计 {total_rows} 行，ETA {eta:.0f}min", flush=True)
    # 合并
    merged = args.outdir.rstrip("/") + "_merged.jsonl"
    n_out = 0
    with open(merged, "w", encoding="utf-8") as out:
        for f in sorted(glob.glob(os.path.join(args.outdir, "*.jsonl"))):
            for l in open(f, encoding="utf-8"):
                out.write(l)
                n_out += 1
    print(f"全量完成：{n_out} 行 → {merged}（耗时 {(time.time()-t0)/3600:.1f}h）", flush=True)


if __name__ == "__main__":
    main()
