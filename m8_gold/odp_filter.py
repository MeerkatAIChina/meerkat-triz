#!/usr/bin/env python3
"""odp_filter.py — 金标扩容流水线 §1：ODP §103/§112 候选筛选器。

按 [金标扩容方案](../../docs/金标扩容方案.md) §三：
  OA 周包 → rejections 类型过滤 §103/§112 → 位置指针截取缺陷上下文 → 候选池
  （§101/§102 弃用：客体/新颖性无矛盾语义）

输出候选字段（grpo 契约兼容的前体）：
  patentApplicationNumber / rejection_type(103|112) / position / context(±500) /
  groupArtUnitNumber(多样性分桶) / inventionTitle / source_zip / oa_date

用法（节点 A，纯 CPU，无 GPU 依赖）：
  python3 odp_filter.py --weeks 2024-12-22,2024-12-29 --per-type 200 --out oa_candidates.jsonl
  python3 odp_filter.py --weeks ... --per-type 200 --sample 200 --out oa_candidates_200.jsonl
"""
import argparse
import glob
import json
import os
import random
import zipfile
from collections import Counter, defaultdict

# 技术论述定位标记（§103 组合推理 / 公开内容论述）
import re as _re
TECH_MARKER = _re.compile(r"would have been obvious|motivation to combine|in view of|teaches|discloses", _re.I)
NEXT_REJ = _re.compile(r"(?:claims? [\d, ()]+ (?:is |are )?rejected)|(?:rejected under 35 U\.S\.C)", _re.I)

OA_DIR = os.path.expanduser("~/jupyterlab/meerkatai/data/external/odp/office_actions")
CTX_BEFORE, CTX_AFTER = 500, 700   # 位置指针上下文窗口（方案 §三.2：±500 字符，后段略长覆盖驳回论述）
MIN_CTX = 300                       # 窗口太短的记录弃用


def iter_candidates(zips, types_want=("103", "112")):
    for zp in zips:
        zname = os.path.basename(zp)
        try:
            z = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            print(f"[skip] 坏包 {zname}", flush=True)
            continue
        for name in z.namelist():
            with z.open(name) as f:
                for raw in f:
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    oa = rec.get("oaText") or ""
                    for rej in rec.get("rejections") or []:
                        t = str(rej.get("type", ""))
                        if not any(t.startswith(w) for w in types_want):
                            continue
                        try:
                            pos = int(rej.get("position", -1))
                        except (TypeError, ValueError):
                            continue
                        if pos < 0 or not oa:
                            continue
                        # 驳回专属段隔离：本驳回头 → 下一个驳回头（或 6000 字符截断），
                        # 再在段内定位技术论述锚点（前两版教训：固定窗口落程序文本，
                        # 全局首个标记会串到下一条驳回）
                        nxt = NEXT_REJ.search(oa, pos + 80)
                        seg_end = nxt.start() if nxt else pos + 6000
                        seg = oa[pos: min(seg_end, pos + 6000)]
                        m = TECH_MARKER.search(seg)
                        anchor_in_seg = m.start() if m else 0
                        a0 = max(0, anchor_in_seg - CTX_BEFORE)
                        ctx = seg[a0: anchor_in_seg + CTX_AFTER]
                        if len(ctx) < MIN_CTX:
                            continue
                        yield {
                            "patentApplicationNumber": rec.get("patentApplicationNumber"),
                            "rejection_type": "103" if t.startswith("103") else "112",
                            "position": pos,
                            "context": ctx,
                            "groupArtUnitNumber": str(rec.get("groupArtUnitNumber", "")),
                            "inventionTitle": rec.get("inventionTitle", ""),
                            "nationalClass": str(rec.get("nationalClass", "")),
                            "source_zip": zname,
                            "oa_date": rec.get("submissionDate", ""),
                        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", required=True, help="逗号分隔的周包日期，如 2024-12-22,2024-12-29")
    ap.add_argument("--per-type", type=int, default=0, help="每种驳回类型最多收集（0=不限）")
    ap.add_argument("--sample", type=int, default=0, help="GAU 分桶多样性抽样 N（0=不抽，全量输出）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    zips = []
    for w in args.weeks.split(","):
        zips += glob.glob(os.path.join(OA_DIR, f"*{w.strip()}*.zip"))
    zips = sorted(set(zips))
    print(f"周包: {len(zips)} 个", flush=True)

    cnt = Counter()
    out_rows = []
    for c in iter_candidates(zips):
        if args.per_type and cnt[c["rejection_type"]] >= args.per_type:
            continue
        cnt[c["rejection_type"]] += 1
        out_rows.append(c)
    print(f"候选: {dict(cnt)}（总计 {len(out_rows)}）", flush=True)

    if args.sample and len(out_rows) > args.sample:
        # GAU 分桶轮询抽样：避免单一技术领域偏置（方案 §五：现有 us_bg 已偏半导体的教训）
        buckets = defaultdict(list)
        random.Random(args.seed).shuffle(out_rows)
        for r in out_rows:
            buckets[r["groupArtUnitNumber"]].append(r)
        picked, keys = [], sorted(buckets, key=lambda k: -len(buckets[k]))
        i = 0
        while len(picked) < args.sample and any(buckets[k] for k in keys):
            k = keys[i % len(keys)]
            if buckets[k]:
                picked.append(buckets[k].pop())
            i += 1
        out_rows = picked
        print(f"抽样 {len(out_rows)}（覆盖 GAU {len(set(r['groupArtUnitNumber'] for r in out_rows))} 个）", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    types = Counter(r["rejection_type"] for r in out_rows)
    gaus = Counter(r["groupArtUnitNumber"] for r in out_rows)
    print(f"输出 {len(out_rows)} → {args.out}", flush=True)
    print(f"  类型分布: {dict(types)}", flush=True)
    print(f"  GAU 前 8: {gaus.most_common(8)}", flush=True)


if __name__ == "__main__":
    main()
