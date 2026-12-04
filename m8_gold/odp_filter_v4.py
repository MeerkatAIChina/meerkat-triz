#!/usr/bin/env python3
"""odp_filter_v4.py — 金标扩容：绕开位置指针，直接正则切 §103 驳回专属段。

前三版教训（留证见 m8_gold/PILOT_LOG.md）：
  v1 固定窗口 → 落在程序性文本；v2 全局首个技术标记 → 串到下一条驳回；
  v3 段隔离 → 发现根本问题：ODP 位置指针与 oaText 对齐不可靠（3 条实测 2 条错位）。

v4：不依赖 position，直接在 oaText 里找 "rejected under 35 U.S.C. 103" 段头，
截取段头 → 下一个驳回/程序段头（或 4000 字符截断），段内含组合推理标记才收。
"""
import argparse
import glob
import json
import os
import random
import re
import zipfile
from collections import Counter, defaultdict

OA_DIR = os.path.expanduser("~/jupyterlab/meerkatai/data/external/odp/office_actions")
REJ_103 = re.compile(r"rejected under 35 U\.S\.C\.\s*103", re.I)
SECTION_BREAK = re.compile(
    r"(?:claims? [\d, ()\-]+ (?:is |are )?rejected)|(?:objection to the drawing)|"
    r"(?:response to arguments)|(?:conclusion)|(?:allowable subject matter)", re.I)
TECH = re.compile(r"would have been obvious|motivation to combine|in view of|teaches|discloses", re.I)
MIN_LEN, MAX_LEN = 600, 4000


def iter_103_sections(zp):
    zname = os.path.basename(zp)
    z = zipfile.ZipFile(zp)
    for name in z.namelist():
        with z.open(name) as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                oa = rec.get("oaText") or ""
                for m in REJ_103.finditer(oa):
                    # 段起点回退到 "Claims X-Y are"（如果在附近）
                    start = m.start()
                    back = oa.rfind("Claims", max(0, start - 200), start)
                    if back >= 0:
                        start = back
                    nxt = SECTION_BREAK.search(oa, m.end())
                    end = nxt.start() if nxt else start + MAX_LEN
                    seg = oa[start: min(end, start + MAX_LEN)]
                    if len(seg) < MIN_LEN or not TECH.search(seg):
                        continue
                    yield {
                        "patentApplicationNumber": rec.get("patentApplicationNumber"),
                        "rejection_type": "103",
                        "position": start,
                        "context": seg,
                        "groupArtUnitNumber": str(rec.get("groupArtUnitNumber", "")),
                        "inventionTitle": rec.get("inventionTitle", ""),
                        "source_zip": zname,
                        "oa_date": rec.get("submissionDate", ""),
                    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", required=True)
    ap.add_argument("--sample", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    zips = []
    for w in args.weeks.split(","):
        zips += glob.glob(os.path.join(OA_DIR, f"*{w.strip()}*.zip"))
    zips = sorted(set(zips))

    rows, seen = [], set()
    for zp in zips:
        for c in iter_103_sections(zp):
            key = (c["patentApplicationNumber"], c["context"][:80])
            if key in seen:
                continue
            seen.add(key)
            rows.append(c)
    print(f"§103 技术段候选: {len(rows)}", flush=True)

    buckets = defaultdict(list)
    random.Random(args.seed).shuffle(rows)
    for r in rows:
        buckets[r["groupArtUnitNumber"]].append(r)
    picked, keys = [], sorted(buckets, key=lambda k: -len(buckets[k]))
    i = 0
    while len(picked) < args.sample and any(buckets[k] for k in keys):
        k = keys[i % len(keys)]
        if buckets[k]:
            picked.append(buckets[k].pop())
        i += 1

    with open(args.out, "w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = sorted(len(r["context"]) for r in picked)
    print(f"输出 {len(picked)} → {args.out} | 段长中位 {lens[len(lens)//2] if lens else 0} | GAU 覆盖 {len(set(r['groupArtUnitNumber'] for r in picked))}", flush=True)


if __name__ == "__main__":
    main()
