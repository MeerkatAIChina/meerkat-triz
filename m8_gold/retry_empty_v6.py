#!/usr/bin/env python3
"""retry_empty_v6.py — batch2：对纯空输出条（思考烧预算、content 为空）以 6000 预算重标。

依据：BATCH1_CLOSEOUT §六「思考模型预算 ≥6000 token」协议；
      PILOT_LOG「首轮 null 不能当最终答案」——batch1 v5.1 同款翻转（34 条重标翻转 8 条）。
只重标「纯空输出」条（ip/wp/ev 全 None 且无 reason），已有结果（有效或主动判空）不动。
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

import os
API = os.environ.get("ANNOTATE_API", "http://localhost:8888/v1")
MODEL = os.environ.get("ANNOTATE_MODEL", "Meerkat-TRIZ-mix60")
BLACKLIST = {25, 27, 33, 35, 36, 37}

from preannotate_v6 import PROMPT, PARAMS_39, parse_json

M8 = Path(__file__).resolve().parent
SRC = M8 / "oa_batch2_v6_annotated.jsonl"
OUT = M8 / "oa_batch2_v6_retry_annotated.jsonl"


def annotate_one(rec):
    prompt = PROMPT.format(params=PARAMS_39, rtype=rec["rejection_type"], context=rec["context"][:2500])
    j = {}
    ip = wp = ev = None
    for _ in range(2):
        try:
            r = requests.post(f"{API}/chat/completions", json={
                "model": MODEL, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1, "max_tokens": 6000}, timeout=300)
            msg = r.json()["choices"][0]["message"]
            text = (msg.get("content") or "").strip() or (msg.get("reasoning") or "")
            j = parse_json(text)
            ip, wp, ev = j.get("improving_parameter"), j.get("worsening_parameter"), j.get("evidence")
            break
        except Exception:
            time.sleep(5)
    ev_ok = bool(ev) and ev in rec["context"]
    blacklisted = bool({ip, wp} & BLACKLIST) if (ip or wp) else False
    valid = isinstance(ip, int) and isinstance(wp, int) and 1 <= ip <= 39 and 1 <= wp <= 39
    confidence = "high" if (valid and ev_ok and not blacklisted) else \
                 "mid" if (valid and (ev_ok or not blacklisted)) else "low"
    return {**rec, "improving_parameter": ip, "worsening_parameter": wp,
            "improving_alt": j.get("improving_alt"), "worsening_alt": j.get("worsening_alt"),
            "evidence": ev, "reason": j.get("reason"), "qc_evidence_verbatim": ev_ok,
            "qc_blacklist_param": blacklisted, "qc_valid_pair": valid,
            "confidence": confidence, "prompt_version": "v6-retry6000"}


rows = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
empty = [r for r in rows
         if r["improving_parameter"] is None and r["worsening_parameter"] is None
         and r["evidence"] is None and not (r.get("reason") or "").strip()]
keep = [r for r in rows if r not in empty]
print(f"总 {len(rows)}：保留 {len(keep)}，重标 {len(empty)}（预算 6000）", flush=True)

retried = []
with ThreadPoolExecutor(max_workers=3) as ex:
    futs = {ex.submit(annotate_one, r): r for r in empty}
    for i, fut in enumerate(as_completed(futs), 1):
        retried.append(fut.result())
        if i % 10 == 0:
            print(f"  {i}/{len(empty)}", flush=True)

all_rows = keep + retried
with open(OUT, "w", encoding="utf-8") as f:
    for r in all_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

flip = sum(1 for r in retried if r["qc_valid_pair"])
still_empty = sum(1 for r in retried
                  if r["improving_parameter"] is None and r["worsening_parameter"] is None
                  and not (r.get("reason") or "").strip())
declared = len(retried) - flip - still_empty
total_valid = sum(1 for r in all_rows if r["qc_valid_pair"])
print(f"\n=== 重标汇总 ===")
print(f"翻转有效 {flip} / 主动判空（带 reason）{declared} / 仍空输出 {still_empty}")
print(f"全量有效 {total_valid}（{total_valid/len(all_rows):.0%}）-> {OUT}")
