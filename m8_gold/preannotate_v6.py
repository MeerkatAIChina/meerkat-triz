#!/usr/bin/env python3
"""preannotate_v6.py — 金标扩容 batch2：OA 候选预标注（prompt v6）+ 自动质检。

v6 相对 v5 的三处修正（来源：BATCH1_CLOSEOUT.md §二，专家 40 条裁决的系统性规律）：
  ① 结果 vs 手段：改善参数取「达到的结果」而非「手段」（机器常把手段当改善；
     例：提升切割效能是结果，形成锐角是手段）
  ② #39 豁免：黑名单不再一棍子打死 #39——「效能/产能类结果」语境下 #39 合法
     （seq 7/19/33/35 专家频繁用 #39）；黑名单 = 原集合 - {39}
  ③ 犹豫双值契约：允许 improving/worsening 附带 _alt 备选参数（如 #14 强度 vs
     #27 可靠性语义重叠），主参数必填，_alt 可选（1-39 或 null）

自动质检（沿用 v5 四件套，黑名单集合同步更新）：
  ① evidence 必须是 context 的逐字子串
  ② 万能参数黑名单（#25/#27/#33/#35/#36/#37，v6 起 #39 移出黑名单）
  ③ null 率统计（null = 无明确矛盾，合法结果）
  ④ 机器置信度 = evidence 命中 && 非黑名单 && 非 null

模型：生产 8888 的 Meerkat-TRIZ-mix60（标注预算 ≥3000 token，PILOT_LOG 教训）
用法（本地 Mac，API-only，生产服务并发 ≤3 —— SOP）：
  python3 m8_gold/preannotate_v6.py --candidates m8_gold/pool_batch2_400.jsonl \
      --out m8_gold/oa_batch2_v6_annotated.jsonl --workers 3
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

API = os.environ.get("ANNOTATE_API", "http://localhost:8888/v1")
MODEL = os.environ.get("ANNOTATE_MODEL", "Meerkat-TRIZ-mix60")
# v6：#39 移出黑名单（专家裁决证明效能/产能类结果合法）
BLACKLIST = {25, 27, 33, 35, 36, 37}

PARAMS_39 = "1.运动物体的重量 2.静止物体的重量 3.运动物体的长度 4.静止物体的长度 5.运动物体的面积 6.静止物体的面积 7.运动物体的体积 8.静止物体的体积 9.速度 10.力 11.应力或压力 12.形状 13.结构的稳定性 14.强度 15.运动物体作用时间 16.静止物体作用时间 17.温度 18.光照强度 19.运动物体的能量 20.静止物体的能量 21.功率 22.能量损失 23.物质损失 24.信息损失 25.时间损失 26.物质或事物的数量 27.可靠性 28.测试精度 29.制造精度 30.作用于物体的有害因素 31.物体产生的有害因素 32.可制造性 33.可操作性 34.可维修性 35.适应性及多用性 36.装置的复杂性 37.监控与测试的困难程度 38.自动化程度 39.生产率"

PROMPT = """你是 TRIZ 技术矛盾分析专家。以下是 39 个工程参数（编号+名称，只允许用 1-39 的编号）：

{params}

阅读下面美国专利审查意见中审查员的 §{rtype} 驳回论述。审查员主张将现有技术组合是显而易见的（或指出了技术缺陷）。
请分析：**这种组合（或该发明要解决的问题本身）隐含什么技术矛盾**——想改善哪个方面（improving_parameter），却随之恶化哪个方面（worsening_parameter）？从发明意图或组合副作用推断均可。

标注规则（v6）：
1. 参数编号必须在 1-39 之间；优先具体物理参数（重量、长度、面积、体积、速度、力、应力、形状、结构稳定性、强度、温度、光照强度、能量、功率、数量、精度、可制造性、有害因素等）。
2. 【结果 vs 手段】改善参数应取**达到的结果**，而非**实现的手段**。例：「提升切割效能/效率」是结果（按语境落在 #39 生产率、#9 速度或 #21 功率），「形成锐角」只是手段（#12 形状，不应作为改善参数）。手段类参数仅在手段本身就是目的时才可标注。
3. 【黑名单】避免抽象参数 #25时间损失、#27可靠性、#33可操作性、#35适应性及多用性、#36装置的复杂性、#37监控与测试困难，除非原文明确提到这些方面的冲突。【#39 豁免】#39生产率不在黑名单内：当改善目标是效能/产能/产出类结果（throughput、productivity、efficiency、rate 等）时，#39 是合法且优先的选择。
4. evidence 字段必须是从原文【逐字摘录】的一句话（不得改写、不得翻译），作为矛盾的直接依据。
5. 确实无法找到可支撑的矛盾映射时，两个参数才填 null（不要硬凑）；判 null 时 reason 必填——一句话说明判空理由（如"纯程序性驳回，无技术内容"），供专家复核。
6. 区分运动系与静止系参数：半导体、结构件、装置部件等都是静止物体（用 #2/#4/#6/#8/#16/#20 等），不要给它们配运动系参数（#1/#3/#15/#19 等）。
7. 【犹豫双值】若你在两个参数间犹豫（例如 #14 强度 vs #27 可靠性 这类语义重叠对），主参数填更贴近原文的一个，并可在 improving_alt / worsening_alt 给出备选编号；没有犹豫则 _alt 填 null。

审查意见片段（§{rtype} 驳回）：
{context}

只输出 JSON：{{"improving_parameter": <1-39 或 null>, "worsening_parameter": <1-39 或 null>, "improving_alt": <1-39 或 null>, "worsening_alt": <1-39 或 null>, "evidence": "<原文逐字依据 或 null>", "reason": "<一句话推断逻辑 或 null>"}}"""


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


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
            # 生产栈 reasoning-parser：思考进 reasoning，答案在 content；思考烧预算时从 reasoning 尾部找 JSON
            text = (msg.get("content") or "").strip() or (msg.get("reasoning") or "")
            j = parse_json(text)
            ip, wp, ev = j.get("improving_parameter"), j.get("worsening_parameter"), j.get("evidence")
            break
        except Exception:
            time.sleep(5)
    # 自动质检
    ev_ok = bool(ev) and ev in rec["context"]
    blacklisted = bool({ip, wp} & BLACKLIST) if (ip or wp) else False
    valid = isinstance(ip, int) and isinstance(wp, int) and 1 <= ip <= 39 and 1 <= wp <= 39
    confidence = "high" if (valid and ev_ok and not blacklisted) else \
                 "mid" if (valid and (ev_ok or not blacklisted)) else "low"
    return {**rec, "improving_parameter": ip, "worsening_parameter": wp,
            "improving_alt": j.get("improving_alt"), "worsening_alt": j.get("worsening_alt"),
            "evidence": ev, "reason": j.get("reason"), "qc_evidence_verbatim": ev_ok,
            "qc_blacklist_param": blacklisted, "qc_valid_pair": valid,
            "confidence": confidence, "prompt_version": "v6"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)  # SOP：生产服务批量标注并发 ≤3
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.candidates, encoding="utf-8") if l.strip()]
    done = set()
    if Path(args.out).exists():
        done = {json.loads(l)["patentApplicationNumber"] + str(json.loads(l)["position"])
                for l in open(args.out, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["patentApplicationNumber"] + str(r["position"]) not in done]
    print(f"预标注 {len(todo)}/{len(rows)}（断点续跑，prompt v6）", flush=True)

    n = 0
    with open(args.out, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(annotate_one, r): r for r in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            n += 1
            if n % 10 == 0:
                print(f"  {n}/{len(todo)}", flush=True)

    all_rows = [json.loads(l) for l in open(args.out, encoding="utf-8") if l.strip()]
    valid = sum(1 for r in all_rows if r["qc_valid_pair"])
    ev_ok = sum(1 for r in all_rows if r["qc_evidence_verbatim"])
    black = sum(1 for r in all_rows if r["qc_blacklist_param"])
    high = sum(1 for r in all_rows if r["confidence"] == "high")
    n39 = sum(1 for r in all_rows if 39 in (r["improving_parameter"], r["worsening_parameter"]))
    alts = sum(1 for r in all_rows if r.get("improving_alt") or r.get("worsening_alt"))
    print(f"\n=== 质检汇总（{len(all_rows)} 条，prompt v6）===")
    print(f"有效参数对 {valid}（{valid/len(all_rows):.0%}）| 证据逐字 {ev_ok} | 黑名单命中 {black} | 高置信 {high}")
    print(f"#39 使用 {n39} 条 | 双值犹豫 {alts} 条")


if __name__ == "__main__":
    main()
