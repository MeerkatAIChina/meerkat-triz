#!/usr/bin/env python3
"""closeout_batch2.py — 批 2 专家裁决回收分析 + GRPO 入库（金标扩容方案 §六质量门）。

输入：专家回填的 `专家裁决包_OA批2_50_回填.xlsx`（N 列判定 / O、P 列改后参数 / Q 备注）
产出：
  1. 质量门统计：接受率 (yes+改)/50 ≥85%？、完全一致率、分歧条清单
  2. v6 特征对照：#39 九条的裁决分布、双值四条的备选采纳率、「手段→结果」备注统计
  3. 入库（接受条 = yes + 改）：
     gold_oa_batch2_train.jsonl（80%）/ gold_oa_batch2_test.jsonl（20%，G1 测试协议）
     格式沿用 gold_oa_batch1_*.jsonl 契约（task/background/ground_truth/metadata）
  4. BATCH2_CLOSEOUT.md 草稿（接受率、系统性修正规律留专家回填后补充 §二）

用法：
  python3 m8_gold/closeout_batch2.py --filled m8_gold/专家裁决包_OA批2_50_回填.xlsx
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import openpyxl

M8 = Path(__file__).resolve().parent

PROMPT_TMPL = (
    "你是 TRIZ 技术矛盾分析专家。以下是专利审查意见（Office Action）中审查员的驳回论述片段。\n"
    "请分析其中隐含的技术矛盾（想改善什么方面，却随之恶化了什么方面），"
    "用 39 个工程参数的编号回答。"
)


def load_machine_rows():
    rows = []
    for f in ["oa_batch2_v6_retry_annotated.jsonl", "oa_batch2_v6_topup_annotated.jsonl"]:
        for line in open(M8 / f, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return [r for r in rows if r["qc_valid_pair"]][:50]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filled", required=True, help="专家回填的 xlsx 路径")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    machine = load_machine_rows()
    by_app = {r["patentApplicationNumber"] + "|" + str(r["position"]): r for r in machine}

    wb = openpyxl.load_workbook(args.filled)
    ws = wb["OA金标批2"]

    verdicts = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        (seq, appno, rtype, gau, title, context,
         m_imp, m_imp_alt, m_wor, m_wor_alt, evidence, reason, conf,
         verdict, fix_imp, fix_wor, note) = row
        verdicts.append({
            "seq": seq, "appno": str(appno), "gau": str(gau),
            "m_imp": m_imp, "m_imp_alt": m_imp_alt,
            "m_wor": m_wor, "m_wor_alt": m_wor_alt,
            "evidence": evidence, "conf": conf,
            "verdict": (verdict or "").strip().lower() if verdict else "",
            "fix_imp": fix_imp, "fix_wor": fix_wor, "note": (note or "").strip(),
        })

    n = len(verdicts)
    blank = [v for v in verdicts if not v["verdict"]]
    yes = [v for v in verdicts if v["verdict"] == "yes"]
    fix = [v for v in verdicts if v["verdict"] == "改"]
    no = [v for v in verdicts if v["verdict"] == "no"]
    other = [v for v in verdicts if v["verdict"] and v["verdict"] not in ("yes", "no", "改")]

    print(f"=== 批 2 回收统计（{n} 条）===")
    print(f"yes {len(yes)}（{len(yes)/n:.0%}）| 改 {len(fix)}（{len(fix)/n:.0%}）| no {len(no)}（{len(no)/n:.0%}）| 空白 {len(blank)} | 异常值 {len(other)}")
    accepted = len(yes) + len(fix)
    acc = accepted / n
    print(f"接受率 (yes+改) = {accepted}/{n} = {acc:.0%} | 质量门 ≥85%：{'✅ 过' if acc >= 0.85 else '❌ 未过'}")
    print(f"完全一致率（yes）= {len(yes)/n:.0%}（批 1：45%）")

    # ---- v6 特征对照 ----
    print("\n=== v6 特征对照 ===")
    n39 = [v for v in verdicts if 39 in (v["m_imp"], v["m_wor"])]
    n39_acc = sum(1 for v in n39 if v["verdict"] in ("yes", "改"))
    if n39:
        print(f"#39 使用 {len(n39)} 条：接受 {n39_acc}（{n39_acc/len(n39):.0%}）")
    else:
        print("#39 使用 0 条")
    alt_rows = [v for v in verdicts if v["m_imp_alt"] or v["m_wor_alt"]]
    alt_adopt = sum(1 for v in alt_rows
                    if v["verdict"] == "改" and (v["fix_imp"] == v["m_imp_alt"] or v["fix_wor"] == v["m_wor_alt"]))
    print(f"双值犹豫 {len(alt_rows)} 条：备选被采纳 {alt_adopt} 条")
    means_notes = [v for v in verdicts if "手段" in (v["note"] or "")]
    print(f"「手段→结果」备注 {len(means_notes)} 条（v6 规则 2 待压制的错误模式）")

    # ---- 分歧/否决清单 ----
    if no:
        print("\n=== no 条清单（归因用）===")
        for v in no:
            print(f"  seq{v['seq']} app{v['appno']} machine=({v['m_imp']},{v['m_wor']}) note={v['note'][:60]}")

    # ---- 入库 ----
    intake = []
    for v in yes + fix:
        key = None
        # 用申请号在机器标注里找回全字段（裁决包 context 有截断，入库用全量）
        cands = [k for k in by_app if k.startswith(v["appno"] + "|")]
        src = by_app[cands[0]] if cands else None
        if v["verdict"] == "改" and v["fix_imp"] and v["fix_wor"]:
            gt = {"improving_parameter": int(v["fix_imp"]), "worsening_parameter": int(v["fix_wor"])}
        else:
            if src is None:
                continue
            gt = {"improving_parameter": src["improving_parameter"], "worsening_parameter": src["worsening_parameter"]}
        intake.append({
            "task": "contradiction",
            "prompt": PROMPT_TMPL,
            "background": (src["context"] if src else "")[:2000],
            "ground_truth": gt,
            "metadata": {
                "source": "oa_gold_batch2",
                "appno": v["appno"], "gau": v["gau"],
                "verdict": v["verdict"],
                "evidence": (src.get("evidence") if src else "") or "",
            },
        })

    rng = random.Random(args.seed)
    rng.shuffle(intake)
    n_test = max(1, round(len(intake) * 0.2))
    test, train = intake[:n_test], intake[n_test:]
    for name, part in [("gold_oa_batch2_train.jsonl", train), ("gold_oa_batch2_test.jsonl", test)]:
        with open(M8 / name, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n=== 入库 ===")
    print(f"train {len(train)} -> gold_oa_batch2_train.jsonl | test {len(test)} -> gold_oa_batch2_test.jsonl")
    print(f"金标池累计：225 + 26（批1）+ {len(intake)}（批2）= {225 + 26 + len(intake)}")


if __name__ == "__main__":
    main()
