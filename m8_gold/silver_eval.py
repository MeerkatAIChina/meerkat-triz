#!/usr/bin/env python3
"""silver_eval.py — S1 银标轨验证跑：两已知臂（v5a / mix_a60）在银标上的分差。

银标行 = OA §103 段 + 机器高置信标注（improving/worsening 参数对）。
打分（简化规则，与 trizbench 半对口径对齐）：
  双中 = 1.0 | 中单 = 0.4 | 全错/null = 0 | 方向颠倒 = 0
用法：python3 m8_gold/silver_eval.py [--n 100] [--workers 2]
输出：m8_gold/silver_eval_report.md
"""
import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

API = os.environ.get("ANNOTATE_API", "http://localhost:8888/v1")
ARMS = ["Meerkat-TRIZ-v1-Qwen3.6-35B-A3B", "Meerkat-TRIZ-mix60"]
SILVER = Path(__file__).parent / "s1_silver_v1.jsonl"

PROMPT = """你是 TRIZ 技术矛盾分析专家。以下是 39 个工程参数（编号+名称，只允许用 1-39）：

1.运动物体的重量 2.静止物体的重量 3.运动物体的长度 4.静止物体的长度 5.运动物体的面积 6.静止物体的面积 7.运动物体的体积 8.静止物体的体积 9.速度 10.力 11.应力或压力 12.形状 13.结构的稳定性 14.强度 15.运动物体作用时间 16.静止物体作用时间 17.温度 18.光照强度 19.运动物体的能量 20.静止物体的能量 21.功率 22.能量损失 23.物质损失 24.信息损失 25.时间损失 26.物质或事物的数量 27.可靠性 28.测试精度 29.制造精度 30.作用于物体的有害因素 31.物体产生的有害因素 32.可制造性 33.可操作性 34.可维修性 35.适应性及多用性 36.装置的复杂性 37.监控与测试的困难程度 38.自动化程度 39.生产率

阅读以下美国专利审查意见片段，分析其中隐含的技术矛盾（想改善什么、随之恶化什么）。
只输出 JSON：{{"improving_parameter": <1-39 或 null>, "worsening_parameter": <1-39 或 null>}}

片段：
{context}"""


def parse_pair(text):
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None, None
    try:
        j = json.loads(m.group(0))
        return j.get("improving_parameter"), j.get("worsening_parameter")
    except json.JSONDecodeError:
        return None, None


def score(pred_ip, pred_wp, gt_ip, gt_wp):
    if pred_ip == gt_ip and pred_wp == gt_wp:
        return 1.0
    if pred_ip == gt_ip or pred_wp == gt_wp:
        return 0.4
    return 0.0


def gen(model, context):
    for _ in range(2):
        try:
            r = requests.post(f"{API}/chat/completions", json={
                "model": model, "messages": [{"role": "user", "content": PROMPT.format(context=context[:2500])}],
                "temperature": 0.1, "max_tokens": 2500}, timeout=240)
            msg = r.json()["choices"][0]["message"]
            return (msg.get("content") or "").strip() or (msg.get("reasoning") or "")
        except Exception:
            time.sleep(10)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(SILVER, encoding="utf-8") if l.strip()]
    random.Random(42).shuffle(rows)
    rows = rows[: args.n]

    cache_path = Path(__file__).parent / "silver_eval_cache.jsonl"
    done = set()
    if cache_path.exists():
        done = {(json.loads(l)["arm"], json.loads(l)["idx"]) for l in open(cache_path, encoding="utf-8") if l.strip()}
    cache = open(cache_path, "a", encoding="utf-8")
    results = {arm: {} for arm in ARMS}
    # 先读缓存
    if cache_path.exists():
        for l in open(cache_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                results[r["arm"]][r["idx"]] = r["score"]
    for arm in ARMS:
        def work(item):
            i, r = item
            text = gen(arm, r["context"])
            ip, wp = parse_pair(text)
            return i, score(ip, wp, r["improving_parameter"], r["worsening_parameter"])
        todo = [(i, r) for i, r in enumerate(rows) if (arm, i) not in done]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, t) for t in todo]
            for fu in as_completed(futs):
                i, sc = fu.result()
                results[arm][i] = sc
                cache.write(json.dumps({"arm": arm, "idx": i, "score": sc}) + "\n")
                cache.flush()
        got = [results[arm][i] for i in range(len(rows)) if i in results[arm]]
        print(f"{arm}: {sum(got)/len(got):.3f}（n={len(got)}）", flush=True)
    cache.close()

    a = [results[ARMS[0]][i] for i in sorted(results[ARMS[0]])]
    b = [results[ARMS[1]][i] for i in sorted(results[ARMS[1]])]
    a = [results[ARMS[0]][i] for i in sorted(results[ARMS[0]]) if i in results[ARMS[1]]]
    b = [results[ARMS[1]][i] for i in sorted(results[ARMS[1]]) if i in results[ARMS[0]]]
    if not a or not b or len(a) != len(b):
        print("结果未齐，续跑直到两臂条数一致"); return
    diff = sum(y - x for x, y in zip(a, b)) / len(a)
    lines = [
        "# S1 银标轨验证跑", "",
        f"> n={len(a)}（银标 v1 抽样，seed42），简化规则打分（双中 1.0 / 中单 0.4 / 全错 0）", "",
        "| 臂 | 银标均分 |", "|---|---|",
        f"| v5a | {sum(a)/len(a):.3f}（n={len(a)}）|",
        f"| mix_a60 | {sum(b)/len(b):.3f}（n={len(b)}）|", "",
        f"配对均差（mix60 − v5a）：**{diff:+.3f}**",
        "",
        "解读：mix_a60 在结构化抽取任务上应显著领先（它带 m5 的 0.0968 金标能力）；",
        "若分差 ≈0 或为负，银标轨的区分度存疑，需回查标注质量。",
    ]
    out = Path(__file__).parent / "silver_eval_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
