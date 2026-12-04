#!/usr/bin/env python3
"""silver_capture.py — 银标验证归因：小样本全量留证（含原始回答）。

16 条银标 × 2 臂，保存原始回答文本，供解析失败/参数风格/方向颠倒归因。
workers=2（生产 LoRA 并发纪律：≤2）。断点续跑。
"""
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import os

import requests

API = os.environ.get("ANNOTATE_API", "http://localhost:8888/v1")
ARMS = ["Meerkat-TRIZ-v1-Qwen3.6-35B-A3B", "Meerkat-TRIZ-mix60"]
HERE = Path(__file__).resolve().parent
SILVER = HERE / "s1_silver_v1.jsonl"
OUT = HERE / "silver_capture.jsonl"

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


def gen(model, context):
    for _ in range(2):
        try:
            r = requests.post(f"{API}/chat/completions", json={
                "model": model, "messages": [{"role": "user", "content": PROMPT.format(context=context[:2500])}],
                "temperature": 0.1, "max_tokens": 6000}, timeout=600)
            msg = r.json()["choices"][0]["message"]
            return (msg.get("content") or "").strip(), (msg.get("reasoning") or "")
        except Exception as e:
            print(f"  [gen-retry] {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(10)
    print("  [gen-FAIL] 两次都失败", flush=True)
    return "", ""


def main():
    rows = [json.loads(l) for l in open(SILVER, encoding="utf-8") if l.strip()]
    random.Random(42).shuffle(rows)
    rows = rows[:16]

    done = set()
    if OUT.exists():
        done = {(json.loads(l)["idx"], json.loads(l)["arm"]) for l in open(OUT, encoding="utf-8") if l.strip()}
    out = open(OUT, "a", encoding="utf-8")

    def work(item):
        i, r = item
        results = {}
        for arm in ARMS:
            if (i, arm) in done:
                continue
            content, reasoning = gen(arm, r["context"])
            full = content or reasoning
            ip, wp = parse_pair(content) if content else parse_pair(reasoning[-1500:])
            results[arm] = {"content": content[:2000], "reasoning_tail": reasoning[-800:],
                            "pred": [ip, wp]}
        return i, r, results

    todo = [(i, r) for i, r in enumerate(rows)]
    with ThreadPoolExecutor(max_workers=1) as ex:
        futs = [ex.submit(work, t) for t in todo]
        for fu in as_completed(futs):
            i, r, results = fu.result()
            for arm, res in results.items():
                gt = [r["improving_parameter"], r["worsening_parameter"]]
                pred = res["pred"]
                sc = 1.0 if pred == gt else 0.4 if (pred[0] == gt[0] or pred[1] == gt[1]) else 0.0
                out.write(json.dumps({"idx": i, "arm": arm, "gt": gt, "pred": pred,
                                      "score": sc, "content": res["content"],
                                      "reasoning_tail": res["reasoning_tail"]},
                                     ensure_ascii=False) + "\n")
            out.flush()
            print(f"row {i} done", flush=True)
    out.close()
    print("capture done →", OUT)


if __name__ == "__main__":
    main()
