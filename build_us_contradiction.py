#!/usr/bin/env python3
"""
美国专利 → 技术矛盾 RLVR 准备 (深层任务, 利用英文说明书全文)。

核心: 从说明书「BACKGROUND」段落提取技术矛盾(改善参数+恶化参数),
映射到 TRIZ 39 工程参数。这是阶段5「现代矛盾矩阵反推」的原料。

输出两种:
  1. 待标注数据 (extract 模式): {patent_id, title, background} → 供 LLM 标注
  2. 标注后样本 (annotate 模式, 需 vLLM): {task:contradiction, prompt, ground_truth}

用法:
  # 1. 提取背景技术 (无需 LLM)
  python3 build_us_contradiction.py --csv <年.csv> --mode extract --out bg.jsonl
  # 2. LLM 标注 (需 vLLM)
  python3 build_us_contradiction.py --bg bg.jsonl --mode annotate --api ... --out contradiction.jsonl
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile

csv.field_size_limit(sys.maxsize)

# 39 工程参数 (标注用)
PARAMS_39 = "1.运动物体的重量 2.静止物体的重量 3.运动物体的长度 4.静止物体的长度 5.运动物体的面积 6.静止物体的面积 7.运动物体的体积 8.静止物体的体积 9.速度 10.力 11.应力或压力 12.形状 13.结构的稳定性 14.强度 15.运动物体作用时间 16.静止物体作用时间 17.温度 18.光照强度 19.运动物体的能量 20.静止物体的能量 21.功率 22.能量损失 23.物质损失 24.信息损失 25.时间损失 26.物质或事物的数量 27.可靠性 28.测试精度 29.制造精度 30.作用于物体的有害因素 31.物体产生的有害因素 32.可制造性 33.可操作性 34.可维修性 35.适应性及多用性 36.装置的复杂性 37.监控与测试的困难程度 38.自动化程度 39.生产率"


def _parse_title(raw):
    """[{'文本': 'Fixing device', '语言': 'en', '截断': False}] → 'Fixing device'"""
    if not raw:
        return ""
    try:
        import ast
        items = ast.literal_eval(raw)
        if items and isinstance(items[0], dict):
            return items[0].get("文本", "")[:100]
    except Exception:
        pass
    m = re.search(r"'文本':\s*'([^']*)'", raw)
    return m.group(1)[:100] if m else raw[:100]


def parse_description(raw):
    """[{'文本': '...' (截断无闭合) → 说明书全文"""
    if not raw or not raw.startswith("[{'文本': '"):
        return ""
    txt = raw[len("[{'文本': '"):]
    txt = txt.replace("\\n", "\n").replace("\\'", "'").replace("\\\\", "\\")
    return txt


def extract_background(desc):
    """从说明书全文提取 BACKGROUND 段落。"""
    b = desc.find("BACKGROUND")
    if b < 0:
        return ""
    # 背景技术结束于 SUMMARY / DETAILED DESCRIPTION / BRIEF DESCRIPTION
    end_markers = []
    for kw in ["SUMMARY OF THE", "DETAILED DESCRIPTION", "BRIEF DESCRIPTION"]:
        p = desc.find(kw, b + 1)
        if p > 0:
            end_markers.append(p)
    end = min(end_markers) if end_markers else min(len(desc), b + 3000)
    return desc[b:end].strip()


def read_patents_from_zip(zip_path, csv_name, limit=None):
    """流式读 zip 里的 CSV, 提取背景技术。"""
    out = []
    z = zipfile.ZipFile(zip_path)
    with z.open(csv_name) as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        header = next(r)
        for row in r:
            d = dict(zip(header, row))
            desc = parse_description(d.get("本地化专利说明", ""))
            bg = extract_background(desc)
            if not bg or len(bg) < 50:
                continue
            out.append({
                "patent_id": d.get("专利公开编号", ""),
                "title": _parse_title(d.get("本地化标题", "")),
                "background": bg[:2000],
            })
            if limit and len(out) >= limit:
                break
    return out


def annotate_one(api, model, item, params_39):
    prompt = f"""你是 TRIZ 技术矛盾标注专家。以下是 39 个工程参数：

{params_39}

给定专利的背景技术（描述现有技术的缺陷），提取技术矛盾：
- 改善参数：现有技术想解决/改善的问题对应的工程参数编号
- 恶化参数：现有方案随之恶化的工程参数编号

背景技术：
{item['background']}

请只输出 JSON：{{"improving_parameter": 编号, "worsening_parameter": 编号}}
若无明确技术矛盾，输出 {{"improving_parameter": null, "worsening_parameter": null}}"""
    import requests
    resp = requests.post(f"{api}/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1, "max_tokens": 100,
    }, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="美国专利 CSV (或 zip 内的 csv 名)")
    ap.add_argument("--zip", default="/home/chinux/jupyterlab/meerkatai/data/us_patents/output_US.zip")
    ap.add_argument("--mode", choices=["extract", "annotate"], required=True)
    ap.add_argument("--bg", help="待标注数据 JSONL (annotate 模式)")
    ap.add_argument("--api", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default="Qwen3.6-35B-A3B-NVFP4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.mode == "extract":
        items = read_patents_from_zip(args.zip, args.csv, args.limit)
        with open(args.out, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"[extract] {len(items)} 条背景技术 → {args.out}")
    else:
        items = [json.loads(l) for l in open(args.bg, encoding="utf-8")]
        out = open(args.out, "w", encoding="utf-8")
        done = 0
        for it in items:
            try:
                text = annotate_one(args.api, args.model, it, PARAMS_39)
                m = re.search(r"\{[^{}]*\}", text)
                gt = json.loads(m.group(0)) if m else {}
            except Exception as e:
                gt = {}
                print(f"  标注失败: {e}", flush=True)
            if gt.get("improving_parameter") and gt.get("worsening_parameter"):
                out.write(json.dumps({
                    "task": "contradiction",
                    "prompt": it["background"],
                    "ground_truth": {"improving_parameter": gt["improving_parameter"],
                                     "worsening_parameter": gt["worsening_parameter"]},
                    "metadata": {"patent_id": it["patent_id"], "title": it["title"]},
                }, ensure_ascii=False) + "\n")
            done += 1
            if done % 50 == 0:
                print(f"  已标注 {done}/{len(items)}", flush=True)
        out.close()
        print(f"[annotate] → {args.out}")


if __name__ == "__main__":
    main()
