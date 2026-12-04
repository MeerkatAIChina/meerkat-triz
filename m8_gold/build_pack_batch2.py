#!/usr/bin/env python3
"""build_pack_batch2.py — 生成 batch2 专家裁决包 xlsx（沿用 batch1 三页结构）。

Sheet1: 裁决表（50 条，含 v6 新增的双值 _alt 列）
Sheet2: 填表说明（v6 变更点说明）
Sheet3: 39 参数速查（含 #39 豁免提示）
"""
import json
import sys
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

M8 = Path(__file__).resolve().parent
# 合并：首轮（含 6000 预算翻转批）+ 补采样批
ANNOTATED_FILES = [
    M8 / "oa_batch2_v6_retry_annotated.jsonl",
    M8 / "oa_batch2_v6_topup_annotated.jsonl",
]
OUT = M8 / "专家裁决包_OA批2_50.xlsx"

PARAMS_39 = [
    (1, "运动物体的重量"), (2, "静止物体的重量"), (3, "运动物体的长度"), (4, "静止物体的长度"),
    (5, "运动物体的面积"), (6, "静止物体的面积"), (7, "运动物体的体积"), (8, "静止物体的体积"),
    (9, "速度"), (10, "力"), (11, "应力或压力"), (12, "形状"), (13, "结构的稳定性"), (14, "强度"),
    (15, "运动物体作用时间"), (16, "静止物体作用时间"), (17, "温度"), (18, "光照强度"),
    (19, "运动物体的能量"), (20, "静止物体的能量"), (21, "功率"), (22, "能量损失"),
    (23, "物质损失"), (24, "信息损失"), (25, "时间损失"), (26, "物质或事物的数量"),
    (27, "可靠性"), (28, "测试精度"), (29, "制造精度"), (30, "作用于物体的有害因素"),
    (31, "物体产生的有害因素"), (32, "可制造性"), (33, "可操作性"), (34, "可维修性"),
    (35, "适应性及多用性"), (36, "装置的复杂性"), (37, "监控与测试的困难程度"),
    (38, "自动化程度"), (39, "生产率"),
]

rows = []
for f in ANNOTATED_FILES:
    if f.exists():
        rows.extend(json.loads(l) for l in open(f, encoding="utf-8") if l.strip())
valid = [r for r in rows if r["qc_valid_pair"]]
null_rows = [r for r in rows if not r["qc_valid_pair"]]
print(f"输入 {len(rows)} 条：有效 {len(valid)}，判空 {len(null_rows)}")
# 取前 50 条有效（GAU 已分散，顺序保持取样随机性）
valid = valid[:50]

wb = openpyxl.Workbook()

# ---------- Sheet 1: 裁决表 ----------
ws = wb.active
ws.title = "OA金标批2"
headers = ["序号", "申请号", "驳回类型", "GAU", "发明名称", "审查意见片段",
           "机器-改善参数", "机器-改善备选", "机器-恶化参数", "机器-恶化备选",
           "机器-依据句(逐字)", "机器-推断逻辑", "机器置信度",
           "专家判定(yes/no/改)", "改后-改善参数", "改后-恶化参数", "备注"]
ws.append(headers)
hdr_fill = PatternFill(start_color="DDEBD8", end_color="DDEBD8", fill_type="solid")
for c in ws[1]:
    c.font = Font(bold=True)
    c.fill = hdr_fill

for i, r in enumerate(valid, 1):
    ws.append([
        i, r["patentApplicationNumber"], "§" + r["rejection_type"],
        r.get("groupArtUnitNumber", ""), (r.get("inventionTitle") or "")[:60],
        (r["context"] or "")[:350],
        r["improving_parameter"] if r["improving_parameter"] is not None else "",
        r.get("improving_alt") if r.get("improving_alt") is not None else "",
        r["worsening_parameter"] if r["worsening_parameter"] is not None else "",
        r.get("worsening_alt") if r.get("worsening_alt") is not None else "",
        (r.get("evidence") or "")[:200], (r.get("reason") or "")[:120],
        r["confidence"], "", "", "", "",
    ])

widths = {"A": 5, "B": 11, "C": 7, "D": 7, "E": 28, "F": 45, "G": 9, "H": 9,
          "I": 9, "J": 9, "K": 40, "L": 32, "M": 8, "N": 10, "O": 10, "P": 10, "Q": 18}
for col, w in widths.items():
    ws.column_dimensions[col].width = w
for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "A2"

# ---------- Sheet 2: 填表说明 ----------
ws2 = wb.create_sheet("填表说明")
guide = [
    "OA 金标批 2 · 专家填表说明（约 2-3 分钟/条，全表约 1.5-2.5 小时）",
    "",
    "【只需填三列】（N/O/P 列：专家判定、改后参数 + 备注列 Q）",
    "yes = 机器判对（参数对合理、依据句支撑得住）；no = 机器错（映射不对、硬凑、程序性驳回当技术矛盾）；",
    "改 = 方向对但编号不贴切 → 在 O/P 列填正确编号（查「39参数速查」页）。",
    "",
    "【v6 变更点（相对批 1）】",
    "1. 新增 H/J 两列「备选参数」：机器在两个参数间犹豫时给出主值+备选（如 #14 强度 vs #27 可靠性）。",
    "   若你认为备选对，直接在 O/P 列填备选编号即可，视为「改」。",
    "2. #39 生产率 不再默认可疑：效能/产能/产出类结果下 #39 合法（throughput/productivity/efficiency）。",
    "   请按语义判断是否贴切，而非看到 #39 就判 no。",
    "3. 机器已被告诫「结果 vs 手段」：改善参数应取达到的结果（如切割效能），而非手段（如形成锐角）。",
    "   若机器仍把手段当改善，请判「改」并在备注写「手段→结果」。",
    "",
    "【校准点】（沿用批 1 三自问 + 新一问）",
    "1. 改善/恶化方向对吗？（别把恶化当改善）",
    "2. 运动/静止分对了吗？（半导体、结构件是静止物体，别配 #1/#3/#15/#19）",
    "3. 参数太抽象吗？（#25/#27/#33/#35/#36/#37 是黑名单，能落具体物理参数就落）",
    "4. 依据句是原文逐字吗？（改写 = 不可信）",
    "5. 结果 vs 手段分清了吗？（v6 新增：手段不当改善参数）",
    "",
    "【回收口径】",
    "接受率 = (yes + 改) / 全表 ≥85% 过质量门（批 1 实测 80%，v6 目标 85%）。",
    "分歧率 <15% 达标；超了先统一判例再继续。",
]
for line in guide:
    ws2.append([line])
ws2.column_dimensions["A"].width = 110
for row in ws2.iter_rows():
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")

# ---------- Sheet 3: 39 参数速查 ----------
ws3 = wb.create_sheet("39参数速查")
ws3.append(["编号", "参数名称", "编号", "参数名称"])
for c in ws3[1]:
    c.font = Font(bold=True)
half = (len(PARAMS_39) + 1) // 2
for i in range(half):
    left = PARAMS_39[i]
    right = PARAMS_39[i + half] if i + half < len(PARAMS_39) else ("", "")
    ws3.append([left[0], left[1], right[0], right[1]])
ws3.append([])
ws3.append(["注：#39 生产率在 v6 起移出黑名单——效能/产能/产出类结果语境下合法使用。"])
ws3.append(["黑名单（默认可疑，除非原文明确）：#25 时间损失、#27 可靠性、#33 可操作性、#35 多用性、#36 复杂性、#37 监控困难"])
for col, w in {"A": 6, "B": 22, "C": 6, "D": 22}.items():
    ws3.column_dimensions[col].width = w

wb.save(OUT)
print(f"裁决包已生成：{OUT}（{len(valid)} 条）")
