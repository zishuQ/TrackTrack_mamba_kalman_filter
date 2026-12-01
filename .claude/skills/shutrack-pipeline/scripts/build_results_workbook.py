#!/usr/bin/env python3
"""Build the SHUTrack submission results workbook from the project ledger.

Usage: .venv/bin/python outputs/agentguard/experiments/build_results_workbook.py
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path("/home/shang/workspace/TrackTrack")
LEDGER = ROOT / ".claude/skills/shutrack-pipeline/submissions.json"
OUT = ROOT / "outputs/agentguard/experiments/SHUTrack_提交结果.xlsx"

HEADER_FILL = PatternFill("solid", start_color="1F4E79")
HEADER_FONT = Font(name="Arial", bold=True, color="FFFFFF", size=10)
BODY_FONT = Font(name="Arial", size=10)
BEST_FILL = PatternFill("solid", start_color="FFF2CC")
METRICS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag")


def local_time(iso: str) -> str:
    if not iso:
        return ""
    value = iso.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return iso
    return (dt + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")


def num(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def style_header(ws, row=1):
    for cell in ws[row]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")


def main() -> None:
    ledger = json.loads(LEDGER.read_text())["submissions"]
    ledger.sort(key=lambda e: e["id"])

    wb = Workbook()
    ws = wb.active
    ws.title = "提交记录"
    headers = ["日期(本地)", "数据集", "实验", "账号", "提交ID", "状态",
               *METRICS, "备注"]
    ws.append(headers)
    for entry in ledger:
        scores = entry.get("scores") or {}
        ws.append([
            local_time(entry.get("created_when", "")),
            entry.get("dataset", ""),
            entry.get("experiment", ""),
            entry.get("account") or "-",
            entry.get("id"),
            entry.get("status", ""),
            *(num(scores.get(key)) for key in METRICS),
            "",
        ])
    style_header(ws)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = BODY_FONT
        for idx in range(6, 11):
            row[idx].number_format = "0.000"
        row[11].number_format = "0"
        row[12].number_format = "0"
    widths = [16, 11, 52, 12, 10, 11, 9, 9, 9, 9, 9, 8, 8, 16]
    for idx, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.freeze_panes = "A2"

    best = wb.create_sheet("数据集最佳")
    best.append(["数据集", "最佳 HOTA", "提交ID", "实验", "日期(本地)",
                 "权重(keep)", "提交包(keep)"])
    keep_root = ROOT / "outputs/agentguard/keep"
    order = {"MOT20": 0, "MOT17": 1, "SportsMOT": 2, "DanceTrack": 3}
    rows = []
    for manifest_path in sorted(keep_root.glob("*/MANIFEST.json")):
        try:
            data = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            continue
        dataset = data.get("dataset", "")
        scores = data.get("official_scores") or {}
        submission = data.get("submission") or {}
        weight = data.get("weight") or {}
        package = data.get("package") or {}
        base = Path("outputs/agentguard/keep") / manifest_path.parent.name
        rows.append((
            order.get(dataset, 9), dataset, scores.get("HOTA"), submission.get("id"),
            data.get("experiment") or manifest_path.parent.name,
            local_time(submission.get("created_when", "")),
            str(base / "weights" / str(weight.get("file", ""))),
            str(base / "submission" / str(package.get("file", ""))),
        ))
    rows.sort()
    for _, dataset, hota, sid, experiment, when, weight_path, zip_path in rows:
        best.append([dataset, hota, sid, experiment, when, weight_path, zip_path])
    style_header(best)
    for row in best.iter_rows(min_row=2):
        for cell in row:
            cell.font = BODY_FONT
        row[1].number_format = "0.000"
        row[4].alignment = Alignment(horizontal="left")
    for idx, width in enumerate([11, 10, 10, 52, 16, 66, 66], start=1):
        best.column_dimensions[get_column_letter(idx)].width = width
    best.freeze_panes = "A2"

    rounds = wb.create_sheet("2026-11-27 调参轮次")
    rounds.append(["数据集", "轮次", "对照", "对照HOTA", "唯一改动", "提交ID", "账号",
                   *METRICS, "ΔHOTA(vs对照)", "状态"])
    data = [
        ("MOT17", 1, "#1069953", 68.028, "LR 2e-5（harm1.5/d0/50e/init #1068664）", 1070802, "jojo0", 68.229, 70.349, 66.467, 84.727, 82.066, 825, 1368, "Finished"),
        ("MOT17", 2, "#1069953", 68.028, "init 换 #1063086（LR 1e-5，余同上）", 1070817, "shangqingnie", 68.167, 70.094, 66.589, 84.680, 82.111, 855, 1461, "Finished"),
        ("SportsMOT", 1, "#1068003", 76.320, "LR 7.5e-5（harm4/d0.05/trainval90/100e）", 1070911, "jojo0", 75.845, 65.166, 88.359, 76.805, 96.593, 1865, 2568, "Finished"),
        ("SportsMOT", 2, "#1068003", 76.320, "dropout 0.075（R1 75.845<76.370，LR 用 1e-4）", 1071265, "shangqingnie", 75.987, 65.362, 88.420, 76.924, 96.579, 1850, 2550, "Finished"),
        ("MOT20", 1, "#1063086", 66.637, "harm 0.75（column 50）", 1071481, "jojo0", 66.588, 69.051, 64.394, 82.353, 77.841, 633, 774, "Finished"),
        ("MOT20", 2, "#1063086", 66.637, "column 75（R1 66.588<66.687，harm 用 1）", 1071744, "shangqingnie", 66.598, 69.267, 64.209, 82.538, 77.663, 639, 804, "Finished"),
    ]
    for row in data:
        dataset, rnd, control, control_hota, change, sid, account, *rest = row
        hota = rest[0]
        delta = round(hota - control_hota, 3) if hota is not None else None
        rounds.append([dataset, rnd, control, control_hota, change, sid, account,
                       *rest[:-1], delta, rest[-1]])
    style_header(rounds)
    for row in rounds.iter_rows(min_row=2):
        for cell in row:
            cell.font = BODY_FONT
        row[3].number_format = "0.000"
        for idx in range(7, 12):
            row[idx].number_format = "0.000"
        row[12].number_format = "0"
        row[13].number_format = "0"
        row[14].number_format = "+0.000;-0.000;0.000"
    for idx, width in enumerate([11, 6, 10, 10, 44, 10, 12, 9, 9, 9, 9, 9, 8, 8, 13, 9], start=1):
        rounds.column_dimensions[get_column_letter(idx)].width = width
    rounds.freeze_panes = "A2"

    rounds2 = wb.create_sheet("2026-11-28 调参轮次")
    rounds2.append(["数据集", "轮次", "对照", "对照HOTA", "唯一改动", "提交ID", "账号",
                    *METRICS, "ΔHOTA(vs对照)", "状态"])
    data2 = [
        ("MOT20", 1, "#1063086", 66.637, "LR 7.5e-5（harm1/col50，e5e142f）", 1072345, "jojo0", 66.510, 68.854, 64.422, 82.425, 77.926, 653, 823, "Finished"),
        ("MOT20", 2, "#1063086", 66.637, "column 35（R1 66.510<66.687 → LR 1e-4）", 1072435, "shangqingnie", 66.499, 68.938, 64.319, 82.369, 77.826, 632, 826, "Finished"),
        ("MOT17", 1, "#1070817", 68.167, "init #1063086 + LR 2e-5（另比 #1070802 −0.538）", 1072358, "jojo0", 67.691, 69.325, 66.394, 84.139, 81.703, 921, 1491, "Finished"),
        ("MOT17", 2, "#1070802", 68.229, "init #1068664 + LR 3e-5", 1072366, "shangqingnie", 68.176, 70.187, 66.520, 84.647, 82.120, 747, 1335, "Finished"),
        ("SportsMOT", 1, "#1068003", 76.320, "harm 5（LR 1e-4）", 1072558, "jojo0", 75.748, 65.148, 88.158, 76.858, 96.510, 1862, 2683, "Finished"),
        ("SportsMOT", 2, "#1068003", 76.320, "LR 1.25e-4（R1 75.748<76.370 → harm4）", 1072655, "shangqingnie", 75.909, 65.299, 88.327, 76.956, 96.558, 1878, 2588, "Finished"),
    ]
    for row in data2:
        dataset, rnd, control, control_hota, change, sid, account, *rest = row
        hota = rest[0]
        delta = round(hota - control_hota, 3) if hota is not None else None
        rounds2.append([dataset, rnd, control, control_hota, change, sid, account,
                        *rest[:-1], delta, rest[-1]])
    style_header(rounds2)
    for row in rounds2.iter_rows(min_row=2):
        for cell in row:
            cell.font = BODY_FONT
        row[3].number_format = "0.000"
        for idx in range(7, 12):
            row[idx].number_format = "0.000"
        row[12].number_format = "0"
        row[13].number_format = "0"
        row[14].number_format = "+0.000;-0.000;0.000"
    for idx, width in enumerate([11, 6, 10, 10, 44, 10, 12, 9, 9, 9, 9, 9, 8, 8, 13, 9], start=1):
        rounds2.column_dimensions[get_column_letter(idx)].width = width
    rounds2.freeze_panes = "A2"

    rounds3 = wb.create_sheet("2026-11-29 调参轮次")
    rounds3.append(["数据集", "轮次", "对照", "对照HOTA", "唯一改动", "提交ID", "账号",
                    *METRICS, "ΔHOTA(vs对照)", "状态"])
    data3 = [
        ("SportsMOT", 1, "#1068003", 76.320, "dropout 0.025（rank18，LR1e-4）", 1073371, "jojo0", 75.926, 65.281, 88.391, 76.910, 96.590, 1886, 2564, "Finished"),
        ("SportsMOT", 2, "#1068003", 76.320, "rank 12（R1 75.926<76.370 → dropout 0.05）", 1073565, "shangqingnie", 76.016, 65.487, 88.321, 77.024, 96.510, 1844, 2609, "Finished"),
        ("MOT20", 1, "#1063086", 66.637, "LR 1.25e-4（harm1/col50/sqrt-size）", 1073434, "jojo0", 66.287, 68.749, 64.099, 82.170, 77.475, 671, 824, "Finished"),
        ("MOT20", 2, "#1063086", 66.637, "harm 0.5（R1 66.287<66.687 → LR 1e-4）", 1073599, "shangqingnie", 66.236, 68.435, 64.294, 81.788, 77.732, 649, 796, "Finished"),
        ("MOT17", 1, "#1070802", 68.229, "LR 2.5e-5（harm1.5，init #1068664）", 1073455, "jojo0", 68.167, 70.222, 66.466, 84.708, 82.033, 762, 1353, "Finished"),
        ("MOT17", 2, "#1070802", 68.229, "LR 2e-5 + harm2（init #1068664）", 1073467, "shangqingnie", 68.254, 70.496, 66.383, 85.109, 82.092, 768, 1416, "Finished"),
    ]
    for row in data3:
        dataset, rnd, control, control_hota, change, sid, account, *rest = row
        hota = rest[0]
        delta = round(hota - control_hota, 3) if hota is not None else None
        rounds3.append([dataset, rnd, control, control_hota, change, sid, account,
                        *rest[:-1], delta, rest[-1]])
    style_header(rounds3)
    for row in rounds3.iter_rows(min_row=2):
        for cell in row:
            cell.font = BODY_FONT
        row[3].number_format = "0.000"
        for idx in range(7, 12):
            row[idx].number_format = "0.000"
        row[12].number_format = "0"
        row[13].number_format = "0"
        row[14].number_format = "+0.000;-0.000;0.000"
    for idx, width in enumerate([11, 6, 10, 10, 44, 10, 12, 9, 9, 9, 9, 9, 8, 8, 13, 9], start=1):
        rounds3.column_dimensions[get_column_letter(idx)].width = width
    rounds3.freeze_panes = "A2"

    recent = wb.create_sheet("11-30~12-01 新提交")
    recent.append(["日期(本地)", "数据集", "实验", "账号", "提交ID", "状态", *METRICS])
    for entry in ledger:
        when = local_time(entry.get("created_when", ""))
        if not (when.startswith("2026-11-30") or when.startswith("2026-12-01")):
            continue
        scores = entry.get("scores") or {}
        recent.append([when, entry.get("dataset", ""), entry.get("experiment", ""),
                       entry.get("account") or "-", entry.get("id"), entry.get("status", ""),
                       *(num(scores.get(key)) for key in METRICS)])
    style_header(recent)
    for row in recent.iter_rows(min_row=2):
        for cell in row:
            cell.font = BODY_FONT
        for idx in range(6, 11):
            row[idx].number_format = "0.000"
        row[11].number_format = "0"
        row[12].number_format = "0"
    for idx, width in enumerate([16, 11, 58, 12, 10, 11, 9, 9, 9, 9, 9, 8, 8], start=1):
        recent.column_dimensions[get_column_letter(idx)].width = width
    recent.freeze_panes = "A2"

    notes = wb.create_sheet("说明")
    notes.append(["项目", "SHUTrack 官方 test 提交与调参记录"])
    notes.append(["数据来源", ".claude/skills/shutrack-pipeline/submissions.json（由实验目录 *_submission.json 重建）"])
    notes.append(["HOTA 等指标", "Codabench 官方评分（百分比数值）"])
    notes.append(["IDSW/Frag", "官方事件计数"])
    notes.append(["ΔHOTA", "该行 HOTA − 同行对照 HOTA（百分点）"])
    notes.append(["keep 备份", "每个数据集仅保留官方 HOTA 最高权重与最小数据，Git LFS 备份于仓库"])
    notes.append(["生成时间", datetime.now().strftime("%Y-%m-%d %H:%M")])
    for row in notes.iter_rows():
        row[0].font = Font(name="Arial", bold=True, size=10)
        row[1].font = BODY_FONT
    notes.column_dimensions["A"].width = 14
    notes.column_dimensions["B"].width = 90

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"wrote {OUT} rows={len(ledger)}")


if __name__ == "__main__":
    main()
