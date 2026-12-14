#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""把质检处置（keep/repair/review/drop）与数据里的成功标签对齐审计。

用途
    回答一个问题：机器判「剔除/复核」的 episode 里，有多少其实是成功轨迹？
    反过来，判「保留」的 episode 成功率如何？这是回流数据「误伤好数据」的量化证据。

口径
    - 处置来自 quality_report 同目录的 intermediate/03_dispositions.json（全量 episode）；
    - 标签列默认 next.success，没有则 next.reward；
    - bool 列：episode 内任意一帧为 True 记成功；
    - 数值列（reward）：末帧 > 0 记成功（稀疏终止奖励的常见约定）；
    - 标签列全是 False/0 时判为「退化标签」，只报事实，不计算成功率。

用法
    python -m tools.audit_badcase_success \
        --dataset data/external/droid_100 \
        --output_dir outputs/badcase_audit/droid_100 \
        --out reports/badcase_success_audit.md
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

DISPOSITIONS = ("keep", "repair", "review", "drop")


def load_dispositions(path: str | Path) -> dict[int, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for key, item in data.items():
        episode = int(item.get("episode_index", key))
        out[episode] = str(item.get("disposition") or "keep")
    return out


def load_reasons(path: str | Path) -> dict[int, list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        int(item.get("episode_index", key)): [str(code) for code in item.get("reasons") or []]
        for key, item in data.items()
    }


def pick_label_column(info: dict[str, Any], override: str | None = None) -> str | None:
    if override:
        return override
    features = info.get("features") or {}
    for candidate in ("next.success", "next.reward"):
        if candidate in features:
            return candidate
    return None


def episode_labels(frame: pd.DataFrame, column: str) -> dict[int, dict[str, Any]]:
    """按 episode 汇总标签：任意帧阳性 / 末帧取值 / 帧数。"""
    is_bool = pd.api.types.is_bool_dtype(frame[column])
    labels: dict[int, dict[str, Any]] = {}
    for episode, group in frame.groupby("episode_index", sort=True):
        values = group[column]
        if is_bool:
            success = bool(values.any())
            last = bool(values.iloc[-1])
        else:
            last = float(values.iloc[-1])
            success = last > 0
        labels[int(episode)] = {
            "success": bool(success),
            "last": last,
            "frames": int(len(values)),
        }
    return labels


def audit_table(
    dispositions: dict[int, str],
    labels: dict[int, dict[str, Any]],
    reasons: dict[int, list[str]] | None = None,
) -> dict[str, Any]:
    """处置 × 成功 的交叉统计；缺标签的 episode 计为 unknown，不参与成功率。"""
    rows = {key: {"episodes": 0, "labelled": 0, "success": 0} for key in DISPOSITIONS}
    reason_counts: dict[str, dict[str, int]] = {}
    unknown: list[int] = []
    for episode, disposition in dispositions.items():
        row = rows.setdefault(disposition, {"episodes": 0, "labelled": 0, "success": 0})
        row["episodes"] += 1
        for code in (reasons or {}).get(episode) or []:
            bucket = reason_counts.setdefault(disposition, {})
            bucket[code] = bucket.get(code, 0) + 1
        label = labels.get(episode)
        if label is None:
            unknown.append(episode)
            continue
        row["labelled"] += 1
        row["success"] += int(label["success"])

    total_success = sum(row["success"] for row in rows.values())
    for row in rows.values():
        row["success_rate"] = (
            row["success"] / row["labelled"] if row["labelled"] else None
        )
        row["share_of_success"] = (
            row["success"] / total_success if total_success else None
        )
    return {
        "rows": rows,
        "reason_counts": reason_counts,
        "total_episodes": len(dispositions),
        "labelled_episodes": len(dispositions) - len(unknown),
        "total_success": total_success,
        "unknown_episodes": sorted(unknown),
    }


def build_audit(
    dataset_dir: str | Path,
    output_dir: str | Path,
    label_column: str | None = None,
) -> dict[str, Any]:
    dataset = Path(dataset_dir)
    output = Path(output_dir)
    info = json.loads((dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    column = pick_label_column(info, label_column)
    disposition_path = output / "intermediate" / "03_dispositions.json"
    dispositions = load_dispositions(disposition_path)
    reasons = load_reasons(disposition_path)
    report = json.loads((output / "quality_report.json").read_text(encoding="utf-8"))

    result: dict[str, Any] = {
        "dataset": dataset.as_posix(),
        "output_dir": output.as_posix(),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "label_column": column,
        "label_rule": None,
        "label_degenerate": False,
        "labels": {},
        "audit": None,
        "report_summary": (report.get("summary") or {}).get("disposition") or {},
    }
    if column is None:
        return result

    files = sorted((dataset / "data").rglob("*.parquet"))
    frames = pd.concat(
        [pd.read_parquet(path, columns=["episode_index", column]) for path in files],
        ignore_index=True,
    )
    result["label_rule"] = (
        "bool 列：episode 内任意一帧为 True 记成功"
        if pd.api.types.is_bool_dtype(frames[column])
        else "数值列：末帧 > 0 记成功（稀疏终止奖励）"
    )
    labels = episode_labels(frames, column)
    positives = sum(int(item["success"]) for item in labels.values())
    positive_frames = int((frames[column] > 0).sum())
    result["labels"] = {
        "episodes": len(labels),
        "positive_episodes": positives,
        "positive_rate": positives / len(labels) if labels else None,
        "frames": len(frames),
        "positive_frames": positive_frames,
        "frame_positive_rate": positive_frames / len(frames) if len(frames) else None,
        "unknown_episodes": sorted(set(dispositions) - set(labels)),
    }
    result["label_degenerate"] = positives == 0
    disposition_ids, label_ids = set(dispositions), set(labels)
    if not (disposition_ids & label_ids):
        # 编号完全不交集时不能算成功率：分母为 0，且「0% 成功」会误导成数据问题。
        # 常见成因：--dataset 与 --output_dir 不配套、质检后编号空间被重排。
        result["align_error"] = (
            f"处置编号 {_id_summary(disposition_ids)} 与数据标签编号 "
            f"{_id_summary(label_ids)} 无交集（--dataset 与 --output_dir 可能不配套，"
            "或质检后 episode 编号被重排）"
        )
        return result
    if not result["label_degenerate"]:
        result["audit"] = audit_table(dispositions, labels, reasons)
    return result


def _id_summary(ids: set[int]) -> str:
    """编号集合的可读范围描述，用于「无交集」报错。"""
    if not ids:
        return "（空）"
    return f"{min(ids)}..{max(ids)}（共 {len(ids)} 个）"


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def render_markdown(audits: list[dict[str, Any]]) -> str:
    lines = [
        "# Bad Case × 成功标签审计",
        "",
        f"> 生成于 {datetime.now().astimezone().isoformat(timespec='seconds')}；"
        "处置来自质检流水线的 `03_dispositions.json`，标签直接读数据集原始列，不改任何判定规则。",
        "",
        "## 标签口径与质量",
        "",
        "| 数据集 | 标签列 | 判定规则 | episodes | 成功 episode | 阳性率 | 结论 |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in audits:
        labels = item["labels"]
        verdict = "标签退化，无法计算成功率" if item["label_degenerate"] else "可用"
        positive_rate = labels.get("positive_rate")
        lines.append(
            f"| {item['dataset']} | `{item['label_column'] or '-'}` | "
            f"{item['label_rule'] or '-'} | {labels.get('episodes', '-')} | "
            f"{labels.get('positive_episodes', '-')} | {_rate(positive_rate)} | {verdict} |"
        )

    lines += ["", "标签稀疏度（帧级）："]
    for item in audits:
        labels = item["labels"]
        if labels.get("frames"):
            lines.append(
                f"- {item['dataset']}：阳性帧 {labels.get('positive_frames', 0)}"
                f"/{labels['frames']}（{_rate(labels.get('frame_positive_rate'))}）"
            )
        else:
            lines.append(f"- {item['dataset']}：帧级标签未统计")

    lines += ["", "## 处置 × 成功", ""]
    for item in audits:
        lines += [f"### {Path(item['dataset']).name}", ""]
        if item.get("align_error"):
            lines += [f"- 编号未对齐，成功率不可计算：{item['align_error']}", ""]
            summary = item.get("report_summary") or {}
            if summary:
                lines += [
                    "处置分布（与标签无关）："
                    + " · ".join(f"{key} {summary.get(key, 0)}" for key in DISPOSITIONS),
                    "",
                ]
            continue

        if item["audit"] is None:
            reason = "数据里没有可用的成功标签列" if item["label_column"] is None \
                else "标签列全部为阴性（退化），成功率不可计算；这本身是回流数据的问题，需先修标签"
            lines += [f"- {reason}", ""]
            summary = item.get("report_summary") or {}
            if summary:
                lines += [
                    "处置分布（与标签无关）："
                    + " · ".join(f"{key} {summary.get(key, 0)}" for key in DISPOSITIONS),
                    "",
                ]
            continue

        audit = item["audit"]
        lines += [
            "| 处置 | episodes | 有标签 | 成功 | 成功率 | 占全部成功 |",
            "|---|---|---|---|---|---|",
        ]
        for key in DISPOSITIONS:
            row = audit["rows"].get(key) or {"episodes": 0, "labelled": 0, "success": 0,
                                             "success_rate": None, "share_of_success": None}
            lines.append(
                f"| {key} | {row['episodes']} | {row['labelled']} | {row['success']} | "
                f"{_rate(row['success_rate'])} | {_rate(row['share_of_success'])} |"
            )
        kept = audit["rows"].get("keep", {})
        dropped = audit["rows"].get("drop", {})
        labelled = audit["labelled_episodes"]
        overall = (
            f"{_rate(audit['total_success'] / labelled)}"
            if labelled
            else "不可计算（无匹配标签）"
        )
        lines += [
            "",
            f"- 全量成功率：{overall}（{audit['total_success']}/{labelled}）",
            f"- 保留档成功率：{_rate(kept.get('success_rate'))}；"
            f"剔除档里的成功轨迹（潜在误删）：{dropped.get('success', 0)} 条",
        ]
        for key in ("review", "drop"):
            counts = (audit.get("reason_counts") or {}).get(key) or {}
            if counts:
                top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
                lines.append(
                    f"- {key} 触发原因：" + "、".join(f"`{code}` {n}" for code, n in top)
                )
        lines.append("")

    lines += [
        "## 边界说明",
        "",
        "- 这里的「成功」是离线标签，不等于策略在线成功；它只能证明数据里存在成功轨迹，"
        "不能证明这份数据对训练有正收益。",
        "- `next.success` 全 False 的导出（如本次 pusht）不能用成功率解释处置质量，"
        "应先修标签再谈数据飞轮。",
        "- reward 末帧 > 0 是稀疏终止奖励的近似判定；若原始导出把奖励写在别的列"
        "（如 `next.done`），结论不适用。",
        "- 该审计只做交叉统计，不修改 policy / validator 的任何阈值。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="质检处置与成功标签的交叉审计")
    ap.add_argument("--dataset", action="append", required=True,
                    help="数据集根目录（含 meta/、data/）；可重复，与 --output_dir 一一对应")
    ap.add_argument("--output_dir", action="append", required=True,
                    help="质检输出目录（含 quality_report.json 与 intermediate/03_dispositions.json）；可重复")
    ap.add_argument("--label", default=None, help="标签列名（默认 next.success，其次 next.reward）")
    ap.add_argument("--out", required=True, help="输出 Markdown 路径")
    args = ap.parse_args(argv)

    if len(args.dataset) != len(args.output_dir):
        print("--dataset 与 --output_dir 数量必须一致")
        return 2

    audits = []
    for dataset, output in zip(args.dataset, args.output_dir):
        output_path = Path(output).expanduser()
        if not (output_path / "intermediate" / "03_dispositions.json").is_file():
            print(f"缺少处置结果，请先跑质检：{output_path}")
            return 2
        audits.append(build_audit(Path(dataset).expanduser(), output_path, args.label))

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(audits), encoding="utf-8")
    print(f"审计报告已生成：{out}")
    misaligned = [item for item in audits if item.get("align_error")]
    if misaligned:
        for item in misaligned:
            print(f"编号未对齐：{item['dataset']} —— {item['align_error']}")
        return 2
    degenerate = [item["dataset"] for item in audits if item["label_degenerate"]]
    if degenerate:
        print(f"注意：以下数据集标签全为阴性，未计算成功率：{', '.join(degenerate)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
