# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""BVH 数据集批量质检：目录扫描 → 解析 → 骨架/空间规则 → JSON 报告。

用法：
    python -m verticals.gait_unit.bvh_report \
        --source data/lafan1/extracted/bvh \
        --out reports/gait/lafan1_bvh_report.json --scale 0.01

与 report.py 的分工：report.py 扫描 MotionDecode / FZMotion 的 CSV；
本模块扫描 BVH 文本，属于 gait_unit 第二产线，不经过主 LeRobot 流水线。

足端关节：优先用 --feet 显式指定；缺省先试 G1 的踝关节名，再按
「名字含 foot/ankle、排除 toe 和 End Site」自动识别，必须恰好两个，
否则跳过空间规则并在报告里留痕——不猜、不硬跑。

退出码：0 无 findings / 结构错误 / 解析错误；6 存在以上任一；2 参数错误。
空间层阈值按动作类别档位取（profiles.resolve_profile），默认档为
接触 5cm + 竖直速度门 0.15m/s + 5 帧去抖；walk 档收紧到 2cm。

注意：真实干净数据自身也会有基线 findings（步态拐点被判跳变、摆动期
被判打滑等），报告只留证据，不做处置；基准评测里这些基线会被排除。
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from verticals.gait_unit.adapters import parse_bvh
from verticals.gait_unit.intervals import summarize_rule_intervals
from verticals.gait_unit.ir import GaitClip, validate_clip
from verticals.gait_unit.profiles import profile_params, resolve_profile
from verticals.gait_unit.qc_rules.skeleton_rules import (
    rule_bone_length_drift,
    rule_joint_rotation_limit,
    rule_timestamp_duplicates,
    rule_timestamp_gaps,
)
from verticals.gait_unit.qc_rules.spatial_rules import (
    DEFAULT_FEET,
    rule_flight_phase,
    rule_foot_skating,
    rule_ground_penetration,
)

LOG = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FINDINGS = 6
EXIT_USAGE = 2


def resolve_feet(clip: GaitClip,
                 requested: tuple[str, ...] | None = None) -> tuple[str, ...] | None:
    """确定足端关节名；无法可靠识别时返回 None（空间规则跳过）。"""
    if requested:
        missing = [name for name in requested if name not in clip.joint_names]
        if missing:
            raise ValueError(f"足端关节不存在: {', '.join(missing)}")
        return requested

    if all(name in clip.joint_names for name in DEFAULT_FEET):
        return DEFAULT_FEET

    candidates = [
        name for name in clip.joint_names
        if ("foot" in name.lower() or "ankle" in name.lower())
        and "toe" not in name.lower()
        and not name.lower().endswith("_end")   # parse_bvh 给 End Site 加的叶子标记
    ]
    return tuple(candidates) if len(candidates) == 2 else None


def analyze_file(path: Path, *, scale: float, up_axis: str,
                 feet: tuple[str, ...] | None,
                 ground_z: float | None,
                 interval_gap: int = 2,
                 interval_min_len: int = 1,
                 skip_spatial: bool = False) -> dict:
    """单文件质检。解析失败由调用方兜底成 error 条目。"""
    clip = parse_bvh(path, scale=scale, up_axis=up_axis)
    profile = resolve_profile(path)
    params = profile_params(profile)
    findings: dict[str, list[dict]] = {
        "timestamp_gaps": rule_timestamp_gaps(clip),
        "timestamp_duplicates": rule_timestamp_duplicates(clip),
        "joint_rotation_limit": rule_joint_rotation_limit(clip),
        "bone_length_drift": rule_bone_length_drift(
            clip, min_length_m=params["bone_length_min_m"]),
    }

    notes: list[str] = []
    used_feet = resolve_feet(clip, feet)
    if skip_spatial:
        notes.append("--skip-spatial：空间规则未运行（源单位未标定时必须跳过，"
                     "否则速度阈值按错误单位计算）")
    elif used_feet:
        findings["foot_skating"] = rule_foot_skating(
            clip, foot_names=used_feet,
            h_max=params["contact_h_max"],
            speed_max=params["skating_speed_max"],
            contact_vertical_speed_max=params["contact_vertical_speed_max"],
            min_contact_frames=params["skating_min_contact_frames"],
        )
        findings["flight_phase"] = rule_flight_phase(clip, foot_names=used_feet)
        if ground_z is not None:
            findings["ground_penetration"] = rule_ground_penetration(
                clip, foot_names=used_feet, ground_z=ground_z)
    else:
        notes.append("未识别到恰好两个足端关节，空间规则已跳过；"
                     "可用 --feet LeftFoot,RightFoot 显式指定")

    return {
        "file": str(path),
        "fps": round(clip.fps, 6),
        "n_frames": clip.n_frames,
        "n_joints": clip.n_joints,
        "profile": profile,
        "feet": list(used_feet) if used_feet else None,
        "source": clip.source,
        "structural_issues": validate_clip(clip),
        "findings": findings,
        "n_findings": {rule: len(items) for rule, items in findings.items()},
        "rule_intervals": summarize_rule_intervals(
            findings, n_frames=clip.n_frames,
            gap_tolerance=interval_gap, min_length=interval_min_len),
        "notes": notes,
    }


def run_bvh_report(source_dir: str | Path, out_path: str | Path, *,
                   scale: float = 1.0, up_axis: str = "y",
                   feet: tuple[str, ...] | None = None,
                   ground_z: float | None = None,
                   max_files: int | None = None,
                   interval_gap: int = 2,
                   interval_min_len: int = 1,
                   skip_spatial: bool = False) -> dict:
    """目录级 BVH 质检：返回汇总 dict 并写出 JSON。"""
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {source_dir}")

    files = sorted(p for p in source_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() == ".bvh")
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"目录下没有 .bvh 文件: {source_dir}")

    episodes: list[dict] = []
    for path in files:
        try:
            episodes.append(analyze_file(
                path, scale=scale, up_axis=up_axis, feet=feet, ground_z=ground_z,
                interval_gap=interval_gap, interval_min_len=interval_min_len,
                skip_spatial=skip_spatial))
            LOG.info("质检 %s：%d 帧 × %d 关节",
                     path.name, episodes[-1]["n_frames"], episodes[-1]["n_joints"])
        except Exception as exc:                      # 单文件失败不拖垮整批
            episodes.append({"file": str(path), "error": repr(exc)[:500]})
            LOG.warning("解析失败 %s: %r", path.name, exc)

    summary: Counter[str] = Counter()
    summary_intervals: Counter[str] = Counter()
    n_errors = 0
    for ep in episodes:
        if "error" in ep:
            n_errors += 1
            continue
        for rule, items in ep["findings"].items():
            if items:
                summary[rule] += len(items)
        if ep["structural_issues"]:
            summary["structural_issues"] += len(ep["structural_issues"])
        for rule, info in ep.get("rule_intervals", {}).items():
            summary_intervals[rule] += int(info["n_intervals"])

    report = {
        "source_dir": str(source_dir),
        "scale": scale,
        "up_axis": up_axis,
        "ground_z": ground_z,
        "n_files_scanned": len(files),
        "n_episodes": len(episodes),
        "n_errors": n_errors,
        "summary_findings_by_rule": dict(sorted(summary.items())),
        "summary_intervals_by_rule": dict(sorted(summary_intervals.items())),
        "episodes": episodes,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8")
    LOG.info("报告写出: %s（%d 个文件 / %d 个解析失败）",
             out_path, len(episodes), n_errors)
    return report


def _json_default(value):
    """numpy 标量兜底，保持报告可直接被下游读取。"""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"无法序列化: {type(value)!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BVH 数据集批量质检报告")
    ap.add_argument("--source", required=True, help="BVH 目录（递归扫描 *.bvh）")
    ap.add_argument("--out", required=True, help="报告 JSON 输出路径")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="位置缩放（LAFAN1 为 cm，传 0.01；默认 1.0 保持源单位）")
    ap.add_argument("--up-axis", choices=("x", "y", "z"), default="y",
                    help="垂直轴声明（default: y）")
    ap.add_argument("--feet", default=None,
                    help="足端关节名，逗号分隔；缺省自动识别")
    ap.add_argument("--ground-z", type=float, default=None,
                    help="世界系地面高度；不传则跳过穿地规则")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--interval-gap", type=int, default=2,
                    help="区间合并容差（帧）：间隔 ≤ 该值的两段报警合并，默认 2")
    ap.add_argument("--interval-min-len", type=int, default=1,
                    help="合并后最短区间帧数，默认 1（不过滤）")
    ap.add_argument("--skip-spatial", action="store_true",
                    help="跳过空间规则（源单位未标定时使用，避免速度阈值按错误单位计算）")
    ap.add_argument("--allow-findings", action="store_true",
                    help="有 findings 也返回 0（解析错误仍然 6）")
    args = ap.parse_args(argv)

    feet = None
    if args.feet:
        feet = tuple(name.strip() for name in args.feet.split(",") if name.strip())

    try:
        report = run_bvh_report(
            args.source, args.out, scale=args.scale, up_axis=args.up_axis,
            feet=feet, ground_z=args.ground_z, max_files=args.max_files,
            interval_gap=args.interval_gap,
            interval_min_len=args.interval_min_len,
            skip_spatial=args.skip_spatial)
    except FileNotFoundError as exc:
        print(f"错误: {exc}")
        return EXIT_USAGE

    print(json.dumps(report["summary_findings_by_rule"], ensure_ascii=False, indent=2))
    print(f"报告: {args.out}")
    if report["n_errors"] or any(ep.get("structural_issues") for ep in report["episodes"]):
        return EXIT_FINDINGS
    if report["summary_findings_by_rule"] and not args.allow_findings:
        return EXIT_FINDINGS
    return EXIT_OK


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
