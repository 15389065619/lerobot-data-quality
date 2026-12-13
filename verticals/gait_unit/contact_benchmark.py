# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""接触判据对照基准：同一批 clip 上比较「瞬时速度」与「段内位移」两种打滑判据。

用法：
    python -m verticals.gait_unit.contact_benchmark \
        --source data/external/lafan1_resolved/extracted/bvh --scale 0.01

背景（LAFAN1 实测，2026-12-12）：纯高度接触 + 瞬时速度判据在 walk1 上
报 434 段、覆盖 31%；保持打滑判据不变、只把接触定义换成「高度 + 竖直
速度 ≤ 0.15m/s + 5 帧去抖」后，aiming1 从 479 段 / 21% 降到 138 段 /
5.2%，walk1 在 2cm 档降到 98 段 / 3.0%。差异几乎全部来自摆动期贴地的
快脚被误判成接触——这正是 UnderPressure（SCA 2022）指出的阈值法失效，
它改用 vGRF 估计接触来规避。

注意：竖直速度门只约束**竖直**方向。水平速度是打滑判据本身，不能拿来
当接触条件，否则「接触要求横向静止」与「打滑=接触期横向移动」自相矛盾。

本模块只做**灵敏度对照**，不声称准确率：没有压力鞋垫真值，无法量化
「谁的标签更对」，只能量化「结论受判据影响多大」。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from verticals.gait_unit.adapters import parse_bvh
from verticals.gait_unit.bvh_report import resolve_feet
from verticals.gait_unit.profiles import profile_params, resolve_profile
from verticals.gait_unit.qc_rules.spatial_rules import (
    compute_foot_contact,
    rule_foot_skating,
)

LEGACY_SPEED_MAX = 0.4


def summarize(findings: list[dict]) -> dict:
    """打滑 findings → 段数/帧数（多条 finding 累加，不去重）。"""
    return {
        "segments": sum(len(f.get("runs", [])) for f in findings),
        "frames": sum(int(f.get("n_frames", 0)) for f in findings),
    }


def compare_clip(clip, feet: tuple[str, ...], params: dict) -> dict:
    """同一 clip 上跑两种接触定义（打滑判据不变），返回对照指标。"""
    legacy = rule_foot_skating(clip, feet, h_max=0.05,
                               speed_max=LEGACY_SPEED_MAX)
    strict = rule_foot_skating(
        clip, feet,
        h_max=params["contact_h_max"],
        speed_max=params["skating_speed_max"],
        contact_vertical_speed_max=params["contact_vertical_speed_max"],
        min_contact_frames=params["skating_min_contact_frames"],
    )
    legacy_contact = compute_foot_contact(clip, feet, h_max=0.05)
    strict_contact = compute_foot_contact(
        clip, feet, h_max=params["contact_h_max"],
        vertical_speed_max=params["contact_vertical_speed_max"],
        min_frames=params["skating_min_contact_frames"],
    )
    ratio = lambda c: sum(float(v.mean()) for v in c["contact"].values()) / len(c["contact"])
    return {
        "legacy": summarize(legacy),
        "strict": summarize(strict),
        "legacy_contact": round(ratio(legacy_contact), 3),
        "strict_contact": round(ratio(strict_contact), 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="接触/打滑判据灵敏度对照")
    ap.add_argument("--source", required=True, help="BVH 目录")
    ap.add_argument("--scale", type=float, default=0.01)
    ap.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    ap.add_argument("--max-files", type=int, default=5)
    args = ap.parse_args(argv)

    root = Path(args.source)
    files = sorted(root.rglob("*.bvh"))[: args.max_files]
    if not files:
        print(f"错误: {root} 下没有 BVH")
        return 2

    print(f"{'clip':28s} {'profile':10s} {'contact旧→新':16s} "
          f"{'段 旧→新':12s} {'帧 旧→新':12s}")
    totals = {"legacy": {"segments": 0, "frames": 0},
              "strict": {"segments": 0, "frames": 0}}
    for path in files:
        try:
            clip = parse_bvh(path, scale=args.scale, up_axis=args.up_axis)
        except Exception as exc:                     # noqa: BLE001 - 单文件失败不中断
            print(f"{path.name:28s} 解析失败: {exc}")
            continue
        feet = resolve_feet(clip)
        if not feet:
            print(f"{path.name:28s} 足端未识别，跳过")
            continue
        profile = resolve_profile(path)
        result = compare_clip(clip, feet, profile_params(profile))
        for key in totals:
            totals[key]["segments"] += result[key]["segments"]
            totals[key]["frames"] += result[key]["frames"]
        print(f"{path.name:28s} {profile:10s} "
              f"{result['legacy_contact']:.2f}→{result['strict_contact']:.2f}      "
              f"{result['legacy']['segments']:4d}→{result['strict']['segments']:<6d} "
              f"{result['legacy']['frames']:5d}→{result['strict']['frames']:<5d}")

    print(f"\n合计: 段 {totals['legacy']['segments']} → "
          f"{totals['strict']['segments']}，帧 {totals['legacy']['frames']} → "
          f"{totals['strict']['frames']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())