# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""把外部 BVH（BONES-SEED / LAFAN1 等）灌入 gait_unit 三条规则并诊断误报。

覆盖的三条规则：
  1. mad_jump              channel_rules.rule_mad_jump（稳健 Z 跳变）
  2. joint_limit           skeleton_rules.rule_joint_rotation_limit（局部旋转角 >170°）
                           + channel_rules.rule_range_check（G1 29dof URDF 限位）
  3. quaternion flip       本脚本内联：相邻帧 q·q_prev < 0 的符号翻转检测
                           （同时给「朴素 dot<0」与「测地线不变」两种口径对比）

为什么需要诊断而不是只看条数：
  - mad_jump 在**近常值/双峰**通道上会爆炸：MAD→0 时 z 分母塌缩，
    干净的静止手指也会被标成跳变；
  - joint_rotation_limit 用 2·acos(w) 判角，对 q≡-q 不成立（w<0 会把
    98° 报成 262°），且根关节的「局部旋转」其实是全身朝向，转身 180°
    属于正常动作；
  - 朴素 dot<0 会把欧拉角 ±180° 回绕误判成四元数翻转，必须用
    「点积接近 -1 且测地线角接近 0」才等价于同一个姿态。

用法：
    python tools/seed_qc_probe.py --source data/external/seed_sample/bvh
    python tools/seed_qc_probe.py --source <某个.bvh>
    python tools/seed_qc_probe.py --source <目录> --max-files 3 --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# 允许直接 `python tools/seed_qc_probe.py` 运行：把仓库根塞进 sys.path
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from verticals.gait_unit.adapters import parse_bvh
from verticals.gait_unit.ir import GaitClip
from verticals.gait_unit.limits import load_g1_limits
from verticals.gait_unit.motion import MotionClip
from verticals.gait_unit.qc_rules.channel_rules import rule_mad_jump, rule_range_check
from verticals.gait_unit.qc_rules.skeleton_rules import rule_joint_rotation_limit

# 与修复后的 rule_joint_rotation_limit 同口径：2·acos(|w|)（q≡-q 归一）
def _angle_clip(clip: GaitClip) -> MotionClip:
    """GaitClip 局部旋转 → 关节角通道（mad_jump 的骨骼域入口）。"""
    angles = 2.0 * np.arccos(np.clip(np.abs(clip.rotations[..., 0]), 0.0, 1.0))
    return MotionClip(fps=clip.fps, channel_names=clip.joint_names,
                      channels=angles, source={"source": "angle_channels"})


def _sign_corrected_angles(clip: GaitClip) -> np.ndarray:
    """符号归一后的真实旋转角：2·acos(|w|)，范围 [0, π]。"""
    return 2.0 * np.arccos(np.clip(np.abs(clip.rotations[..., 0]), 0.0, 1.0))


def _flip_events(clip: GaitClip) -> tuple[int, int, list[int]]:
    """相邻帧四元数符号关系。

    返回 (naive_dot_negative, true_sign_flip, joints)：
      naive：dot<0，会把欧拉 ±180° 回绕（转 358° 等价 2°）也算进来；
      true ：dot 接近 -1 且测地线角 2·acos(|dot|) 很小，才是同一姿态的
             两种符号表示（q≡-q），属于表示层翻转。
    """
    q = clip.rotations
    dots = np.einsum("tjc,tjc->tj", q[1:], q[:-1])
    naive = dots < 0.0
    geodesic = 2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0))  # 近邻姿态的真实角差
    true_flip = naive & (geodesic < np.radians(1.0))
    joints = sorted(set(np.argwhere(true_flip)[:, 1].tolist()))
    return int(naive.sum()), int(true_flip.sum()), joints


def _near_constant_ratio(clip: GaitClip) -> dict[str, float]:
    """各关节 MAD/值域，越小越说明该通道近常值/双峰、MAD 分母不可信。"""
    angles = _angle_clip(clip).channels
    out = {}
    for j, name in enumerate(clip.joint_names):
        x = angles[:, j]
        span = float(x.max() - x.min())
        mad = float(np.median(np.abs(x - np.median(x))))
        out[name] = mad / span if span > 0 else 0.0
    return out


def analyze(path: Path, g1_limits: dict[str, tuple[float, float]],
            mad_ks: tuple[float, ...] = (6.0, 8.0, 10.0, 12.0)) -> dict:
    clip = parse_bvh(path, scale=1.0)
    angle_clip = _angle_clip(clip)
    ratio = _near_constant_ratio(clip)

    # 1) mad_jump：逐 k 统计，并按「近常值/双峰」给命中通道打标签
    mad_rows = []
    for k in mad_ks:
        findings = rule_mad_jump(angle_clip, k=k)
        cells = sum(f["n_flagged"] for f in findings)
        rate = cells / (clip.n_frames * clip.n_joints) * 1000.0
        suspicious = [f["channel"] for f in findings if ratio.get(f["channel"], 1) < 0.05]
        mad_rows.append({
            "k": k, "n_channels": len(findings), "flagged_cells": cells,
            "rate_per_1k_cells": round(rate, 2),
            "n_low_mad_channels": len(suspicious),
            "top_channels": [
                {"channel": f["channel"], "n": f["n_flagged"],
                 "max_z": f["max_z"], "mad": f["mad_p50"], "mad_over_span": round(ratio.get(f["channel"], 0), 4)}
                for f in sorted(findings, key=lambda f: -f["n_flagged"])[:3]
            ],
        })

    # 2) joint_limit：-170° 粗探针 + 符号归一诊断 + G1 URDF 通道限位
    jl = rule_joint_rotation_limit(clip, max_deg=170.0)
    corrected = _sign_corrected_angles(clip)
    corrected_hits = {name: int((corrected[:, j] > np.radians(170.0)).sum())
                      for j, name in enumerate(clip.joint_names)}
    corrected_hits = {k: v for k, v in corrected_hits.items() if v}
    matched_limits = [n for n in angle_clip.channel_names if n in g1_limits]
    range_findings = rule_range_check(angle_clip, g1_limits)

    # 3) 四元数翻转：朴素 vs 真·符号翻转
    naive, true_flip, flip_joints = _flip_events(clip)

    return {
        "file": str(path),
        "n_frames": clip.n_frames, "n_joints": clip.n_joints, "fps": round(clip.fps, 4),
        "root": clip.joint_names[0],
        "mad_jump": mad_rows,
        "joint_limit": {
            "raw_findings": [
                {"joint": f["joint"], "max_deg": f["max_observed_deg"], "frames": f["n_frames"]}
                for f in jl
            ],
            "raw_frames_total": sum(f["n_frames"] for f in jl),
            "sign_corrected_frames_total": int((corrected > np.radians(170.0)).sum()),
            "sign_corrected_by_joint": corrected_hits,
            "g1_limit_matched_channels": len(matched_limits),
            "g1_range_findings": len(range_findings),
        },
        "quat_flip": {
            "naive_dot_negative": naive,
            "true_sign_flips": true_flip,
            "joints": [clip.joint_names[j] for j in flip_joints],
        },
    }


def print_report(results: list[dict]) -> None:
    for r in results:
        print(f"\n{'=' * 78}\n{r['file']}")
        print(f"  {r['n_frames']} 帧 × {r['n_joints']} 关节, fps={r['fps']}, root={r['root']}")
        print("  [mad_jump]")
        for row in r["mad_jump"]:
            print(f"    k={row['k']:>4}: {row['n_channels']:>2} 通道 / "
                  f"{row['flagged_cells']:>6} 帧×关节 / {row['rate_per_1k_cells']:>6}/千  "
                  f"（其中 {row['n_low_mad_channels']} 个近常值通道）")
        for row in r["mad_jump"]:
            if row["k"] != 6.0:
                continue
            for t in row["top_channels"]:
                print(f"      k=6 榜首 {t['channel']}: n={t['n']} max_z={t['max_z']} "
                      f"局部MAD_p50={t['mad']:.4g} 全局MAD/span={t['mad_over_span']}")
        jl = r["joint_limit"]
        print("  [joint_limit]")
        print(f"    rule(2·acos |w|) 超 170°: {jl['raw_frames_total']} 帧×关节 {jl['raw_findings'][:3]}")
        print(f"    符号归一(2·acos |w|) 超 170°: {jl['sign_corrected_frames_total']} 帧×关节 "
              f"{jl['sign_corrected_by_joint']}")
        print(f"    G1 29dof 限位可匹配通道: {jl['g1_limit_matched_channels']} / "
              f"{r['n_joints']}，命中 {jl['g1_range_findings']}")
        fl = r["quat_flip"]
        print("  [quaternion flip]")
        print(f"    朴素 dot<0: {fl['naive_dot_negative']}  真符号翻转: {fl['true_sign_flips']}  "
              f"关节={fl['joints'][:6]}")


def print_conclusion(results: list[dict]) -> None:
    print(f"\n{'#' * 78}\n结论（自动判读）")
    for r in results:
        m6 = next(x for x in r["mad_jump"] if x["k"] == 6.0)
        low = m6["n_low_mad_channels"]
        print(f"\n· {Path(r['file']).name}")
        if low:
            print(f"  mad_jump：{low} 个命中通道全局 MAD/值域 < 5%（双峰/近常值背景）；"
                  "当前规则已改为局部窗口，命中段需看是否与真实突跳对齐")
        else:
            print("  mad_jump：命中通道 MAD/值域正常，需抽样人工复核")
        jl = r["joint_limit"]
        if jl["raw_frames_total"] > jl["sign_corrected_frames_total"]:
            print(f"  joint_limit：朴素口径多报 "
                  f"{jl['raw_frames_total'] - jl['sign_corrected_frames_total']} 帧，"
                  "根因是 q≡-q 未做符号归一（w<0 使角度被补成 2π-θ）")
        if jl["sign_corrected_frames_total"]:
            print(f"  joint_limit：符号归一口径仍有 {jl['sign_corrected_frames_total']} 帧超 170°，"
                  "集中在根关节（全身朝向，转身本身合法），建议对 root 豁免")
        if jl["g1_limit_matched_channels"] == 0:
            print("  range_check：0 个通道能匹配 G1 限位表——SOMA/LAFAN 通道名是关节名，"
                  "限位表契约是 dof_<urdf_joint>(rad)，两类数据不能直接套")
        fl = r["quat_flip"]
        if fl["naive_dot_negative"] > fl["true_sign_flips"]:
            print(f"  quaternion flip：朴素 dot<0 多报 "
                  f"{fl['naive_dot_negative'] - fl['true_sign_flips']} 次，"
                  "是欧拉 ±180° 回绕（等价小角度），不是真翻转")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BVH → gait_unit 三规则误报诊断")
    ap.add_argument("--source", required=True, help="BVH 文件或目录")
    ap.add_argument("--max-files", type=int, default=3)
    ap.add_argument("--json", default=None, help="可选：结果写 JSON")
    ap.add_argument("--limits", default=None, help="G1 限位表路径（默认 config/g1_29dof_limits.json）")
    args = ap.parse_args(argv)

    src = Path(args.source)
    files = [src] if src.is_file() else sorted(src.rglob("*.bvh"))[: args.max_files]
    if not files:
        print(f"错误：{src} 下没有 .bvh 文件", file=sys.stderr)
        return 2

    g1_limits = load_g1_limits(args.limits) if args.limits else load_g1_limits()
    results = []
    for p in files:
        try:
            results.append(analyze(p, g1_limits))
        except Exception as exc:  # 单文件失败不拖垮整批
            print(f"[跳过] {p.name}: {exc!r}", file=sys.stderr)

    print_report(results)
    print_conclusion(results)
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\nJSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
