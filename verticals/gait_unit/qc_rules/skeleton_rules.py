# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""骨骼级规则：作用于带层级/旋转的 GaitClip（BVH/Pico 测量型骨架）。

规则清单（对应 G1 六条中的四条可即时报错的子集）：
  rule_timestamp_gaps       时间戳缺口（丢帧——采集丢包）
  rule_timestamp_duplicates 盖章重复（采集粗化，同刻多帧）
  rule_joint_rotation_limit 关节局部旋转角超限（扭曲/反关节的粗探针）
  rule_bone_length_drift    骨长漂移（局部骨架被拖走——刚体被破坏的证据）

诚实边界：
  - 骨长规则只对测量型骨架有意义（Pico/BVH 解析）；FK 产物骨长由刚体
    模型数学保证恒定，跑了也恒为零差异（kinematics.py 已文档化）；
  - 全局漂移（整条骨架被拖走）骨长不变，抓不到——那是 G1.5 慢漂移
    趋势检验的靶子（本地漂移/局部漂移才能被骨长规则抓住）；
  - 旋转限位是粗探针：局部旋转角（相对静止姿态的总旋转量）超阈，
    不做逐关节解剖学限位表——那个需要 URDF/人体模型，Tier 2 接线。
"""

from __future__ import annotations

import math

import numpy as np

from verticals.gait_unit.ir import (
    GaitClip,
    bone_lengths,
    quat_angle,
    quat_conj,
    quat_mul,
)

__all__ = [
    "rule_timestamp_gaps",
    "rule_timestamp_duplicates",
    "rule_joint_rotation_limit",
    "rule_bone_length_drift",
]


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    if not flags.any():
        return []
    idx = np.flatnonzero(flags)
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def rule_timestamp_gaps(clip: GaitClip, k: float = 3.0) -> list[dict]:
    """时间戳缺口：相邻帧间隔 > k × 中位间隔（丢帧——采集丢包）。"""
    findings = []
    if clip.n_frames < 3:
        return findings
    diffs = np.diff(clip.timestamps)
    positive = diffs[diffs > 0]
    if not len(positive):
        return findings
    med = float(np.median(positive))
    if med <= 0:
        return findings
    gap_flags = diffs > k * med
    for s, e in _runs(gap_flags):
        findings.append({
            "rule": "timestamp_gaps", "frames": (int(s), int(e + 1)),
            "gap_s": round(float(diffs[s]), 4),
            "expected_s": round(med, 4),
            "n_missing_approx": max(0, int(round(diffs[s] / med)) - 1),
        })
    return findings


def rule_timestamp_duplicates(clip: GaitClip) -> list[dict]:
    """盖章重复：间隔为 0 的相邻帧段（采集粗化，同刻多帧）。"""
    findings = []
    if clip.n_frames < 2:
        return findings
    dup_flags = np.diff(clip.timestamps) == 0
    for s, e in _runs(dup_flags):
        findings.append({
            "rule": "timestamp_duplicates", "frames": (int(s), int(e + 1)),
            "n_duplicate_frames": int(e - s + 1),
        })
    return findings


def rule_joint_rotation_limit(clip: GaitClip, max_deg: float = 170.0,
                              joints: tuple[str, ...] | None = None,
                              exempt_root: bool = True,
                              rest_rotations: np.ndarray | None = None) -> list[dict]:
    """关节局部旋转角超限（粗探针）：局部旋转相对单位四元数的总旋转角
    超过 max_deg 的帧段。

    局部旋转角 = |角度(quat)|，即相对静止姿态的总偏转——不做逐关节
    解剖学限位表（那个需要人体模型，Tier 2 接线）。默认 170°：正常
    动作极少有单关节相对父系偏转超过它。

    两个必要的归一化（2026-12-03 真实数据复盘）：
      - exempt_root：根关节的"局部旋转"其实是全身朝向，转身 180° 合法，
        对它查 170° 只会产生假阳；默认按 parents<0 识别根并跳过。
      - rest_rotations：源骨架的静止姿态（(J,4) wxyz，如 SOMA 的 BVH 把
        T-pose 朝向烘进通道，absolute_pose=True）。传入后按
        q_rel = q_rest⁻¹ ⊗ q_t 计算偏转，否则 T-pose 本身就会被算成偏转。
    """
    if clip.rotations is None:
        return [{"rule": "joint_rotation_limit", "skipped": True,
                 "reason": "clip 无旋转数据（点级 IR），规则不适用"}]
    target = joints or clip.joint_names
    limit_rad = math.radians(max_deg)

    roots: set[int] = set()
    if exempt_root:
        if clip.parents is not None:
            roots = {i for i, p in enumerate(clip.parents) if p < 0}
        elif clip.joint_names:
            roots = {0}                      # 无层级信息时按约定首关节为根

    findings = []
    for name in target:
        if name not in clip.joint_names:
            continue
        j = clip.joint_names.index(name)
        if j in roots:
            continue
        angles = []
        for f in range(clip.n_frames):
            q = tuple(clip.rotations[f, j])
            if rest_rotations is not None:
                q = quat_mul(quat_conj(tuple(rest_rotations[j])), q)
            angles.append(quat_angle(q))
        angles = np.array(angles)
        flags = angles > limit_rad
        runs = _runs(flags)
        if runs:
            findings.append({
                "rule": "joint_rotation_limit", "joint": name,
                "max_deg": max_deg,
                "max_observed_deg": round(float(angles.max()) * 180 / math.pi, 1),
                "runs": runs, "n_frames": int(flags.sum()),
            })
    return findings


def rule_bone_length_drift(clip: GaitClip, tol_rel: float = 0.02,
                           min_length_m: float = 0.01) -> list[dict]:
    """骨长漂移：任一骨骼的长度偏离自身中位数超过 tol_rel（相对）的帧段。

    局部漂移（骨架一部分被拖走）会拉长/压短跨区域的骨长——刚体被破坏
    的直接证据。注意：全局漂移（整体平移）骨长不变，此规则抓不到。
    需要 clip.parents（层级），缺失时如实跳过。

    min_length_m：中位长度低于该值的骨直接跳过。相对容差在近零长度上
    会把数值噪声放大成巨幅漂移——LAFAN1 实测出现过 max_dev=1.91（191%）
    的假警，来自毫米级末端骨。1cm 是「真实骨段」的下限。
    """
    if clip.parents is None:
        return [{"rule": "bone_length_drift", "skipped": True,
                 "reason": "clip 无层级（parents=None），骨长规则不适用"}]
    findings = []
    measured = 0
    for bone, seq in bone_lengths(clip).items():
        valid = np.isfinite(seq)
        if valid.sum() < 3:
            continue
        med = float(np.median(seq[valid]))
        if med < min_length_m:
            continue                      # 近零长度：相对漂移不可测
        measured += 1
        dev = np.abs(seq - med) / med
        flags = valid & (dev > tol_rel)
        runs = _runs(flags)
        if runs:
            findings.append({
                "rule": "bone_length_drift", "bone": f"{bone[0]}→{bone[1]}",
                "tol_rel": tol_rel, "median_len": round(med, 4),
                "max_dev": round(float(dev[valid].max()), 4),
                "runs": runs, "n_frames": int(flags.sum()),
            })
    if measured == 0:
        return [{"rule": "bone_length_drift", "skipped": True,
                 "reason": f"所有骨中位长度 < {min_length_m}m，相对漂移不可测"}]
    return findings
