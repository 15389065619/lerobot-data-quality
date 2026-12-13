# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Tier 3 空间级规则：作用于 FK 产物的 GaitClip（需要骨架规格的 FK 先行）。

规则清单：
  compute_foot_contact      足端接触状态机（帮助函数：rules 与导出共用）
  rule_foot_skating         接触期水平速度超阈（脚底打滑——RL 数据经典毒）
  rule_ground_penetration   足端低于地面参考线（需要显式 ground_z；
                            自动地面=min 时本规则恒不触发，见 docstring）
  rule_flight_phase         双脚同时离地的腾空段（信息留痕：跳类动作合法）

约定：
  - 足端锚点名 = URDF 里脚的末端关节锚点（G1 = left/right_ankle_roll_joint）；
  - 地面高度：显式 ground_z 优先；缺省用逐足观测最小 z（此时足端只可能
    等于或高于"地面"，穿透规则退化为 no-op——诚实写进 docstring）；
  - 高动态动作（跳/跑）的腾空与冲击是动作本身，findings 定级为
    信息留痕，是否判缺陷由动作类别 profile 决定（同 Tier 2 的哲学）。
"""

from __future__ import annotations

import numpy as np

from verticals.gait_unit.ir import GaitClip

__all__ = [
    "compute_foot_contact", "rule_foot_skating",
    "rule_ground_penetration", "rule_flight_phase",
]

DEFAULT_FEET = ("left_ankle_roll_joint", "right_ankle_roll_joint")


def _foot_anchors(clip: GaitClip, foot_names: tuple[str, ...]) -> list[int]:
    idx = [clip.joint_names.index(n) for n in foot_names]
    return idx


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    if not flags.any():
        return []
    idx = np.flatnonzero(flags)
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _up_index(clip: GaitClip, up: str | None) -> int:
    """垂直轴索引：显式 up 参数优先，缺省读 clip.source["up_axis"]（BVH=Y-up，
    MotionDecode=Z-up），最终回落 Z。"""
    return "xyz".index(up or clip.source.get("up_axis", "z"))


def compute_foot_contact(clip: GaitClip, foot_names: tuple[str, ...] = DEFAULT_FEET,
                         h_max: float = 0.05, up: str | None = None, *,
                         vertical_speed_max: float | None = None,
                         min_frames: int = 1) -> dict:
    """足端接触状态机：接触 = 足端高度 ≤ 地面参考 + h_max。

    地面参考 = 各足沿垂直轴的观测最小值（站立帧在真实数据里占多数，
    最小值即"脚放地上"的高度，自动吸收踝原点到鞋底的未知偏移）。
    垂直轴：up 参数优先，缺省读 clip.source["up_axis"]（BVH=Y-up，
    MotionDecode=Z-up），最终回落 Z。

    vertical_speed_max：可选的垂直速度门（米/秒）。纯高度阈值会把「摆动期
    贴地掠过」的快脚算成接触；要求竖直方向也接近静止（|v_z| ≤ 门限），
    接触才接近物理接触。注意这里只约束**竖直**速度——水平速度正是打滑
    的判据，不能拿来当接触条件（否则判据自相矛盾）。
    min_frames：接触段最短帧数，短于它的抖动段不算接触（去抖/迟滞）。
    """
    up_i = _up_index(clip, up)
    idx = _foot_anchors(clip, foot_names)
    contact: dict[str, np.ndarray] = {}
    ground: dict[str, float] = {}
    for i, name in zip(idx, foot_names):
        h = clip.positions[:, i, up_i]
        h_ground = float(np.nanmin(h))
        ground[name] = h_ground
        flags = (h - h_ground) <= h_max
        if vertical_speed_max is not None:
            v_up = np.abs(np.gradient(h, 1.0 / clip.fps))
            flags &= v_up <= vertical_speed_max
        if min_frames > 1:
            flags = _debounce(flags, min_frames)
        contact[name] = flags
    return {"feet": foot_names, "ground_z": ground, "contact": contact,
            "up_axis": "xyz"[up_i]}


def _debounce(flags: np.ndarray, min_frames: int) -> np.ndarray:
    """去掉短于 min_frames 的命中段（接触抖动/单帧毛刺）。"""
    if min_frames <= 1:
        return flags
    out = flags.copy()
    for start, end in _runs(flags):
        if end - start < min_frames:
            out[start:end] = False
    return out


def rule_foot_skating(clip: GaitClip, foot_names: tuple[str, ...] = DEFAULT_FEET,
                      h_max: float = 0.05, speed_max: float = 0.4,
                      up: str | None = None, *,
                      contact_vertical_speed_max: float | None = None,
                      min_contact_frames: int = 1) -> list[dict]:
    """接触期水平速度超阈：脚"在地上"却横向移动 = 打滑。

    水平速度 = 垂直轴以外两轴的合速度（np.gradient 中央差分）；
    接触判定复用 compute_foot_contact。

    默认参数保持旧口径（仅高度阈值）。传入 contact_vertical_speed_max /
    min_contact_frames 后，接触标签会先剔除「摆动期贴地掠过」和短抖动段，
    打滑段数随之大幅下降——判据本身不变，变的是接触定义。
    """
    up_i = _up_index(clip, up)
    contact = compute_foot_contact(
        clip, foot_names, h_max, up,
        vertical_speed_max=contact_vertical_speed_max,
        min_frames=min_contact_frames)
    idx = _foot_anchors(clip, foot_names)
    h_axes = [a for a in range(3) if a != up_i]
    findings = []
    for i, name in zip(idx, foot_names):
        xy = clip.positions[:, i, h_axes]
        dt = 1.0 / clip.fps
        speed = np.linalg.norm(np.gradient(xy, dt, axis=0), axis=1)
        skate = contact["contact"][name] & (speed > speed_max)
        runs = _runs(skate)
        if runs:
            findings.append({
                "rule": "foot_skating", "foot": name, "speed_max": speed_max,
                "h_max": h_max,
                "contact_vertical_speed_max": contact_vertical_speed_max,
                "min_contact_frames": min_contact_frames,
                "runs": runs, "max_speed": round(float(speed[skate].max()), 3),
                "n_frames": int(skate.sum()),
            })
    return findings


def rule_ground_penetration(clip: GaitClip, foot_names: tuple[str, ...] = DEFAULT_FEET,
                            ground_z: float | None = None, eps: float = 0.005,
                            up: str | None = None) -> list[dict]:
    """足端低于地面参考线 eps 以上。

    ground_z 必须显式给出（沿垂直轴的地面高度）；不给出时规则退化为
    no-op 并在 findings 里如实记录——自动地面 = 观测最小值，数学上不存在
    "低于它"的帧，硬造一个假警报就是自欺。
    """
    up_i = _up_index(clip, up)
    if ground_z is None:
        return [{"rule": "ground_penetration", "skipped": True,
                 "reason": "未提供世界系地面高度 ground_z；自动地面=观测最小值时穿透不可能发生"}]
    idx = _foot_anchors(clip, foot_names)
    findings = []
    for i, name in zip(idx, foot_names):
        h = clip.positions[:, i, up_i]
        bad = np.isfinite(h) & (h < ground_z - eps)
        runs = _runs(bad)
        if runs:
            findings.append({"rule": "ground_penetration", "foot": name,
                             "ground_z": ground_z, "eps": eps,
                             "runs": runs, "n_frames": int(bad.sum()),
                             "min_h": round(float(np.nanmin(h)), 4)})
    return findings


def rule_flight_phase(clip: GaitClip, foot_names: tuple[str, ...] = DEFAULT_FEET,
                      h_max: float = 0.05, min_frames: int = 6,
                      up: str | None = None) -> list[dict]:
    """双脚同时离地 ≥ min_frames 的腾空段（信息留痕：跳/跑类动作合法）。"""
    contact = compute_foot_contact(clip, foot_names, h_max, up)
    feet = contact["feet"]
    airborne = np.ones(clip.n_frames, dtype=bool)
    for name in feet:
        airborne &= ~contact["contact"][name]
    runs = _runs(airborne)
    long_runs = [(s, e) for s, e in runs if e - s >= min_frames]
    if not long_runs:
        return []
    return [{"rule": "flight_phase", "feet": feet, "runs": long_runs,
             "longest_s": round((max(e - s for s, e in long_runs)) / clip.fps, 3),
             "n_runs": len(long_runs),
             "note": "信息留痕：跳/跑类动作的腾空是动作本身，是否异常由动作类别定"}]
