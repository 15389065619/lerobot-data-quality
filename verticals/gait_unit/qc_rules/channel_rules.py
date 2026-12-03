# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Tier 1 通道级 QC 规则：只依赖 MotionClip（通道名 + T×D 数值），零骨骼知识。

规则清单（每条返回 findings 列表，dict 留痕，无副作用）：
  rule_mad_jump          每通道局部稳健 Z 跳变（滑动窗口 median/MAD，代码独立）
  rule_nan_runs          NaN 缺测段（连续长度分档留痕）
  rule_constant_channel  常值/死通道（方差为零，跳变规则对它天然失明，单列）
  rule_range_check       通道值域检查（limits 缺省 None=跳过；Tier 2 接 G1 URDF 限位表）

约定：
  - NaN 不参与 MAD 统计（用 nanmedian/nan-abs），但会被 nan 规则单独留痕；
  - findings 的 frame 下标一律 [start, end) 左闭右开；
  - 规则无处置权：findings 只进报告/复核队列， disposition 由 policy 层决定。
"""

from __future__ import annotations

import fnmatch
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from verticals.gait_unit.motion import MotionClip

__all__ = ["rule_mad_jump", "rule_nan_runs", "rule_constant_channel", "rule_range_check"]

_MAD_SCALE = 1.4826  # 使 MAD 在正态假设下无偏于标准差


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """布尔序列 → 连续 True 段 [(start, end)，左闭右开]。"""
    if not flags.any():
        return []
    idx = np.flatnonzero(flags)
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _local_median_mad(x: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """逐帧滑动窗口的中位数与 MAD（向量化，sliding_window_view 零拷贝取窗）。

    边界用 reflect 填充：不复制边缘帧，避免首帧飞点被镜像放大后污染中位数。
    无 NaN 时走 np.median（快）；有 NaN 才退到 nanmedian，并忽略"整窗全 NaN"
    的告警（该帧 z 保持 NaN，不参与判跳）。
    """
    pad = window // 2
    xp = np.pad(x, pad, mode="reflect") if x.size > 1 else x
    win = sliding_window_view(xp, window)
    med_fn = np.nanmedian if np.isnan(x).any() else np.median
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = med_fn(win, axis=1)
        mad = med_fn(np.abs(win - med[:, None]), axis=1)
    return med, mad


def rule_mad_jump(clip: MotionClip, k: float = 6.0,
                  skip_channel_patterns: list[str] | None = None,
                  window_size: int = 31,
                  mad_floor_rel: float = 1e-2,
                  mad_floor_abs: float = 1e-6) -> list[dict]:
    """每通道局部稳健 Z 跳变：|x−局部median| / 局部MAD > k 判跳变。

    为什么用局部而非全局（2026-12-03 BONES-SEED 复盘后的升级）：
    全局 median/MAD 假设通道只有一个主分布。手指"0° 保持 → 90° 保持"这种
    双峰通道的全局 MAD 由两簇间距主导，保持段的静止帧会被判成离群
    （LAFAN1 实测 45,786 帧×关节误报）。局部窗口只和"当前上下文"比较：
    换姿态过程落在窗口内，局部 MAD 随之变大，不会误报；而单帧飞点的
    局部偏差远大于邻域抖动，仍会被抓住。

    为什么不用一阶差分（方案二）：跳高样本实测差分口径在 23 个通道报
    944 帧（踝关节角速度），快速但连续的屈膝/摆臂被当成"突变"——
    速度阈值无法区分"动作快"和"数据坏"。局部窗口保留了"相对姿态上下文
    是否离谱"的语义，精度更高。

    window_size：滑动窗口总帧数（默认 31，约 ±15 帧）。奇数更利于中位数；
    偶数会 +1 修正。复杂度 O(T·W)，纯 NumPy 向量化；逐通道处理使峰值内存
    只占一个通道的 (T×W) 矩阵，不随通道数增长。

    skip_channel_patterns：fnmatch 模式，匹配的通道整条跳过（不做统计）。
    用于动作类别分档，详见 profiles.py；局部口径下 root 位移通常已不再误报，
    该参数保留为动作档位的兜底。

    mad_floor_rel / mad_floor_abs：局部 MAD 的安全下限 =
    max(mad_floor_abs, mad_floor_rel·通道值域)。下限解决两类退化：
      1) 完美常值窗口的 MAD=0（常值段里的单帧飞点仍需可检）；
      2) 量化台阶（如 0.01 rad）让 MAD 掉到 0 附近，普通动作被放大成 z=1e2+。
    下限是"夹值"而非"跳过"：局部偏差天然小于全量值域的一半，不会像全局
    口径那样因夹值导致任何通道都在极值帧报警。

    MAD=0 的常值通道由 rule_constant_channel 单独留痕；NaN 不参与统计。
    """
    patterns = skip_channel_patterns or []
    w = int(window_size)
    if w < 3 or clip.n_frames < 2:
        return []
    if w % 2 == 0:
        w += 1                                   # 奇窗口，中位数无偏
    findings = []
    for d, name in enumerate(clip.channel_names):
        if any(fnmatch.fnmatch(name, pat) for pat in patterns):
            continue
        x = clip.channels[:, d].astype(float, copy=False)
        valid = np.isfinite(x)
        if not valid.any():
            continue
        span = float(np.nanmax(x[valid]) - np.nanmin(x[valid]))
        if span <= 0:
            continue                             # 常值通道交给 constant 规则
        med, mad = _local_median_mad(x, w)
        floor = max(float(mad_floor_abs), float(mad_floor_rel) * span)
        z = np.abs(x - med) / (_MAD_SCALE * np.maximum(mad, floor))
        z[~np.isfinite(z)] = 0.0                 # NaN 帧不判跳变
        flags = z > k
        runs = _runs(flags)
        if runs:
            findings.append({
                "rule": "mad_jump", "channel": name, "k": k,
                "window_size": w,
                "span": span,
                "mad_floor": floor,
                "mad_p50": round(float(np.nanmedian(mad)), 6),
                "runs": runs, "n_flagged": int(flags.sum()),
                "max_z": round(float(z.max()), 2),
            })
    return findings


def rule_nan_runs(clip: MotionClip) -> list[dict]:
    """NaN 缺测段：逐通道列出连续缺测段与占比。"""
    findings = []
    for d, name in enumerate(clip.channel_names):
        nan_flags = ~np.isfinite(clip.channels[:, d])
        n_nan = int(nan_flags.sum())
        if n_nan == 0:
            continue
        runs = _runs(nan_flags)
        findings.append({
            "rule": "nan_runs", "channel": name,
            "n_nan": n_nan, "ratio": round(n_nan / clip.n_frames, 4),
            "runs": runs,
            "longest_run": max((e - s for s, e in runs), default=0),
        })
    return findings


def rule_constant_channel(clip: MotionClip, tol: float = 1e-12) -> list[dict]:
    """常值/死通道：max−min ≤ tol 的通道（传感器冻结/写死）。"""
    findings = []
    for d, name in enumerate(clip.channel_names):
        x = clip.channels[:, d]
        valid = x[np.isfinite(x)]
        if len(valid) < 2:
            continue
        span = float(valid.max() - valid.min())
        if span <= tol:
            findings.append({"rule": "constant_channel", "channel": name,
                             "span": span, "value": float(np.nanmedian(valid))})
    return findings


def rule_range_check(clip: MotionClip,
                     limits: dict[str, tuple[float, float]] | None = None) -> list[dict]:
    """通道值域检查：limits = {通道名: (下限, 上限)}；未列出的通道跳过。

    Tier 2 接线点：把 G1 URDF 的关节限位表填进来后，本规则升级为
    生理/机械限位检查。现在接口先固化。
    """
    if not limits:
        return []
    findings = []
    for d, name in enumerate(clip.channel_names):
        if name not in limits:
            continue
        lo, hi = limits[name]
        x = clip.channels[:, d]
        bad = np.isfinite(x) & ((x < lo) | (x > hi))
        runs = _runs(bad)
        if runs:
            findings.append({"rule": "range_check", "channel": name,
                             "lo": lo, "hi": hi, "runs": runs,
                             "n_violations": int(bad.sum())})
    return findings
