# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""findings → 区间聚合：把逐帧证据折成人工审核可读的 [start, end) 段。

规则层的证据粒度并不统一（这是历史事实，不在本模块改判）：
  - 多数规则给 "runs": [(s, e), ...]，半开区间，e 不含；
  - timestamp_gaps / timestamp_duplicates 给 "frames": (s, e)；
  - constant_channel 只有整通道结论，没有帧区间。

本模块只做「口径归一 + 合并 + 汇总」，不重新判定命中、不改任何阈值。
区间是审核台和工单的自然单位（「第 512–561 帧打滑」），也是 policy 层
判断「这条规则在这条数据上有多吵」的直接输入。

合并规则：半开区间 [s, e)；后一段 start ≤ 前一段 end + gap_tolerance 即合并。
gap_tolerance 用于把被单帧正常段切碎的报警重新接起来（默认 0 = 严格连续）。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

__all__ = [
    "extract_intervals",
    "merge_intervals",
    "rule_intervals",
    "summarize_rule_intervals",
]

# 半开区间，与规则层 runs/frames 的既有口径一致
Interval = tuple[int, int]

# 各规则用来声明「总共命中了多少帧」的字段名；用于识别 runs 是否被截断
_COUNT_KEYS = ("n_flagged", "n_nan", "n_violations", "n_frames",
               "n_duplicate_frames")


def _as_interval(value: object) -> Interval | None:
    """把 (start, end) / [start, end] 归一成半开区间；非法或空区间返回 None。"""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        start, end = int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return None
    return (start, end) if end > start else None


def extract_intervals(finding: dict) -> list[Interval]:
    """从单条 finding 里抽出帧区间（不合并、不排序）。

    优先读 "runs"；没有则读 "frames"（二元素 = 单一区间，整数列表 = 逐帧）；
    最后兜底 "frame"（单帧）。skipped 的 finding 没有帧证据，直接返回空。
    """
    if not isinstance(finding, dict) or finding.get("skipped"):
        return []

    runs = finding.get("runs")
    if isinstance(runs, (list, tuple)):
        out = [iv for iv in (_as_interval(item) for item in runs) if iv]
        if out:
            return out

    frames = finding.get("frames")
    if isinstance(frames, (list, tuple)):
        single = _as_interval(frames)
        if single is not None:
            return [single]
        out = []
        for frame in frames:
            try:
                f = int(frame)
            except (TypeError, ValueError):
                continue
            out.append((f, f + 1))
        if out:
            return out

    frame = finding.get("frame")
    try:
        f = int(frame)
    except (TypeError, ValueError):
        return []
    return [(f, f + 1)]


def merge_intervals(intervals: Iterable[Interval], *,
                    gap_tolerance: int = 0,
                    min_length: int = 1) -> list[Interval]:
    """排序并合并相邻/重叠区间；间隔 ≤ gap_tolerance 视为连续。

    min_length 按合并后的长度过滤，用于丢掉孤立单帧（默认 1 = 全保留，
    过滤是使用方的显式选择，不在默认路径上悄悄丢证据）。
    """
    if gap_tolerance < 0:
        raise ValueError("gap_tolerance 不能为负")
    if min_length < 1:
        raise ValueError("min_length 至少为 1")

    ordered = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    merged: list[Interval] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + gap_tolerance:
            # 与上一段相连：只延长右端点，起点保持最早的
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [(s, e) for s, e in merged if e - s >= min_length]


def rule_intervals(findings: Sequence[dict], *,
                   gap_tolerance: int = 0,
                   min_length: int = 1) -> list[Interval]:
    """同一规则下所有 finding（不同 marker/通道/骨骼）的并集区间。

    审核台看的是「这条规则在这一集里到底有几段异常」，不关心是哪条通道，
    所以这里做并集；逐通道明细仍保留在 findings 原文里。
    """
    collected: list[Interval] = []
    for finding in findings:
        collected.extend(extract_intervals(finding))
    return merge_intervals(collected, gap_tolerance=gap_tolerance,
                           min_length=min_length)


def _is_truncated(finding: dict, intervals: list[Interval]) -> bool:
    """判断单条 finding 的 runs 是否被规则层截断。

    规则层对高发 finding 会截断 runs（如 marker_dropout 只留前 10 段），
    但通常会同时给出命中帧总数。区间长度和 < 声明总数 ⇒ 证据不全，
    这里如实标记，避免把「截断」误当成「就这么少」。
    """
    hint = None
    for key in _COUNT_KEYS:
        value = finding.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            hint = value
            break
    if hint is None:
        return False
    covered = sum(e - s for s, e in intervals)
    return covered < hint


def summarize_rule_intervals(findings: dict[str, list], *,
                             n_frames: int | None = None,
                             gap_tolerance: int = 2,
                             min_length: int = 1) -> dict[str, dict]:
    """按规则汇总区间：段数、覆盖帧数、覆盖率、是否截断。

    只输出至少有一段命中的规则；零命中的规则请读 n_findings（存在但为空），
    两者语义不同，不能互相替代。n_frames 缺失时 coverage 为 None。
    """
    total_frames = int(n_frames) if n_frames else None
    summary: dict[str, dict] = {}

    for rule, items in findings.items():
        if not isinstance(items, list) or not items:
            continue

        intervals: list[Interval] = []
        truncated = False
        for finding in items:
            if not isinstance(finding, dict):
                continue
            own = extract_intervals(finding)
            if total_frames:
                # 规则层可能给到 [s, T] 这种贴边区间，统一夹到帧数范围内
                own = [(max(0, s), min(total_frames, e)) for s, e in own
                       if min(total_frames, e) > max(0, s)]
            intervals.extend(own)
            truncated = truncated or _is_truncated(finding, own)

        merged = merge_intervals(intervals, gap_tolerance=gap_tolerance,
                                 min_length=min_length)
        if not merged:
            continue

        covered = sum(e - s for s, e in merged)
        entry: dict = {
            "n_intervals": len(merged),
            "total_frames": covered,
            "coverage": round(covered / total_frames, 4) if total_frames else None,
            "intervals": [[s, e] for s, e in merged],
        }
        if truncated:
            entry["truncated"] = True
        summary[rule] = entry

    return summary