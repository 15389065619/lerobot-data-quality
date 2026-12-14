# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""点云逐帧质检规则：8 条规则的实现。"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ..config import cfg_get
from .context import PointCloudContext
from .types import FrameResult, FramesKey, RULE_MAP
from .utils import to_matrix, xyz

LOG = logging.getLogger(__name__)

# 邻域计数的体素哈希护栏：体素坐标跨度与候选对数超过上限时回退全配对
# （跨度上限同时保证 int64 编码 key = (x*side + y)*side + z 不会溢出）
_MAX_VOXEL_SPAN = 1_000_000
_MAX_NEIGHBOR_PAIRS = 4_000_000


def evaluate_frame(points: np.ndarray, key: FramesKey, ctx: PointCloudContext) -> FrameResult:
    """单帧规则判定。points: (N, D)，前三列是 xyz。"""
    pts = to_matrix(points)
    ep, fi = key
    n = int(pts.shape[0])
    res = FrameResult(episode_index=ep, frame_index=fi, point_count=n, valid_count=n)
    if n == 0:
        res.add("pc_empty_or_sparse", point_count=0, valid_count=0,
                note="该帧没有任何点")
        res.metrics = {"point_count": 0, "valid_count": 0}
        return res

    finite_mask = np.isfinite(pts).all(axis=1)
    non_finite = int((~finite_mask).sum())
    finite = pts[finite_mask]
    valid_count = int(finite.shape[0])
    res.valid_count = valid_count

    coords = xyz(finite)
    centroid = locate(coords, ctx)
    diag = float(np.linalg.norm(np.max(coords, axis=0) - np.min(coords, axis=0))) if len(coords) > 1 else 0.0

    metrics: dict[str, Any] = {
        "point_count": n,
        "valid_count": valid_count,
        "non_finite_ratio": round(non_finite / n, 5),
        "bbox_diag": round(diag, 5),
        "centroid": [round(float(x), 5) for x in centroid],
    }
    res.metrics = metrics

    if non_finite:
        res.add("pc_non_finite", non_finite=non_finite,
                non_finite_ratio=round(non_finite / n, 5),
                affected_points=non_finite, note="过滤后需补点，保持固定点数")

    if valid_count < ctx.min_points:
        res.add("pc_empty_or_sparse", point_count=n, valid_count=valid_count,
                min_points=ctx.min_points,
                note="有效点不足以重建几何，建议整帧丢弃/占位")
        return res

    if len(coords) >= 2 and diag <= float(cfg_get(ctx.config, "pointcloud.degenerate_diag", 1e-3)):
        res.add("pc_degenerate", bbox_diag=round(diag, 8),
                note="包围盒尺度≈0，点云坍缩为一个点或一条线")
        return res

    dup_ratio = duplicate_ratio(coords, ctx.duplicate_decimals)
    metrics["duplicate_ratio"] = round(dup_ratio, 5)
    if dup_ratio > ctx.max_duplicate_ratio:
        res.add("pc_duplicate", duplicate_ratio=round(dup_ratio, 5),
                max_allowed=ctx.max_duplicate_ratio,
                duplicate_points=int(round(dup_ratio * len(coords))))

    if ctx.outlier_radius > 1e-6:
        outlier_ratio_val = outlier_ratio(coords, ctx.outlier_radius, ctx.outlier_min_neighbors)
        metrics["outlier_ratio"] = round(outlier_ratio_val, 5)
        if outlier_ratio_val > ctx.max_outlier_ratio:
            res.add("pc_outliers", outlier_ratio=round(outlier_ratio_val, 5),
                    radius=round(ctx.outlier_radius, 5),
                    min_neighbors=ctx.outlier_min_neighbors,
                    max_allowed=ctx.max_outlier_ratio,
                    outlier_points=int(round(outlier_ratio_val * len(coords))))

    if ctx.workspace_lower is not None and ctx.workspace_upper is not None:
        outside = outside_ratio(coords, ctx.workspace_lower, ctx.workspace_upper)
        metrics["outside_ratio"] = round(outside, 5)
        if outside > ctx.max_outside_ratio:
            res.add("pc_out_of_bounds", outside_ratio=round(outside, 5),
                    max_allowed=ctx.max_outside_ratio,
                    workspace_lower=[round(float(x), 4) for x in ctx.workspace_lower],
                    workspace_upper=[round(float(x), 4) for x in ctx.workspace_upper])

    if ctx.dim >= 6:
        color_bad = color_bad_ratio(finite[:, 3:6], ctx.color_scale)
        metrics["color_bad_ratio"] = round(color_bad, 5)
        if color_bad > ctx.color_max_bad_ratio:
            res.add("pc_color_invalid", bad_ratio=round(color_bad, 5),
                    color_scale=ctx.color_scale,
                    max_allowed=ctx.color_max_bad_ratio,
                    note=f"颜色应在 [0, {ctx.color_scale:g}] 范围内")

    return res


def apply_temporal_rule(results: dict[FramesKey, FrameResult], ctx: PointCloudContext) -> None:
    """按 episode 计算去重质心的相邻帧跳变；阈值 = max(abs_jump, median × mad_k)。"""
    if not ctx.temporal_abs_jump and not ctx.temporal_mad_k:
        return
    by_ep: dict[int, list[FrameResult]] = {}
    for res in results.values():
        by_ep.setdefault(res.episode_index, []).append(res)

    # 只用位置度量可信的帧：空帧/退化/非有限值/离群点会污染质心。
    # 越界帧不排除——整帧刚体漂移（坐标系切换）正是要在这里捕获，越界只是它的症状。
    unreliable = {"pc_empty_or_sparse", "pc_degenerate", "pc_non_finite", "pc_outliers"}
    for ep, frames in by_ep.items():
        frames = [r for r in frames if not (set(r.reasons) & unreliable)]
        frames.sort(key=lambda r: r.frame_index)
        if len(frames) < 2:
            continue
        centroids = np.asarray([r.metrics.get("centroid") or [np.nan, np.nan, np.nan]
                                for r in frames], dtype=float)
        jumps = np.linalg.norm(np.diff(centroids, axis=0), axis=1)
        jumps = jumps[np.isfinite(jumps)]
        if jumps.size == 0:
            continue
        median = float(np.median(jumps))
        threshold = max(ctx.temporal_abs_jump, median * ctx.temporal_mad_k)
        if median <= 0:
            threshold = max(ctx.temporal_abs_jump, 1e-6)
        for i, jump in enumerate(np.linalg.norm(np.diff(centroids, axis=0), axis=1)):
            if not np.isfinite(jump) or jump <= threshold:
                continue
            res = frames[i + 1]
            res.add("pc_temporal_jump", jump=round(float(jump), 5),
                    threshold=round(threshold, 5), median_jump=round(median, 5),
                    note="质心突变，可能是跟踪丢失/坐标系切换；需回放确认")


# 几何工具
def neighbor_counts(coords: np.ndarray, radius: float) -> np.ndarray:
    """每个点在半径内的邻居数（不含自己）。

    体素哈希：以 radius 为体素边长，半径内的点必然落在 27 邻域体素内，
    因此只需对邻域候选点算距离，复杂度从 O(n²) 降到 O(n·k)。
    距离表达式与阈值比较和全配对写法完全一致，计数逐点相同（单测固定）；
    坐标跨度异常或候选对过多时回退全配对，保证内存有界。
    """
    n = len(coords)
    if n < 2 or radius <= 0:
        return np.zeros(n, dtype=np.int32)
    r2 = radius * radius
    cells = np.floor(coords / radius).astype(np.int64)
    extent = cells.max(axis=0) - cells.min(axis=0)
    if int(extent.max()) > _MAX_VOXEL_SPAN:
        return _pairwise_counts(coords, radius)
    side = int(extent.max()) + 3
    shifted = cells - cells.min(axis=0) + 1
    keys = (shifted[:, 0] * side + shifted[:, 1]) * side + shifted[:, 2]
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]

    # 27 个邻域偏移合成一次查询：offset 用同一个进制编码，直接加在 key 上
    offsets = np.array(
        [dx * side * side + dy * side + dz
         for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
        dtype=np.int64,
    )
    targets = (keys[:, None] + offsets[None, :]).ravel()
    lo = np.searchsorted(sorted_keys, targets, side="left")
    hi = np.searchsorted(sorted_keys, targets, side="right")
    sizes = hi - lo
    total = int(sizes.sum())
    if total == 0:
        return np.zeros(n, dtype=np.int32)
    if total > _MAX_NEIGHBOR_PAIRS:
        return _pairwise_counts(coords, radius)

    # 把「每个点 × 27 个邻域」的变长候选展开成 (i, j) 对，一次算完距离
    i_idx = np.repeat(np.repeat(np.arange(n), offsets.size), sizes)
    start = np.repeat(lo - np.concatenate(([0], np.cumsum(sizes)[:-1])), sizes)
    j_idx = order[start + np.arange(total)]
    d2 = ((coords[i_idx] - coords[j_idx]) ** 2).sum(axis=1)
    counts = np.bincount(i_idx[d2 <= r2], minlength=n).astype(np.int64)
    counts -= 1  # 自身配对只出现在 offset=(0,0,0) 里，每点恰好一次
    return counts.astype(np.int32)


def _pairwise_counts(coords: np.ndarray, radius: float) -> np.ndarray:
    """全配对兜底实现（含内存分块），用于极端坐标跨度/超密点云。"""
    n = len(coords)
    counts = np.empty(n, dtype=np.int32)
    if n < 2:
        return np.zeros(n, dtype=np.int32)
    r2 = radius * radius
    block = max(1, int(4_000_000 // max(n, 1)))
    for start in range(0, n, block):
        sub = coords[start:start + block]
        d2 = ((sub[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
        counts[start:start + block] = (d2 <= r2).sum(axis=1) - 1
    return counts


def outlier_mask(coords: np.ndarray, radius: float, min_neighbors: int) -> np.ndarray:
    """返回布尔掩码：True 表示该点是离群点。"""
    if len(coords) < 2 or radius <= 0:
        return np.zeros(len(coords), dtype=bool)
    return neighbor_counts(coords, radius) < max(1, min_neighbors)


def unique_coords(coords: np.ndarray, decimals: int) -> np.ndarray:
    """按 decimals 量化后去重（返回首次出现的原始坐标），用于密度无关的位置统计。"""
    if len(coords) < 2:
        return coords
    _, first = np.unique(np.round(coords, decimals), axis=0, return_index=True)
    return coords[np.sort(first)]


def locate(coords: np.ndarray, ctx: PointCloudContext) -> np.ndarray:
    """帧位置度量（中位数），供时间跳变规则做相邻帧比较。

    - 先按 duplicate_decimals 去重：每个空间位置只计一次权重，重复率变化不会被误判成位移；
    - 再优先只用工作空间内的点：少量越界/离群点拖不动位置；若多数点已在界外
      （整帧刚体漂移），退回全点中位数，交给时间跳变规则捕获而不是就地抹平。
    """
    if len(coords) == 0:
        return np.zeros(3, dtype=float)
    uniq = unique_coords(coords, ctx.duplicate_decimals)
    if ctx.workspace_lower is not None and ctx.workspace_upper is not None:
        inside = uniq[np.all((uniq >= ctx.workspace_lower) & (uniq <= ctx.workspace_upper), axis=1)]
        if len(inside) * 2 >= len(uniq):
            return np.median(inside, axis=0)
    return np.median(uniq, axis=0)


def duplicate_ratio(coords: np.ndarray, decimals: int) -> float:
    """计算重复点比例。"""
    if len(coords) < 2:
        return 0.0
    q = np.round(coords, decimals)
    return float(1.0 - len(np.unique(q, axis=0)) / len(q))


def outlier_ratio(coords: np.ndarray, radius: float, min_neighbors: int) -> float:
    """整帧离群点比例。"""
    if len(coords) < 2 or radius <= 0:
        return 0.0
    return float((outlier_mask(coords, radius, min_neighbors)).mean())


def outside_ratio(coords: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """超出工作空间包围盒的点比例。"""
    if len(coords) == 0:
        return 0.0
    outside = np.any((coords < lower) | (coords > upper), axis=1)
    return float(outside.mean())


def color_bad_ratio(colors: np.ndarray, scale: float) -> float:
    """颜色通道越界的点比例。"""
    if colors.size == 0:
        return 0.0
    bad = ~np.isfinite(colors) | (colors < 0) | (colors > scale)
    return float(bad.any(axis=1).mean())
