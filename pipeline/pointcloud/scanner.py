# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""点云扫描：串行/并行流式逐帧校验，带断点续传缓存。"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from ..config import cfg_get
from ..manifest import config_digest
from ..shard import ShardProcessor, run_shards
from .context import PointCloudContext
from .types import FramesKey, FrameResult
from .utils import jsonable, to_matrix

LOG = logging.getLogger(__name__)

INDEX_COLUMNS = ("episode_index", "frame_index")


class PointCloudFrames(ShardProcessor):
    """点云逐帧规则算子：一个分片（batch / row group）进，逐帧结论出。

    分片怎么切由 pipeline.shard 的 backend 决定，这里只描述「一批行怎么算」，
    串行与并发因此共享同一份判据，不会各写一遍。
    """

    def __init__(self, ctx: PointCloudContext) -> None:
        self._ctx = ctx

    def columns(self, path: Path | str, names: list[str]) -> list[str] | None:
        return _scan_columns(names, self._ctx, path)

    def process(self, table) -> list[FrameResult]:
        ctx = self._ctx
        data = table.to_pydict()
        return [
            _evaluate_frame(to_matrix(cell), (int(ep), int(fi)), ctx)
            for ep, fi, cell in zip(data["episode_index"], data["frame_index"], data[ctx.feature_key])
        ]


def _scan_columns(names: list[str], ctx: PointCloudContext, path: str | Path) -> list[str] | None:
    """返回可读取的列；缺点云列或索引列时返回 None（跳过该文件，不视为损坏）。"""
    if ctx.feature_key not in names:
        return None
    missing = [c for c in INDEX_COLUMNS if c not in names]
    if missing:
        LOG.warning("点云数据文件缺少索引列 %s，已跳过: %s", missing, Path(path).name)
        return None
    return list(INDEX_COLUMNS) + [ctx.feature_key]


def _evaluate_frame(points, key, ctx):
    """Late-binding wrapper: lets tests monkeypatch pipeline.pointcloud.evaluate_frame."""
    from . import evaluate_frame as _eval
    return _eval(points, key, ctx)


def scan(
    files: list[Path], ctx: PointCloudContext, *, max_frames: int | None = None,
    cache: "ScanCache | None" = None,
) -> tuple[dict[FramesKey, FrameResult], dict[str, str], list[dict[str, Any]]]:
    """串行流式扫描（分片算子 + 主进程 backend）。

    毒数据防冲击：单个 parquet 损坏（截断/schema 异常/缺列读失败）记录进
    corrupted 并跳过，不再中断整个点云阶段；断点续传：cache 命中且文件
    指纹未变时直接复用上次的逐帧结论。
    """
    results, corrupted = _scan(files, ctx, workers=1, max_frames=max_frames, cache=cache)
    return results, scan_skipped(ctx), corrupted


def scan_skipped(ctx: PointCloudContext) -> dict[str, str]:
    """扫描前即可确定的规则跳过原因（只看全局上下文，与具体数据无关）。"""
    skipped: dict[str, str] = {}
    if ctx.dim < 6:
        skipped["pc_color_invalid"] = "点云维度 < 6，没有颜色通道"
    if ctx.workspace_lower is None:
        skipped["pc_out_of_bounds"] = "无法推导工作空间包围盒（样本点不足）"
    if ctx.outlier_radius <= 1e-6:
        skipped["pc_outliers"] = "场景尺度≈0，无法推导离群半径"
    return skipped


def _scan(
    files: list[Path], ctx: PointCloudContext, *, workers: int, max_frames: int | None,
    cache: "ScanCache | None",
) -> tuple[dict[FramesKey, FrameResult], list[dict[str, Any]]]:
    """串行/并发共用的归并逻辑：按 (episode, frame) 收集结论、记录损坏、按文件落缓存。

    缓存只在「整个文件跑完且没有损坏」时写入：中途被 --pointcloud_max_frames
    截断的文件不落盘，否则下次会拿半份结论当全量。
    """
    results: dict[FramesKey, FrameResult] = {}
    corrupted: list[dict[str, Any]] = []
    per_file: dict[str, list[FrameResult]] = {}
    broken: set[str] = set()

    pending: list[Path] = []
    for path in files:
        cached = cache.get(path) if cache else None
        if cached is not None:
            for res in cached:
                results[(res.episode_index, res.frame_index)] = res
            continue
        pending.append(path)

    outcomes = run_shards(
        pending, PointCloudFrames(ctx), workers=workers,
        batch_size=max(1, int(cfg_get(ctx.config, "pointcloud.batch_size", 256))),
        desc="点云帧质检", unit="RG" if workers > 1 else "batch",
    )
    for out in outcomes:
        if out.error:
            LOG.error("点云数据文件损坏，已跳过: %s -> %s",
                      Path(out.error.get("file", out.file)).name, out.error.get("error"))
            corrupted.append(out.error)
            broken.add(out.file)
            continue
        if out.closed:
            if cache and out.file not in broken:
                cache.put(Path(out.file), per_file.get(out.file, []))
            continue
        for res in out.rows:
            results[(res.episode_index, res.frame_index)] = res
            per_file.setdefault(out.file, []).append(res)
        # 串行沿用旧语义：按文件序提前截断；并发扫全量后统一截取
        if workers == 1 and max_frames and len(results) >= max_frames:
            LOG.info("--pointcloud_max_frames 生效：只校验前 %d 帧", max_frames)
            break

    results = {k: results[k] for k in sorted(results)}
    if workers > 1 and max_frames and len(results) > max_frames:
        LOG.info("--pointcloud_max_frames 生效：并发模式扫描全量后按 (episode, frame) 截取前 %d 帧",
                 max_frames)
        keys = sorted(results)[:max_frames]
        results = {k: results[k] for k in keys}
    return results, corrupted


class ScanCache:
    """点云逐帧扫描的断点续传缓存（写在 output_dir，不碰源数据集）。

    命中条件（全部满足才复用上次结论）：
      1. 配置指纹一致（阈值/严重度变了结论必须重算）；
      2. 同一特征列、同一解析出的自适应规则上下文（随数据分布变化）；
      3. 文件 stat 未变（路径 + 大小 + mtime_ns，廉价指纹，不读文件内容）。
    损坏修复、新增、改动的文件因指纹变化自动重扫；缓存损坏/写不进时
    静默降级为不缓存，绝不影响主流程。
    """

    VERSION = 1

    def __init__(self, path: Path, config: dict[str, Any], feature_key: str,
                 resolved: dict[str, Any]) -> None:
        self.path = path
        self._envelope = {
            "version": self.VERSION,
            "config_digest": config_digest(config),
            "feature_key": feature_key,
            "resolved": jsonable(resolved),
        }
        self._files: dict[str, dict[str, Any]] = {}
        self._dirty = False
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            LOG.warning("点云扫描缓存无法解析，按首次运行处理: %s", exc)
            return
        meta = {k: payload.get(k) for k in self._envelope}
        if meta == self._envelope:
            self._files = payload.get("files") or {}
            LOG.info("断点续传：载入点云扫描缓存（%d 个文件分片）", len(self._files))
        else:
            LOG.info("配置/特征列/自适应阈值已变化，点云扫描缓存失效，将全量重扫")

    @staticmethod
    def _key(path: Path) -> str:
        try:
            st = path.stat()
            sig = {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        except OSError:
            sig = {"path": str(path), "exists": False}
        return hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]

    def get(self, path: Path) -> list[FrameResult] | None:
        entry = self._files.get(self._key(path))
        if not entry:
            return None
        return [FrameResult.from_dict(d) for d in entry.get("frames") or []]

    def put(self, path: Path, frames: list[FrameResult]) -> None:
        self._files[self._key(path)] = {
            "file": str(path),
            "frames": [jsonable(r.to_dict()) for r in frames],
        }
        self._dirty = True

    def save(self) -> None:
        if not self._dirty and self.path.is_file():
            return
        payload = dict(self._envelope)
        payload["files"] = self._files
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(payload, ensure_ascii=False, default=str),
                                 encoding="utf-8")
            LOG.info("点云扫描缓存已保存: %s（%d 个文件分片）", self.path, len(self._files))
        except OSError as exc:
            LOG.warning("点云扫描缓存写入失败（不影响本次结果）: %s", exc)


def scan_parallel(
    files: list[Path], ctx: PointCloudContext, *, max_frames: int | None, workers: int,
    cache: "ScanCache | None" = None,
) -> tuple[dict[FramesKey, FrameResult], dict[str, str], list[dict[str, Any]]]:
    """按 (parquet 文件, row group) 分片并发扫描，主进程按 (episode, frame) 归并。

    与串行 scan 的唯一语义差异在 --pointcloud_max_frames：串行是按文件序
    提前截断，并发是扫描全量后按 (episode_index, frame_index) 排序截取，
    两者各自确定，但截断窗口可能不同（max_frames 只是调试开关，不影响全量结果）。
    """
    results, corrupted = _scan(files, ctx, workers=workers, max_frames=max_frames, cache=cache)
    return results, scan_skipped(ctx), corrupted
