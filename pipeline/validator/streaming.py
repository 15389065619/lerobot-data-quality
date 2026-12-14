# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""流式（分片）质检：不把整张逐帧表读进内存。

适用场景：10–50GB 的 LeRobot 数据集在 16–24GB 内存 / 机械盘上跑质检。
做法是两遍扫描 data/*.parquet，每次只驻留一个文件：

  Pass 1（数据集级上下文）
    - 全局帧数：按文件累计每个 episode 的实际行数（与内存模式一致，meta 只做兜底）
    - action 跳变阈值：只采样前 N 个 episode 的 action（streaming.action_sample_episodes）
    - global index 连续性：只累计 (行数, 去重个数, min, max, NaN 数)
    - 重复 episode 指纹：fp -> 首次出现的 episode，必须覆盖全量才能识别跨文件重复

  Pass 2（逐 episode 规则）
    - 直接复用内存模式的 `_validate_non_video`，保证规则与严重度完全一致
    - 跨 parquet 文件的 episode 先聚合全部分片再整体校验（Pass 1 顺便统计，
      零额外 IO）；单文件 episode 占绝大多数，保持「读一个校一个」的流式路径
    - 同时累计 frames_by_episode、state 全量 sum/count（stats 时效性）与
      state/action 的 min/max/mean/NaN/Inf
    - 最后统一跑视频探针（仍有界并发）

与内存模式的差异只有一处：action 阈值来自采样而非全量。样本足够大时
（默认 200 个 episode）median/MAD 已经稳定，报告里的 resolved_thresholds 会如实记录。
stats.json 时效性不做采样：Pass 2 本来就逐行读 state，顺便累计 sum/count 即可得到
全量精确均值，避免「前 N 集」与全量分布不同造成的假阳性/假阴性。
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..config import cfg_get, load_config
from ..loader import (
    ACTION_KEY,
    STATE_KEY,
    TASK_INDEX_KEY,
    DatasetFormatError,
    LeRobotDatasetView,
    iter_frame_chunks,
)
from .context import (
    _align_dims,
    _as_float_matrix,
    _annotate_reconciliation,
    _episode_alignment_issue,
    _index_continuity_issue,
    _resolve_frame_bounds,
    _stats_staleness_issue,
    _thresholds_from_arrays,
    scale_frames,
)
from .probes import FFMPEG, FFPROBE
from .types import DatasetIssue, EpisodeResult, ValidationResult

LOG = logging.getLogger(__name__)

PASS1_COLUMNS = ("episode_index", "frame_index", "index", ACTION_KEY, STATE_KEY)
PASS2_COLUMNS = ("episode_index", "frame_index", "timestamp", ACTION_KEY, STATE_KEY, TASK_INDEX_KEY)


def _episode_key(raw: Any) -> int | None:
    """把 groupby 的分组键转成 int；NaN/Inf/字符串等脏值返回 None。"""
    try:
        num = float(raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(num) or not num.is_integer():
        return None
    return int(num)


def validate_dataset_streaming(
    dataset: LeRobotDatasetView,
    config: dict[str, Any] | None = None,
    *,
    prior: Mapping[int, EpisodeResult] | None = None,
    only: Iterable[int] | None = None,
) -> ValidationResult:
    """与 validate_dataset 同签名的流式实现（入参语义一致）。"""
    # 避免与包 __init__ 循环导入：运行期再取共享的逐 episode 实现
    from . import _corrupted_episode_map, _refresh_duplicate, _run_video_checks, _validate_non_video

    config = config or load_config(robot_type=dataset.info.get("robot_type"))
    columns = set(dataset.column_names)
    skipped: dict[str, str] = {}

    blank_enabled = bool(cfg_get(config, "blank_video.enabled", True)) and FFMPEG is not None
    if not blank_enabled:
        skipped["blank_video"] = "未找到 ffmpeg 或已禁用视频内容检测"
    precise = bool(cfg_get(config, "probe.precise", False))
    if not FFPROBE:
        skipped["frame_mismatch"] = "未找到 ffprobe，跳过视频帧对齐"
    if not dataset.video_features:
        skipped["frame_mismatch"] = "数据集中没有视频特征（图像逐帧嵌在 parquet 中，无法按视频定位）"
        skipped["blank_video"] = "数据集中没有视频特征"
    if not dataset.locator_available:
        why = ("meta 与 data 的 episode 编号空间不一致且无法可靠映射，"
               "视频窗口与任务无法定位——属「不可评估」，非数据异常")
        skipped["frame_mismatch"] = why
        skipped["missing_task"] = why

    stream_eps = _streamed_episodes(dataset)
    corrupted: list[dict[str, str]] = []
    ctx, skipped_extra, spanning = _build_context(
        dataset, config, columns, stream_eps=stream_eps, corrupted=corrupted
    )
    skipped.update(skipped_extra)

    cameras = dataset.video_features[: int(cfg_get(config, "probe.max_cameras", 3))]
    max_probes = int(cfg_get(config, "blank_video.max_probes", 400))
    revalidate = None if only is None else {int(ep) for ep in only}

    # Pass 2
    results: dict[int, EpisodeResult] = {}
    frames_by_episode: dict[int, int] = {}
    bad_episode_rows = 0
    field_stats = _FieldStats([key for key in (STATE_KEY, ACTION_KEY) if key in columns])
    pending_video: list[tuple[EpisodeResult, int, bool]] = []
    reused = 0
    # 跨文件 episode 的行分散在多个分片，先聚合（只缓冲这几个集的行），
    # 循环结束后整体校验——否则末分片的结论会覆盖前面的：帧数错位会误报
    # frame_count_abnormal（hard-drop，误杀合法集），前分片检出的缺陷静默丢失
    spanning_buf: dict[int, list[pd.DataFrame]] = {}

    # stats.json 时效性：Pass 2 本来就逐行读 state，顺便累计全量 sum/count。
    # 不用采样，避免「前 N 集」与全量分布不同导致的假阳性/假阴性。
    stale_enabled = (
        bool(cfg_get(config, "stale_stats.enabled", True))
        and bool(dataset.stats)
        and STATE_KEY in columns
        and not getattr(dataset, "truncated_to", None)
    )
    state_sum: dict[int, np.ndarray] = {}
    state_cnt: dict[int, np.ndarray] = {}
    state_width_eps: dict[int, int] = {}

    pass2_columns = [c for c in PASS2_COLUMNS if c in columns]
    for chunk in iter_frame_chunks(dataset, columns=pass2_columns, episodes=stream_eps,
                                   corrupted=corrupted):
        if "episode_index" not in chunk.columns:
            raise DatasetFormatError("data/*.parquet 缺少 episode_index 列，无法按 episode 质检")
        field_stats.update(chunk)
        for raw_ep, ep_df in chunk.groupby("episode_index", sort=True):
            ep_index = _episode_key(raw_ep)
            if ep_index is None:
                bad_episode_rows += int(len(ep_df))
                continue
            if "frame_index" in ep_df.columns:
                ep_df = ep_df.sort_values("frame_index", kind="stable")
            frames_by_episode[ep_index] = frames_by_episode.get(ep_index, 0) + int(len(ep_df))

            if stale_enabled:
                arr = _as_float_matrix(ep_df[STATE_KEY])
                if arr is not None and arr.size:
                    # 与内存模式保持同一口径：整行任一维非有限就丢弃该帧，
                    # 再做逐维累计；否则两条路径可能给出相反的 stats_stale 结论。
                    arr = arr[np.isfinite(arr).all(axis=1)]
                    if arr.size:
                        width = int(arr.shape[1])
                        if width not in state_sum:
                            state_sum[width] = np.zeros(width, dtype=np.float64)
                            state_cnt[width] = np.zeros(width, dtype=np.int64)
                            state_width_eps[width] = 0
                        state_sum[width] += arr.sum(axis=0)
                        state_cnt[width] += int(arr.shape[0])
                        state_width_eps[width] += 1

            if ep_index in spanning:
                spanning_buf.setdefault(ep_index, []).append(ep_df)
                continue

            if revalidate is not None and ep_index not in revalidate and prior and ep_index in prior:
                res = EpisodeResult.from_dict(prior[ep_index].to_dict())
                _refresh_duplicate(res, ep_df, ctx, config)
                results[ep_index] = res
                reused += 1
                continue

            try:
                res = _validate_non_video(ep_df, ep_index, dataset, ctx, config, skipped)
            except Exception as exc:  # noqa: BLE001 - 与内存模式一致：单集失败不中断整体
                LOG.exception("episode %d 质检过程异常，已标记 episode_read_error 并跳过", ep_index)
                res = EpisodeResult(episode_index=ep_index, frame_count=int(len(ep_df)))
                res.add("episode_read_error", error=str(exc))
            results[ep_index] = res
            want_blank = blank_enabled and len(pending_video) < max_probes
            pending_video.append((res, ep_index, want_blank))

    # 跨文件 episode：聚合后按全集行校验，结论只出一次（帧数为全集口径）
    for ep_index in sorted(spanning_buf):
        parts = spanning_buf[ep_index]
        ep_df = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
        if "frame_index" in ep_df.columns:
            ep_df = ep_df.sort_values("frame_index", kind="stable")
        if revalidate is not None and ep_index not in revalidate and prior and ep_index in prior:
            res = EpisodeResult.from_dict(prior[ep_index].to_dict())
            _refresh_duplicate(res, ep_df, ctx, config)
            results[ep_index] = res
            reused += 1
            continue
        try:
            res = _validate_non_video(ep_df, ep_index, dataset, ctx, config, skipped)
        except Exception as exc:  # noqa: BLE001 - 与内存模式一致：单集失败不中断整体
            LOG.exception("episode %d 质检过程异常，已标记 episode_read_error 并跳过", ep_index)
            res = EpisodeResult(episode_index=ep_index, frame_count=int(len(ep_df)))
            res.add("episode_read_error", error=str(exc))
        results[ep_index] = res
        want_blank = blank_enabled and len(pending_video) < max_probes
        pending_video.append((res, ep_index, want_blank))

    if bad_episode_rows:
        LOG.warning("流式质检跳过 %d 行 episode_index 非法的数据", bad_episode_rows)

    # 损坏分片登记到视图，供 _corrupted_episode_map 反查受影响 episode（与内存模式同口径）；
    # 同一文件在 Pass 1 / Pass 2 都会被记录，按文件去重
    if corrupted and not dataset.corrupted_files:
        unique = {item["file"]: item for item in corrupted}
        dataset.corrupted_files.extend(unique.values())

    # 损坏文件 / 行缺失兜底（与内存模式一致）：meta 中存在但没读到任何帧的
    # episode 不静默消失，直接标 episode_read_error 进入处置流程
    missing_eps = [ep for ep in dataset.episode_indices if ep not in results]
    # 与全量路径保持一致：data 侧编号之外，再补 meta 独有 episode。
    missing_eps += [ep for ep in dataset.meta_only_episode_indices if ep not in results]
    missing_eps = sorted(set(missing_eps))
    if missing_eps:
        corrupted_map = _corrupted_episode_map(dataset)
        for ep_index in missing_eps:
            info = corrupted_map.get(ep_index) or {}
            res = EpisodeResult(episode_index=ep_index, frame_count=0)
            res.add("episode_read_error",
                    file=info.get("file"),
                    error=info.get("error") or "meta/episodes 中存在但没有任何数据行")
            results[ep_index] = res
        results = dict(sorted(results.items()))
        LOG.error("%d 个 episode 因数据损坏/缺失无法质检: %s", len(missing_eps), missing_eps)

    # stats 时效性：用 Pass 2 累计的全量 sum/count 计算精确均值
    stale_wanted = (
        bool(cfg_get(config, "stale_stats.enabled", True))
        and bool(dataset.stats)
        and STATE_KEY in columns
    )
    if stale_wanted and getattr(dataset, "truncated_to", None):
        skipped["stats_stale"] = (
            f"只扫描了前 {dataset.truncated_to} 个 episode，子集均值与全量 stats.json 不可比，"
            "需全量运行才能判定 stats 是否过期"
        )
    elif stale_enabled and state_width_eps:
        # 每集 state 宽度可能不一致：按出现次数最多的维度算均值，与内存模式
        # `_align_dims` 的多数维度语义一致，避免个别宽 episode 抬高维度。
        width = max(state_width_eps, key=state_width_eps.get)
        actual_mean = np.divide(
            state_sum[width], state_cnt[width],
            out=np.zeros(width, dtype=np.float64), where=state_cnt[width] > 0,
        )
        issue = _stats_staleness_issue(dataset.stats, actual_mean, config)
        if issue:
            ctx.issues.append(issue)

    _run_video_checks(pending_video, dataset, cameras, precise, config)
    if reused:
        LOG.info("增量质检：复用 %d 个 episode 的历史结论，重检 %d 个", reused, len(results) - reused)

    total_frames = int(sum(frames_by_episode.values()))
    result = ValidationResult(
        total_episodes=len(results),
        results=results,
        config=config,
        fps=dataset.fps,
        dataset_root=str(dataset.root),
        resolved_thresholds=ctx.resolved,
        dataset_issues=ctx.issues,
        skipped_checks=skipped,
        probe_available=bool(FFPROBE),
        aggregates={
            "total_frames": total_frames,
            "frames_by_episode": frames_by_episode,
            "field_stats": field_stats.result(),
        },
    )
    sev = result.severity_summary()
    LOG.info(
        "质检完成（流式）：%d 个 episode / %d 帧，正常 %d / 异常 %d（error %d, warning %d, info %d）",
        result.total_episodes, total_frames, result.valid_episodes, len(result.invalid_episodes),
        sev.get("error", 0), sev.get("warning", 0), sev.get("info", 0),
    )
    return result


# Pass 1
def _build_context(
    dataset: LeRobotDatasetView,
    config: dict[str, Any],
    columns: set[str],
    stream_eps: list[int] | None = None,
    corrupted: list[dict[str, str]] | None = None,
) -> tuple[Any, dict[str, str], set[int]]:
    """第一遍扫描：阈值、stats 时效、index 连续性、重复指纹。

    顺便统计每个 episode 出现在几个 parquet 文件里——跨文件 episode 在
    Pass 2 必须聚合后整体校验，Pass 1 反正逐文件扫全量行，这里的统计零额外 IO。
    """
    from .context import DatasetContext

    skipped: dict[str, str] = {}
    file_count: dict[int, int] = {}
    sample_limit = max(1, int(cfg_get(config, "streaming.action_sample_episodes", 200)))
    action_sample = set(dataset.episode_indices[:sample_limit])
    # state 阈值与 action 阈值共用同一批采样 episode；stats 时效性不再采样，
    # 改在 Pass 2 用全量 sum/count 精确计算。
    state_sample = set(action_sample)

    dup_enabled = bool(cfg_get(config, "duplicate_episode.enabled", True)) and ACTION_KEY in columns
    decimals = int(cfg_get(config, "duplicate_episode.quantize_decimals", 3))

    action_parts: dict[int, list[np.ndarray]] = {}
    state_parts: dict[int, list[np.ndarray]] = {}
    fingerprints: dict[str, int] = {}
    counts: dict[int, int] = {}
    rows = 0
    nan_index = 0
    idx_min: int | None = None
    idx_max: int | None = None

    # state 既用于 stats 时效，也用于 state_jump 阈值推导；只在两者都不需要时才跳过读取
    read_state = bool(state_sample or action_sample)
    pass1_columns = [
        c for c in PASS1_COLUMNS
        if c in columns and (c != STATE_KEY or read_state)
    ]
    for chunk in iter_frame_chunks(dataset, columns=pass1_columns, episodes=stream_eps,
                                   corrupted=corrupted):
        if "episode_index" not in chunk.columns:
            raise DatasetFormatError("data/*.parquet 缺少 episode_index 列，无法按 episode 质检")
        rows += int(len(chunk))

        # 跨文件 episode 统计：一个 chunk 恰好对应一个 parquet 文件
        for raw_ep in chunk["episode_index"].unique():
            ep = _episode_key(raw_ep)
            if ep is not None:
                file_count[ep] = file_count.get(ep, 0) + 1

        if "index" in chunk.columns:
            idx = pd.to_numeric(chunk["index"], errors="coerce").to_numpy(dtype=float)
            nan_index += int(np.isnan(idx).sum())
            finite = idx[np.isfinite(idx)]
            if finite.size:
                lo, hi = int(finite.min()), int(finite.max())
                idx_min = lo if idx_min is None else min(idx_min, lo)
                idx_max = hi if idx_max is None else max(idx_max, hi)

        for raw_ep, ep_df in chunk.groupby("episode_index", sort=True):
            ep_index = _episode_key(raw_ep)
            if ep_index is None:
                continue
            if "frame_index" in ep_df.columns:
                ep_df = ep_df.sort_values("frame_index", kind="stable")
            counts[ep_index] = counts.get(ep_index, 0) + int(len(ep_df))

            if ep_index in action_sample and ACTION_KEY in ep_df.columns:
                arr = _as_float_matrix(ep_df[ACTION_KEY])
                if arr is not None:
                    action_parts.setdefault(ep_index, []).append(arr)
            if ep_index in (state_sample | action_sample) and STATE_KEY in ep_df.columns:
                arr = _as_float_matrix(ep_df[STATE_KEY])
                if arr is not None:
                    state_parts.setdefault(ep_index, []).append(arr)

            if dup_enabled:
                arr = _as_float_matrix(ep_df[ACTION_KEY])
                fingerprint = _fingerprint(arr, decimals)
                if fingerprint is not None:
                    prev = fingerprints.get(fingerprint)
                    fingerprints[fingerprint] = ep_index if prev is None else min(prev, ep_index)

    # 帧数区间：优先实际行数（与内存模式一致），完全没有行时退回 meta length
    if counts:
        count_values = np.asarray([counts[ep] for ep in sorted(counts)], dtype=float)
    else:
        meta_counts = dataset.frames_by_episode()
        count_values = meta_counts.to_numpy(dtype=float) if len(meta_counts) else np.asarray([], dtype=float)
    frame_bounds = _resolve_frame_bounds(count_values, config, dataset.fps)

    # action 阈值（采样）
    threshold_arrays = [_stack(action_parts[ep]) for ep in sorted(action_parts)]
    action_thresholds, action_meta = _thresholds_from_arrays(threshold_arrays, config, fps=dataset.fps)
    if not action_thresholds:
        skipped["action_jump"] = "无可用 action 数据推导阈值"

    # state 阈值（同一批采样 episode）
    state_thresholds, state_meta = _thresholds_from_arrays(
        [_stack(state_parts[ep]) for ep in sorted(state_parts)],
        config,
        fps=dataset.fps,
        section="state_jump",
    )
    if not state_thresholds:
        skipped["state_jump"] = "无可用 state 数据推导阈值"

    # stats.json 时效性改在 Pass 2 用全量 sum/count 计算（这里只收集数据集级问题）
    issues: list[DatasetIssue] = []
    if not dataset.episodes.empty and "episode_index" in dataset.episodes.columns:
        meta_values = pd.to_numeric(dataset.episodes["episode_index"], errors="coerce").dropna()
        meta_ids = {int(x) for x in meta_values}
        align_issue = _annotate_reconciliation(
            _episode_alignment_issue(set(counts), meta_ids), dataset
        )
        if align_issue:
            issues.append(align_issue)

    if "index" in columns and str(getattr(dataset, "codebase_version", "") or "").startswith("v2"):
        # v2.x 每集一个 parquet，index 是 episode 内帧号（每集从 0 起），
        # 全局唯一性判据不适用；逐集合规性由 Schema 审计按 per-episode 极值判定。
        skipped["index_continuity"] = (
            "v2.x 的 index 是 episode 内帧号，不做全局唯一性判定；"
            "逐集是否 0..rows-1 由 Schema 契约审计负责"
        )
    elif "index" in columns:
        continuity = _index_continuity_issue(
            rows=rows,
            count=None,
            min_index=idx_min,
            max_index=idx_max,
            nan_count=nan_index,
        )
        if continuity:
            issues.append(continuity)

    resolved = {
        "frame_count": frame_bounds,
        "action_jump": action_meta,
        "state_jump": state_meta,
        "timestamp_step_tolerance": round(
            float(cfg_get(config, "timestamp.step_tolerance_ratio", 0.25)) / max(dataset.fps, 1e-6), 6
        ),
        "video_frame_tolerance": scale_frames(
            int(cfg_get(config, "video_frame_tolerance", 1)), config, dataset.fps
        ),
    }
    spanning = {ep for ep, n in file_count.items() if n > 1}
    if spanning:
        LOG.info(
            "流式第一遍完成：%d 行 / %d 个 episode，action 阈值采样 %d 个 episode"
            "（跨文件 episode %d 个，Pass 2 将聚合后整体校验）",
            rows, len(counts), len(action_parts), len(spanning),
        )
    else:
        LOG.info(
            "流式第一遍完成：%d 行 / %d 个 episode，action 阈值采样 %d 个 episode",
            rows, len(counts), len(action_parts),
        )
    return DatasetContext(
        frame_bounds, action_thresholds, fingerprints, issues, resolved,
        state_thresholds=state_thresholds,
        action_dim_names=dataset.feature_names(ACTION_KEY) or None,
        state_dim_names=dataset.feature_names(STATE_KEY) or None,
    ), skipped, spanning


def _fingerprint(arr: np.ndarray | None, decimals: int) -> str | None:
    if arr is None:
        return None
    quantized = np.round(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), decimals).astype(np.float32)
    return hashlib.sha1(quantized.tobytes()).hexdigest()[:16]


def _stack(parts: list[np.ndarray]) -> np.ndarray:
    if len(parts) == 1:
        return parts[0]
    # 同一 episode 跨分片时列宽本应一致；不一致说明分片被改动过，
    # 按多数宽度拼接，避免整次质检因 np.vstack 的 ValueError 中断。
    aligned, _ = _align_dims(parts, "parquet shard")
    return np.vstack(aligned)


def _streamed_episodes(dataset: LeRobotDatasetView) -> list[int] | None:
    """--max_episodes 生效时只扫保留的 episode；否则扫全部（None 表示不过滤）。"""
    if dataset.truncated_to is None:
        return None
    return sorted(dataset.episode_indices)


# 字段统计
class _FieldStats:
    """流式累计 state/action 的 min/max/mean/NaN/Inf，产物字段与 reporter 内存版一致。"""

    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        self._state: dict[str, dict[str, Any]] = {
            key: {"dims": 0, "nan": 0, "inf": 0, "min": None, "max": None, "sum": 0.0, "finite": 0,
                  "error": None}
            for key in keys
        }

    def update(self, chunk: pd.DataFrame) -> None:
        for key in self.keys:
            if key not in chunk.columns:
                continue
            st = self._state[key]
            try:
                arr = np.asarray(chunk[key].to_list(), dtype=float)
            except (TypeError, ValueError):
                st["error"] = "无法解析为数值矩阵"
                continue
            if arr.ndim == 0 or arr.size == 0:
                continue
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            elif arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], -1)
            if arr.ndim != 2:
                continue
            st["dims"] = max(st["dims"], int(arr.shape[1]))
            st["nan"] += int(np.isnan(arr).sum())
            st["inf"] += int(np.isinf(arr).sum())
            finite = arr[np.isfinite(arr)]
            if finite.size:
                lo, hi = float(finite.min()), float(finite.max())
                st["min"] = lo if st["min"] is None else min(st["min"], lo)
                st["max"] = hi if st["max"] is None else max(st["max"], hi)
                st["sum"] += float(finite.sum())
                st["finite"] += int(finite.size)

    def result(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, st in self._state.items():
            if st["error"]:
                out[key] = {"error": st["error"]}
                continue
            if st["dims"] == 0 and not st["nan"] and not st["inf"]:
                continue
            out[key] = {
                "dims": st["dims"],
                "nan_count": int(st["nan"]),
                "inf_count": int(st["inf"]),
                "min": round(st["min"], 6) if st["min"] is not None else None,
                "max": round(st["max"], 6) if st["max"] is not None else None,
                "mean": round(st["sum"] / st["finite"], 6) if st["finite"] else None,
            }
        return out
