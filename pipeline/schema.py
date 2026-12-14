# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""LeRobot v3 磁盘布局的 Schema 契约审计。

只读元数据与两列极值，不加载整表，几十 GB 的数据集也是秒级。
全量读取不报错不代表 schema 合规：像 index 退化成 episode 内帧号这种问题，
全量读取与吞吐都正常，只会在按 episode 过滤或开 delta_timestamps 时静默
取错帧。这类问题必须指名到列报告，而不是笼统说"数据质量差"。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

#: LeRobot v3.0 每帧必备的标量列
REQUIRED_FRAME_COLUMNS = ("index", "episode_index", "frame_index", "task_index", "timestamp")


def _episode_nunique(summary: pd.DataFrame | None) -> np.ndarray | None:
    """每集 index 的唯一值个数；列缺失或跨文件无法合并（NaN）时该集不判唯一性。"""
    if summary is None or "idx_nunique" not in summary.columns:
        return None
    return pd.to_numeric(summary["idx_nunique"], errors="coerce").to_numpy(dtype=float)


def _sample_episodes(summary: pd.DataFrame, positions: np.ndarray) -> list[int]:
    """报错里的「示例 episode」必须是真实的 episode_index，而不是 DataFrame 的位置。

    ``summary`` 的行序来自逐文件扫描（可能是 0..N-1 的 RangeIndex），编号经过
    remap 或非顺序时，用位置当编号会把排查引到别的 episode 上。
    """
    if "episode_index" in summary.columns:
        values = np.asarray(summary["episode_index"].tolist())
        return [int(x) for x in values[positions]]
    return [int(x) for x in np.asarray(summary.index)[positions]]


def _index_mismatch_evidence(
    summary: pd.DataFrame, actual_from: np.ndarray, expect_from: np.ndarray
) -> str:
    """指出首个起点不符的 episode。

    只列前 3 个起点时，若错位发生在后面，输出会变成「实际 [a,b,c]，应为 [a,b,c]」，
    两边一模一样，读者无从下手（so101_bomb ep 81 实测）。
    """
    mismatch = np.nonzero(actual_from != expect_from)[0]
    first = int(mismatch[0])
    episodes = _sample_episodes(summary, mismatch[:3])
    text = (
        f"index 起点与前序累计行数不符：{len(mismatch)}/{len(summary)} 个 episode 不符；"
        f"首个为 episode {episodes[0]}（实际 {int(actual_from[first])}，应为 {int(expect_from[first])}）"
    )
    if len(episodes) > 1:
        text += f"，其余 {episodes[1:]}"
    return text


def audit_schema(
    *,
    features: dict[str, Any],
    splits: dict[str, Any] | None,
    total_episodes: int | None,
    data_columns: set[str] | frozenset[str] | None,
    data_summary: pd.DataFrame | None,
    data_file_schemas: dict[str, set[str]] | None = None,
    info_total_episodes: int | None = None,
    info_total_frames: int | None = None,
    meta_episode_rows: int | None = None,
    data_rows: int | None = None,
    codebase_version: str | None = None,
    truncated: bool = False,
) -> list[dict[str, Any]]:
    """返回 Schema 违约项列表；每项都可定位到具体列，并给出后果。

    每项结构::

        {"column": "index", "rule": "...", "expected": "...", "actual": "...",
         "impact": "...", "severity": "error"|"warning"}

    ``codebase_version`` 决定 index 的契约：v2.x 每个 episode 一个 parquet，
    index 是 episode 内帧号（每集从 0 起属规范）；v3.0 才是全局绝对帧号。
    ``truncated`` 为真时（--max_episodes）跳过 info 计数对账，子集不可比。
    """
    out: list[dict[str, Any]] = []
    cols = set(data_columns or ())

    summary = data_summary if data_summary is not None and len(data_summary) else None
    per_ep_index = summary is not None and "idx_min" in summary.columns
    is_v2 = str(codebase_version or "").startswith("v2")

    # 1. frame_index
    # 有 parquet schema 时以实际列为准：旧实现把 info.features 的声明也算
    # 「存在」，parquet 真缺列但 info 声明了就完全静默。
    frame_index_missing = ("frame_index" not in cols) if cols else ("frame_index" not in features)
    if frame_index_missing:
        detail = {
            "column": "frame_index",
            "rule": f"v3.0 每帧必备列 {list(REQUIRED_FRAME_COLUMNS)} 中的 frame_index 缺失",
            "expected": "data/*.parquet 中声明 frame_index（episode 内帧号，每集从 0 起）",
            "actual": (
                "所有分片的 parquet schema 均无该列"
                if cols
                else "parquet schema 不可读，info.json.features 也未声明"
            ),
            "impact": "episode 内帧号只能从 index 反推；任何依赖 frame_index 的切窗/拼接逻辑需自行构造",
            "severity": "warning",
        }
        if per_ep_index and bool((summary["idx_min"] == 0).all()):
            detail["actual"] += "；而 index 在每集都从 0 重新开始，说明 index 承担了 frame_index 的语义"
        out.append(detail)

    # 1b. 其余必备列：按 parquet 实际列审计，info.features 的声明不能替代
    required_impact = {
        "episode_index": "无法按 episode 分组；流式质检会退回 meta 编号，容易整批误报为不可评估",
        "index": "官方 DatasetReader 的帧号映射与切窗依赖 index，缺失会让训练样本无法按帧定位",
        "timestamp": "delta_timestamps 与时间轴类检查无法工作，训练侧通常直接报错",
        "task_index": "无法把帧关联到任务文本，任务标签会丢失",
    }
    required_severity = {"episode_index": "error", "index": "error",
                         "timestamp": "error", "task_index": "warning"}
    for name in ("episode_index", "index", "timestamp", "task_index"):
        if cols and name in cols:
            continue
        if not cols and name in features:
            continue
        out.append(
            {
                "column": name,
                "rule": f"v3.0 每帧必备列 {list(REQUIRED_FRAME_COLUMNS)} 中的 {name} 缺失",
                "expected": "data/*.parquet 中存在该列",
                "actual": "所有分片的 parquet schema 均无该列",
                "impact": required_impact[name],
                "severity": required_severity[name],
            }
        )

    # 1c. 跨分片一致性：必备列只在部分分片存在时，流式摘要/读取会跳过或错位
    if data_file_schemas and len(data_file_schemas) > 1:
        total_files = len(data_file_schemas)
        for name in REQUIRED_FRAME_COLUMNS:
            missing_files = [path for path, names in data_file_schemas.items() if name not in names]
            if not missing_files or len(missing_files) == total_files:
                continue
            shown = [str(path).replace("\\", "/").rsplit("/", 1)[-1] for path in missing_files[:3]]
            out.append(
                {
                    "column": name,
                    "rule": "每帧必备列必须在所有数据分片中一致存在",
                    "expected": f"{total_files} 个分片都包含 {name}",
                    "actual": f"{len(missing_files)}/{total_files} 个分片缺列（示例 {shown}）",
                    "impact": (
                        "流式质检按首个分片的 schema 探测列，缺列分片的行会被摘要跳过；"
                        "行数与编号对账因此偏小，index 极值也无法覆盖这些分片"
                    ),
                    "severity": "warning" if name == "task_index" else "error",
                }
            )

    # 2. index 语义
    # v2.1：每集一个 parquet，index 就是 episode 内帧号（0..rows-1）。
    #       用 v3 的「全局唯一」判据会把完全合规的 v2.1 数据判成 error 并置顶阻断。
    if per_ep_index and len(summary) > 1 and is_v2:
        rows = summary["rows"].to_numpy(dtype=np.int64)
        idx_min = summary["idx_min"].to_numpy(dtype=np.int64)
        idx_max = summary["idx_max"].to_numpy(dtype=np.int64)
        # 只要 episode 内连续、不重复即可：起点允许是 0（原生 v2.1 每集归零），
        # 也允许是从 v3 沿用的全局偏移（kuavo4 实测：ep1 是 131..471）。
        # 连续性用「取值范围长度 == 行数」判；但重复与断号会互相抵消（[0,1,1,3] 4 行、
        # 跨度 4 也能通过），所以再用唯一值个数兜一层，与 context.py 的判据保持一致。
        span_bad = (idx_max - idx_min + 1) != rows
        nunique = _episode_nunique(summary)
        dup_bad = (
            np.isfinite(nunique) & (nunique != rows)
            if nunique is not None
            else np.zeros(rows.shape, dtype=bool)
        )
        bad = np.flatnonzero(span_bad | dup_bad)
        if bad.size:
            sample = _sample_episodes(summary, bad[:5])
            uniq_note = (
                f"，唯一值个数={nunique[bad[:5]].tolist()}" if nunique is not None else ""
            )
            out.append(
                {
                    "column": "index",
                    "rule": "v2.x 每集独立 parquet，index 必须在 episode 内连续且不重复",
                    "expected": "每个 episode 的 idx_max - idx_min + 1 == rows 且唯一值个数 == rows（起点可为 0 或全局偏移）",
                    "actual": (
                        f"{bad.size}/{len(summary)} 个 episode 不符（示例 episode "
                        f"{sample}，idx_min={idx_min[bad[:5]].tolist()}，"
                        f"idx_max={idx_max[bad[:5]].tolist()}，rows={rows[bad[:5]].tolist()}"
                        f"{uniq_note}）"
                    ),
                    "impact": "episode 内帧号断裂、重复或串位，按 frame_index/index 切窗会取错帧",
                    "severity": "error",
                }
            )
    # v3.0：index 是全局绝对帧号，必须 0..total_frames-1 各出现一次
    elif per_ep_index and len(summary) > 1:
        rows = summary["rows"].to_numpy(dtype=np.int64)
        expect_from = np.concatenate([[0], np.cumsum(rows)[:-1]])
        actual_from = summary["idx_min"].to_numpy(dtype=np.int64)
        restart = bool((actual_from == 0).all())
        if restart or not np.array_equal(actual_from, expect_from):
            total = int(rows.sum())
            span = int(summary["idx_max"].max()) + 1
            out.append(
                {
                    "column": "index",
                    "rule": "index 必须是全数据集唯一的绝对帧号（0..total_frames-1，各出现一次）",
                    "expected": f"每集 index 起点 = 前序 episode 累计行数，即 {expect_from[:3].tolist()} … {int(expect_from[-1])}",
                    "actual": (
                        f"{len(summary)} 个 episode 的 index 起点全为 0，取值范围仅 0..{span - 1}，"
                        f"却承载 {total} 行" if restart else _index_mismatch_evidence(
                            summary, actual_from, expect_from
                        )
                    ),
                    "impact": (
                        "官方 DatasetReader 把 index 当绝对帧号做两件事："
                        "(1) _build_index_mapping 用 dict(zip(index, 位置)) 建映射，"
                        f"重复键会让 {total} 行塌成 {span} 项；(2) delta_timestamps 的窗口用 "
                        "delta_window(index, ±k, dataset_from_index, dataset_to_index) 判越界，"
                        "index 远小于区间起点会让整个窗口被判越界并压成同一帧。"
                        "两种错误都不抛异常，表现为吞吐正常但训练样本错位。"
                    ),
                    "severity": "error",
                }
            )
        else:
            # 起点序列正确但仍可能有集内重复/断号互相抵消：唯一值个数 != 行数即为证据。
            nunique = _episode_nunique(summary)
            if nunique is not None:
                bad = np.flatnonzero(np.isfinite(nunique) & (nunique != rows))
                if bad.size:
                    sample = _sample_episodes(summary, bad[:5])
                    out.append(
                        {
                            "column": "index",
                            "rule": "index 必须是全数据集唯一的绝对帧号（episode 内不得重复）",
                            "expected": "每个 episode 内 index 唯一值个数 == 行数",
                            "actual": (
                                f"{bad.size}/{len(summary)} 个 episode 内 index 有重复（示例 episode "
                                f"{sample}，rows={rows[bad[:5]].tolist()}，"
                                f"唯一值个数={nunique[bad[:5]].tolist()}）"
                            ),
                            "impact": "重复键会让官方 _build_index_mapping 塌缩，训练样本静默错位",
                            "severity": "error",
                        }
                    )

    # 单 episode 数据集没有可比对象，无法判「起点是否等于前序累计行数」；
    # 但集内连续与唯一性是单集即可证伪的性质，与版本无关，不能一并放过——
    # 否则单任务子集（--max_episodes 1 或本就只有一个 episode）上 index 损坏会完全静默。
    elif per_ep_index and len(summary) == 1:
        n = int(summary["rows"].iloc[0])
        lo, hi = int(summary["idx_min"].iloc[0]), int(summary["idx_max"].iloc[0])
        nunique = _episode_nunique(summary)
        uniq = int(nunique[0]) if nunique is not None and np.isfinite(nunique[0]) else None
        if (hi - lo + 1) != n or (uniq is not None and uniq != n):
            ep = _sample_episodes(summary, np.array([0]))[0]
            out.append(
                {
                    "column": "index",
                    "rule": "index 必须在 episode 内连续且不重复（单 episode 数据集同样适用）",
                    "expected": f"idx_max - idx_min + 1 == rows == 唯一值个数 == {n}",
                    "actual": (
                        f"episode {ep}：rows={n}，idx_min={lo}，idx_max={hi}，"
                        f"跨度 {hi - lo + 1}，唯一值个数={uniq if uniq is not None else '未知'}"
                    ),
                    "impact": "集内帧号断裂或重复会让按 index 切窗取错帧；官方映射表也会因重复键塌缩，均不抛异常",
                    "severity": "error",
                }
            )

    # 3. splits
    if isinstance(splits, dict) and total_episodes:
        for name, spec in splits.items():
            try:
                start, end = (int(x) for x in str(spec).split(":"))
            except (ValueError, AttributeError):
                continue
            if end - start != int(total_episodes):
                out.append(
                    {
                        "column": "meta/info.json:splits",
                        "rule": "split 区间长度必须等于 total_episodes",
                        "expected": f"{name}: 0:{total_episodes}",
                        "actual": f"{name}: {spec}（长度 {end - start}，total_episodes={total_episodes}）",
                        "impact": "按 split 加载会以为 episode 数就是区间长度，越界访问或空集",
                        "severity": "warning",
                    }
                )

    # 4. info 与 meta/episodes 对账
    # 数据集可能被裁剪/截断过而 info.json 没同步。这类缺口不会让任何单条
    # episode 规则命中（缺失的 episode 根本没有数据可查），只能靠计数对账发现。
    if not truncated and info_total_episodes is not None and meta_episode_rows is not None:
        declared, actual = int(info_total_episodes), int(meta_episode_rows)
        if declared != actual:
            missing = declared - actual
            out.append(
                {
                    "column": "meta/info.json:total_episodes",
                    "rule": "info.total_episodes 必须等于 meta/episodes 的实际行数",
                    "expected": f"{declared}（info.json 声明）",
                    "actual": f"meta/episodes 实际 {actual} 行，差 {missing:+d}",
                    "impact": (
                        f"有 {abs(missing)} 个 episode 只存在于声明里：按 info 分配 episode "
                        "会越界或得到空集；本次质检也无法覆盖它们，报告里的 episode 总数"
                        "小于数据集自称的数量"
                    ),
                    "severity": "error" if abs(missing) / max(declared, 1) > 0.01 else "warning",
                }
            )

    # 5. info 与 data 实际行数对账
    if not truncated and info_total_frames is not None and data_rows is not None:
        declared, actual = int(info_total_frames), int(data_rows)
        if declared != actual:
            missing = declared - actual
            out.append(
                {
                    "column": "meta/info.json:total_frames",
                    "rule": "info.total_frames 必须等于 data/*.parquet 的实际行数",
                    "expected": f"{declared}（info.json 声明）",
                    "actual": f"data 实际 {actual} 行，差 {missing:+d}",
                    "impact": (
                        "下游按 total_frames 分配全局 index 或切分训练集时会在末尾越界；"
                        "stats.json 也多半是按声明值算的，与实测分布不对应"
                    ),
                    "severity": "error" if abs(missing) / max(declared, 1) > 0.01 else "warning",
                }
            )

    return out
