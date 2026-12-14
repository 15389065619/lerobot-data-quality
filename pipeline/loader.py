# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""LeRobot v3 数据集加载器（只读）。

职责边界：只负责「把磁盘上的数据集读成内存里的结构」，不做任何质量校验、
不做任何写操作。校验逻辑一律放在 validator 包。

支持的布局：
  * v3.0（默认）：data/chunk-000/file-000.parquet，多 episode 共用一个 parquet 文件
                  meta/episodes/chunk-000/file-000.parquet
                  meta/tasks.parquet
                  videos/<camera_key>/chunk-000/file-000.mp4
  * v2.1（兼容）：data/chunk-000/episode_000000.parquet
                  meta/episodes.jsonl / meta/tasks.jsonl
                  videos/chunk-000/<camera_key>/episode_000000.mp4

对外主入口：load_dataset(root, max_episodes=None)
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .schema import audit_schema

LOG = logging.getLogger(__name__)

# v3.0 路径模板（info.json 里没写时使用）
DEFAULT_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
DEFAULT_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"

# 逐帧表里预期的核心列
CORE_FRAME_COLUMNS = ("episode_index", "frame_index", "timestamp", "index")

# 质检关注的语义字段（缺失时由 validator 报 missing_task / 跳过对应检查）
STATE_KEY = "observation.state"
ACTION_KEY = "action"
TASK_INDEX_KEY = "task_index"

#: 内部字段：记录每行来自哪个 parquet 文件，供 cleaner 按原文件重写
SOURCE_COL = "__source_file"

#: 二维特征（点云 / embedding）达到该元素数即视为「重型列」，默认不读进内存
HEAVY_FEATURE_MIN_VALUES = 1000


class DatasetFormatError(RuntimeError):
    """目录结构不符合 LeRobot 数据集约定。"""


@dataclass
class LeRobotDatasetView:
    """数据集的内存视图。字段全部是「已读出来的数据」，不含任何判断结论。"""

    root: Path
    info: dict[str, Any]
    stats: dict[str, Any]
    features: dict[str, Any]
    tasks: dict[int, str]
    episodes: pd.DataFrame
    frames: pd.DataFrame
    video_index: dict[str, dict[tuple[int, int], Path]] = field(default_factory=dict)
    codebase_version: str = "unknown"
    fps: float = 30.0
    #: --max_episodes 生效时记录被截断到的数量，便于报告里如实标注
    truncated_to: int | None = None
    #: data/*.parquet 列表，流式模式按文件分片读取时使用
    data_files: list[Path] = field(default_factory=list)
    #: data 侧 episode 编号（来自 parquet 的 episode_index 扫描）。
    #: 流式模式（frames 未加载）下也以它为准，避免回退到 meta 编号空间。
    data_episode_indices: list[int] = field(default_factory=list)
    #: 检测到但未读入内存的二维重型特征（如点云），由 pointcloud 阶段按需流式读取
    heavy_features: list[str] = field(default_factory=list)
    #: 读取失败被跳过的损坏数据文件（毒数据防冲击），元素为 {"file": 路径, "error": 原因}
    corrupted_files: list[dict[str, str]] = field(default_factory=list)
    #: data episode_index -> meta episode_index。两侧编号空间不一致时由加载器建立，
    #: 为空表示两侧同名（绝大多数数据集）。
    meta_id_map: dict[int, int] = field(default_factory=dict)
    #: meta/episodes 的原始全部行（未按 episode_index 去重，保持源文件顺序）。
    #: 同一 episode 多行表示同一集被切成多段 take，清洗时按行拆分为多个 episode。
    #: episodes 仍是去重后的首行视图，现有调用方不受影响。
    episodes_raw: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: 编号对齐诊断：mode(native/remapped/ambiguous/unavailable) + 校验证据，
    #: 报告据此说明「能否定位」，规则层据此区分「异常」与「不可评估」。
    id_reconciliation: dict[str, Any] = field(default_factory=dict)
    #: data/*.parquet 实际列名（只读 schema 得到），用于 Schema 契约审计
    data_columns: set[str] = field(default_factory=set)
    #: Schema 契约违约项，见 pipeline/schema.py；空列表表示布局合规
    schema_contract: list[dict[str, Any]] = field(default_factory=list)
    #: meta/episodes 同一 episode_index 出现多行且内容冲突时的诊断；
    #: 空 dict 表示无重复或重复行内容一致（可安全去重）。
    meta_duplicate_conflicts: dict[str, Any] = field(default_factory=dict)

    @property
    def num_episodes(self) -> int:
        return int(len(self.episodes))

    @property
    def locator_available(self) -> bool:
        """能否可靠地把 episode 映射到 meta 行（决定视频/任务能否定位）。

        mode == "ambiguous" 表示两侧编号空间不一致且无法可靠对齐——此时定位必然
        失败，属于「不可评估」，不能当作数据异常（否则会误判整批数据不可用）。
        """
        return str(self.id_reconciliation.get("mode", "native")) != "ambiguous"

    def meta_episode_index(self, episode_index: int) -> int:
        return int(self.meta_id_map.get(int(episode_index), int(episode_index)))

    def meta_row(self, episode_index: int) -> pd.Series | None:
        """取该 episode 对应的 meta 行；编号对不上或 meta 缺失时返回 None。"""
        if self.episodes.empty or "episode_index" not in self.episodes.columns:
            return None
        rows = self.episodes[self.episodes["episode_index"] == self.meta_episode_index(episode_index)]
        return rows.iloc[0] if len(rows) else None

    def episode_segments(self, episode_index: int) -> pd.DataFrame:
        """取该 episode 在 meta/episodes 中的全部原始行（按源文件顺序）。

        单段 episode 返回 1 行；多段（同一集被切成两段 take）返回多行，
        每行各自带 length 与视频窗口，清洗阶段据此拆分而不是丢弃后一段。
        """
        raw = self.episodes_raw
        if raw is None or raw.empty or "episode_index" not in raw.columns:
            row = self.meta_row(episode_index)
            return pd.DataFrame([row]) if row is not None else pd.DataFrame()
        target = self.meta_episode_index(episode_index)
        return raw[raw["episode_index"] == target]

    @property
    def num_frames(self) -> int:
        """总帧数；流式模式（frames 未加载）下由 meta 的 episode length 求和。"""
        if len(self.frames):
            return int(len(self.frames))
        return int(self.frames_by_episode().sum())

    @property
    def episode_indices(self) -> list[int]:
        """数据侧的 episode 编号（与 parquet 里 episode_index 列同一空间）。

        两侧编号不一致时以 data 为准：valider 按数据流遍历，下游一律用这套编号。
        """
        if self.data_episode_indices:
            return list(self.data_episode_indices)
        if self.meta_id_map:
            return sorted(self.meta_id_map)
        if len(self.frames) and "episode_index" in self.frames.columns:
            values = pd.to_numeric(self.frames["episode_index"], errors="coerce").dropna()
            # 列存在但全是脏值（字符串/NaN）时退回 meta 编号，让下游把
            # 「meta 声明了 episode 但数据读不到」如实标成 episode_read_error
            if len(values):
                return sorted({int(x) for x in values})
        if "episode_index" not in self.episodes.columns:
            return []
        values = pd.to_numeric(self.episodes["episode_index"], errors="coerce").dropna()
        return sorted({int(x) for x in values})

    @property
    def meta_only_episode_indices(self) -> list[int]:
        """meta 有记录但 data 侧没有对应编号的 episode。

        remapped 模式下两侧编号本来就不同，不能据此报「数据读不到」；
        原生编号空间里 data 编号一定是 meta 编号的子集，此时差集就是真正
        「meta 有、data 没有」的 episode（损坏分片、episode_index 全坏等）。
        这些 episode 由 validator 标记 episode_read_error，而不是从结果里
        静默消失。
        """
        if self.id_reconciliation.get("mode") == "remapped":
            return []
        if self.episodes.empty or "episode_index" not in self.episodes.columns:
            return []
        values = pd.to_numeric(self.episodes["episode_index"], errors="coerce").dropna()
        meta_ids = {int(x) for x in values}
        data_ids = set(self.data_episode_indices)
        if not data_ids:
            # 一条 data 行都读不到（全部损坏/缺 episode_index）：meta 声明的
            # episode 都应显式报读取失败，与原流式行为一致。
            return sorted(meta_ids)
        if not data_ids <= meta_ids:
            return []
        return sorted(meta_ids - data_ids)

    @property
    def column_names(self) -> list[str]:
        """可用列名；frames 未加载时按 info.json 的特征 + 核心列推断。"""
        if len(self.frames):
            return [c for c in self.frames.columns if c != SOURCE_COL]
        return list(dict.fromkeys([*self.features.keys(), *CORE_FRAME_COLUMNS]))

    def has_column(self, name: str) -> bool:
        return name in self.frames.columns if len(self.frames) else name in self.column_names

    def frames_by_episode(self) -> pd.Series:
        """episode_index（数据侧）-> 帧数；frames 未加载时取 meta 的 length 列。"""
        if len(self.frames):
            if "episode_index" not in self.frames.columns:
                # 非标准字段名（episode 标识被改名/缺失）：无法按 episode 聚合
                return pd.Series(dtype="int64")
            return self.frames.groupby("episode_index").size()
        if len(self.episodes) and "length" in self.episodes.columns:
            lengths = pd.to_numeric(self.episodes["length"], errors="coerce").fillna(0).astype(int)
            if "episode_index" not in self.episodes.columns:
                return pd.Series(dtype="int64")
            indices = pd.to_numeric(self.episodes["episode_index"], errors="coerce")
            valid = indices.notna()
            if not valid.all():
                LOG.warning("meta/episodes 有 %d 行 episode_index 非法，帧数统计已跳过",
                            int((~valid).sum()))
            series = pd.Series(
                lengths[valid].to_numpy(),
                index=indices[valid].astype("int64").to_numpy(),
                dtype="int64",
            )
            if self.meta_id_map:
                # meta 侧编号要换算回数据侧，否则与 frames/校验结果对不上
                inv = {int(m): int(d) for d, m in self.meta_id_map.items()}
                series = pd.Series(
                    [int(v) for k, v in series.items() if int(k) in inv],
                    index=[inv[int(k)] for k in series.index if int(k) in inv],
                    dtype="int64",
                ).sort_index()
            return series
        return pd.Series(dtype="int64")

    def frame_count_of(self, episode_index: int) -> int:
        """单个 episode 的帧数；优先 meta 的 length，避免为拿长度去读整段帧数据。"""
        if len(self.frames):
            if "episode_index" not in self.frames.columns:
                return 0
            return int((self.frames["episode_index"] == episode_index).sum())
        row = self.meta_row(episode_index)
        if row is not None and "length" in self.episodes.columns:
            try:
                return int(row["length"])
            except (TypeError, ValueError):
                return 0
        return 0

    @property
    def video_features(self) -> list[str]:
        """真正的视频特征（mp4）。图像特征逐帧嵌在 parquet 里，不能按视频文件定位。"""
        return [
            key
            for key, spec in self.features.items()
            if str(spec.get("dtype", "")).lower() == "video"
        ]

    @property
    def image_features(self) -> list[str]:
        """内嵌图像特征（dtype=image），随 data/*.parquet 一起存储，无独立视频文件。"""
        return [
            key
            for key, spec in self.features.items()
            if str(spec.get("dtype", "")).lower() == "image"
        ]

    def feature_names(self, key: str) -> list[str]:
        """info.json 里某个特征的维度名（features[key].names），缺失时返回空列表。

        兼容两种写法：{0: "j0", ...}（按索引）与 {"joints": ["j0", ...]}（分组）。
        """
        spec = self.features.get(key, {}) or {}
        names = spec.get("names") or []
        if isinstance(names, dict):
            vals = list(names.values())
            if all(isinstance(v, (list, tuple)) for v in vals):
                names = [str(x) for v in vals for x in v]
            else:
                try:
                    names = [names[k] for k in sorted(names, key=lambda s: int(s))]
                except (TypeError, ValueError):
                    names = [str(v) for v in vals]
        return [str(n) for n in names] if isinstance(names, (list, tuple)) else []

    @property
    def joint_names(self) -> list[str]:
        names = self.feature_names(STATE_KEY)
        dim = _feature_dim(self.features.get(STATE_KEY, {}))
        if names and len(names) == dim:
            return names
        return [f"dim_{i}" for i in range(dim)]

    @property
    def schema(self) -> dict[str, str]:
        """字段 schema：列名 -> "dtype shape"，直接从 parquet 实际类型 + info.json 描述合成。

        frames 未加载（流式）时退化为 info.json 描述，保证报告字段不空。
        """
        out: dict[str, str] = {}
        if not len(self.frames):
            for key, spec in self.features.items():
                dtype = str(spec.get("dtype", ""))
                if dtype.lower() in {"video", "image"}:
                    out[key] = f"video {spec.get('shape')}"
                else:
                    dim = _feature_dim(spec)
                    out[key] = dtype + (f" [{dim}]" if dim else "")
            return out
        for col, dtype in self.frames.dtypes.items():
            if col == SOURCE_COL:
                continue
            out[col] = str(dtype)
        for key, spec in self.features.items():
            if key in out:
                dim = _feature_dim(spec)
                out[key] = f"{out[key]}" + (f" [{dim}]" if dim else "")
            elif str(spec.get("dtype", "")).lower() in {"video", "image"}:
                shape = spec.get("shape")
                out[key] = f"video {shape}"
        return out

    def episode_frame(self, episode_index: int) -> pd.DataFrame:
        """取某个 episode 的所有帧，按 frame_index 升序。

        frames 未加载（流式）时按需从 parquet 读该 episode，内存只驻留一段。
        """
        if len(self.frames):
            if "episode_index" not in self.frames.columns:
                return pd.DataFrame()
            sub = self.frames[self.frames["episode_index"] == episode_index]
        else:
            sub = self._read_episode(episode_index)
        if "frame_index" in sub.columns:
            sub = sub.sort_values("frame_index", kind="stable")
        return sub

    def episode_frame_raw(self, episode_index: int) -> pd.DataFrame:
        """取某个 episode 的所有帧，保持 parquet 存储顺序（不按 frame_index 排序）。

        多段 take 拼接的 episode 里 frame_index 会重复（每段都从 0 开始），
        按 frame_index 排序会把两段行交错（0,0,1,1,...），拆分/重写必须用原始顺序。
        因此这里逐文件读取并按文件名顺序拼接，与 cleaner 写回时的行序一致。

        相比 episode_frame 的两处改进：
          1. episode_index 列可能是字符串类型（行为如 "42"），filter 前先探测列类型
             并把 filter 值转成对应类型，避免永不命中。
          2. 带 columns 选择裁剪 IO——读全列（含重型二维特征如点云）在多段集上是重 IO，
             调用方若需要特定列可以传，但默认读全列保持向后兼容。
        """
        parts: list[pd.DataFrame] = []
        for path in self.data_files:
            try:
                # 先探测 episode_index 列类型（只读一列 schema 级）
                schema = pq.read_schema(path)
                if "episode_index" not in schema.names:
                    continue
                ep_col_type = schema.field("episode_index").type
                # 决定 filter 值类型：int 列用 int，字符串列用 str
                filter_val: Any = (
                    str(episode_index) if pa.types.is_string(ep_col_type) else episode_index
                )
                table = pq.read_table(
                    path,
                    filters=[("episode_index", "=", filter_val)],
                )
            except Exception:  # noqa: BLE001 - 不支持 filter 时退回全量读
                try:
                    table = pq.read_table(path)
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("读取 %s 失败: %s", path.name, exc)
                    continue
            df = table.to_pandas()
            if "episode_index" in df.columns:
                # 字符串列也能安全对比
                df = df[df["episode_index"].astype(str) == str(episode_index)]
            if len(df):
                parts.append(df)
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)

    def data_file_of(self, episode_index: int) -> Path | None:
        """定位 episode 所在的数据文件；meta 没记录时靠单文件/扫描兜底。"""
        row = self.meta_row(episode_index)
        if row is not None:
            chunk, file_idx = row.get("data/chunk_index"), row.get("data/file_index")
            if pd.notna(chunk) and pd.notna(file_idx):
                tmpl = self.info.get("data_path") or DEFAULT_DATA_PATH
                try:
                    rel = tmpl.format(
                        chunk_index=int(chunk),
                        file_index=int(file_idx),
                        episode_index=int(episode_index),
                    )
                except (KeyError, IndexError, ValueError, TypeError):
                    rel = None
                if rel:
                    path = self.root / rel
                    if path.is_file():
                        return path
        if len(self.data_files) == 1:
            return self.data_files[0]
        return None

    def _read_episode(self, episode_index: int) -> pd.DataFrame:
        """流式模式下读单个 episode：优先 meta 指向的文件，否则逐文件过滤。"""
        target = self.data_file_of(episode_index)
        candidates = [target] if target is not None else list(self.data_files)
        for path in candidates:
            try:
                table = pq.read_table(path, filters=[("episode_index", "=", int(episode_index))])
            except Exception:  # noqa: BLE001 - 不支持 filter 时退回全量读
                try:
                    table = pq.read_table(path)
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("读取 %s 失败: %s", path.name, exc)
                    continue
            df = table.to_pandas()
            if "episode_index" in df.columns:
                df = df[df["episode_index"] == episode_index]
            if not df.empty:
                return df.reset_index(drop=True)
        return pd.DataFrame()

    def task_of(self, episode_index: int) -> str:
        """episode 的任务描述；拿不到时返回空串（由 validator 判定是否异常）。"""
        row = self.meta_row(episode_index)
        if row is not None and "tasks" in self.episodes.columns:
            val = row.get("tasks")
            if isinstance(val, str):
                if val.strip():
                    return val.strip()
            elif isinstance(val, (list, tuple)) or hasattr(val, "__len__"):
                # parquet 的 list 列可能读成 ndarray/其它序列，不能只判断 list/tuple
                try:
                    if len(val):
                        first = val[0]
                        if isinstance(first, str) and first.strip():
                            return first.strip()
                except (TypeError, IndexError):
                    pass
        if TASK_INDEX_KEY in self.frames.columns and "episode_index" in self.frames.columns:
            sub = self.frames.loc[self.frames["episode_index"] == episode_index, TASK_INDEX_KEY]
            if len(sub):
                try:
                    ti = int(sub.iloc[0])
                except (TypeError, ValueError):
                    return ""
                return str(self.tasks.get(ti, "")).strip()
        return ""

    def video_file(self, camera: str, episode_index: int) -> Path | None:
        """定位某个 episode 在某相机下的视频文件。"""
        loc = self.video_location(camera, episode_index)
        return loc[0] if loc else None

    def video_location(
        self, camera: str, episode_index: int, *, require_exists: bool = True
    ) -> tuple[Path, float, float] | None:
        """返回 (视频文件, from_timestamp, to_timestamp)；无定位信息时 from/to 为 (-1, -1)。

        ``require_exists=False`` 时只要能从 meta/模板推出路径就返回，即使文件不存在。
        质检需要这个区分：路径推得出来但文件不在 = 视频缺失（数据缺陷），
        路径根本推不出来 = 不可评估（定位信息缺失）。默认 True 保持清洗器行为不变。
        """
        row = self.meta_row(episode_index)
        ck, fk = f"videos/{camera}/chunk_index", f"videos/{camera}/file_index"
        ft, tt = f"videos/{camera}/from_timestamp", f"videos/{camera}/to_timestamp"
        if row is not None:
            chunk = _as_int(row.get(ck)) if ck in self.episodes.columns else None
            file_idx = _as_int(row.get(fk)) if fk in self.episodes.columns else None
            if chunk is not None and file_idx is not None:
                path = self._video_path_from_template(
                    camera, chunk, file_idx, require_exists=require_exists
                )
                if path is not None:
                    from_ts = _as_float(row.get(ft)) if ft in self.episodes.columns else None
                    to_ts = _as_float(row.get(tt)) if tt in self.episodes.columns else None
                    return path, from_ts if from_ts is not None else -1.0, to_ts if to_ts is not None else -1.0
        # v2.1：优先按 info.json 的 video_path 模板定位
        # （如 videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4）
        if str(self.codebase_version).startswith("v2") and self.info.get("video_path"):
            chunks_size = _as_int(self.info.get("chunks_size")) or 1000
            episode_chunk = episode_index // chunks_size
            fields = {
                "video_key": camera, "camera": camera,
                "episode_index": episode_index, "episode_chunk": episode_chunk,
                "chunk_index": episode_chunk, "file_index": episode_index,
            }
            try:
                rel = str(self.info["video_path"]).format(**fields)
            except (KeyError, IndexError, ValueError):
                rel = None
            if rel:
                path = self.root / rel
                if path.is_file() or not require_exists:
                    return path, 0.0, -1.0
        # v2.1：文件名里带 episode 序号，视频按 chunk 分目录存放
        # （videos/chunk-000/<camera>/episode_000000.mp4，也兼容 videos/<camera>/）
        # 目录名常省略 observation.images. 前缀，因此短名也要试
        vroot = self.root / "videos"
        short = camera.split("observation.images.")[-1]
        names = [camera, short] if short != camera else [camera]
        cam_dirs = [vroot / name for name in names]
        cam_dirs += [p for name in names for p in sorted(vroot.glob(f"chunk-*/{name}"))]
        for cam_dir in cam_dirs:
            if cam_dir.is_dir():
                cands = sorted(cam_dir.rglob(f"*{episode_index:06d}.mp4"))
                if cands:
                    return cands[0], 0.0, -1.0
        # 兜底：该相机只有一个文件（常见于单 episode 导出）
        files = self.video_index.get(camera, {})
        if len(files) == 1:
            return next(iter(files.values())), 0.0, -1.0
        return None

    def video_locations(
        self, camera: str, episode_index: int, *, require_exists: bool = True
    ) -> list[tuple[Path, float, float]]:
        """该 episode 全部 meta 段的 (视频文件, from_timestamp, to_timestamp) 列表。

        单段 episode 返回 1 项，与 video_location 同源；多段（双 take）每段一项——
        各段有各自的窗口，甚至各自的视频文件。质检按段计量（"按 take 量"）用这个，
        video_location 仍取首段，清洗器行为不变。
        """
        out: list[tuple[Path, float, float]] = []
        ck, fk = f"videos/{camera}/chunk_index", f"videos/{camera}/file_index"
        ft, tt = f"videos/{camera}/from_timestamp", f"videos/{camera}/to_timestamp"
        segments = self.episode_segments(episode_index)
        if len(segments) and ck in segments.columns and fk in segments.columns:
            for _, row in segments.iterrows():
                chunk = _as_int(row.get(ck))
                file_idx = _as_int(row.get(fk))
                if chunk is None or file_idx is None:
                    continue
                path = self._video_path_from_template(
                    camera, chunk, file_idx, require_exists=require_exists
                )
                if path is None:
                    continue
                from_ts = _as_float(row.get(ft)) if ft in segments.columns else None
                to_ts = _as_float(row.get(tt)) if tt in segments.columns else None
                out.append((path, from_ts if from_ts is not None else -1.0,
                            to_ts if to_ts is not None else -1.0))
        if out:
            return out
        loc = self.video_location(camera, episode_index, require_exists=require_exists)
        return [loc] if loc is not None else []

    def _video_path_from_template(
        self, camera: str, chunk: int, file: int, *, require_exists: bool = True
    ) -> Path | None:
        idx = self.video_index.get(camera) or {}
        if (chunk, file) in idx:
            return idx[(chunk, file)]
        tmpl = self.info.get("video_path") or DEFAULT_VIDEO_PATH
        try:
            rel = tmpl.format(video_key=camera, chunk_index=chunk, file_index=file)
        except (KeyError, IndexError, ValueError):
            return None
        path = self.root / rel
        return path if path.is_file() or not require_exists else None

    def summary(self) -> dict[str, Any]:
        per_ep = self.frames_by_episode()
        columns = self.column_names
        return {
            "root": str(self.root),
            "codebase_version": self.codebase_version,
            "fps": self.fps,
            "robot_type": self.info.get("robot_type"),
            "num_episodes": self.num_episodes,
            "num_frames": self.num_frames,
            "total_tasks": len(self.tasks),
            "episode_indices": self.episode_indices,
            "truncated_to": self.truncated_to,
            "frames_per_episode": {
                "min": int(per_ep.min()) if len(per_ep) else 0,
                "max": int(per_ep.max()) if len(per_ep) else 0,
                "mean": round(float(per_ep.mean()), 2) if len(per_ep) else 0.0,
            },
            "columns": columns,
            "schema": self.schema,
            "state_key": STATE_KEY if self.has_column(STATE_KEY) else None,
            "action_key": ACTION_KEY if self.has_column(ACTION_KEY) else None,
            "num_state_dims": _feature_dim(self.features.get(STATE_KEY, {})),
            "num_action_dims": _feature_dim(self.features.get(ACTION_KEY, {})),
            "joint_names": self.joint_names,
            "video_features": {
                cam: [str(p.relative_to(self.root)) for p in files.values()]
                for cam, files in self.video_index.items()
            },
            "episode_meta_columns": [c for c in self.episodes.columns],
            "has_stats": bool(self.stats),
        "pointcloud_features": list(self.heavy_features),
    }


def load_dataset(
    dataset_path: str | Path,
    max_episodes: int | None = None,
    *,
    load_frames: bool = True,
    include_heavy: bool = False,
) -> LeRobotDatasetView:
    """加载本地 LeRobot 数据集，返回只读视图。

    Args:
        dataset_path: 数据集根目录（含 meta/info.json）。
        max_episodes: 只加载前 N 个 episode（按 episode_index 升序），None 表示全量。
        load_frames: False 时只读元信息，不读 parquet 帧数据。
        include_heavy: True 时把点云等二维重型特征也读进内存。默认 False：
            512×6 的点云乘以 2 万帧会占用 GB 级内存，且主质检流程用不到，
            点云清洗阶段改用流式逐帧读取。
    """
    root = Path(dataset_path).expanduser().resolve()
    if not root.is_dir():
        raise DatasetFormatError(f"数据集目录不存在: {root}")

    info = _read_info(root)
    stats = _read_json(root / "meta" / "stats.json")
    features = info.get("features") or {}
    if not isinstance(features, dict):
        LOG.warning("info.json 的 features 不是对象（%s），按空特征处理", type(features).__name__)
        features = {}
    else:
        bad = [str(k) for k, v in features.items() if not isinstance(v, dict)]
        if bad:
            LOG.warning("info.json 有 %d 个特征描述不是对象，已忽略: %s", len(bad), bad[:5])
            features = {k: v for k, v in features.items() if isinstance(v, dict)}
    fps = _safe_fps(info.get("fps") or 30.0)
    version = str(info.get("codebase_version") or "unknown")

    tasks = _read_tasks(root)
    data_files = _discover_data_files(root, info)
    if load_frames and not data_files:
        raise DatasetFormatError(f"未在 {root} 下找到任何 data/*.parquet")

    episodes_meta, meta_duplicates, episodes_raw = _read_episodes_meta(root, info)
    video_index = _discover_videos(root)

    heavy = heavy_feature_keys(features) if not include_heavy else []
    if heavy:
        LOG.info("检测到 %d 个重型二维特征，默认不载入内存（点云阶段按需流式读取）: %s",
                 len(heavy), ", ".join(heavy))

    frames = pd.DataFrame()
    truncated_to = None
    keep: set[int] | None = None

    # episode 编号空间对齐：behavior1k 这类数据集 meta/episodes 用全局 ID（420010, 420020, …），
    # data 里是 0..N-1，不对齐则视频窗口、任务等 meta 定位全部落空
    data_summary = _data_episode_summary(frames if load_frames else None, data_files)
    data_episode_ids = (
        sorted({int(x) for x in data_summary["episode_index"].tolist()})
        if data_summary is not None and len(data_summary)
        else []
    )
    meta_id_map, reconciliation = _reconcile_episode_ids(episodes_meta, data_summary, fps)

    # Schema 契约审计：只读 schema 与两列极值，不额外加载整表。
    # 取所有分片的并集，并保留逐分片 schema 供跨分片一致性审计——只看首个
    # 分片会漏掉“后续分片缺列”的情况。
    data_file_schemas, counted_rows = (
        _scan_data_file_meta(data_files) if data_files else ({}, None)
    )
    data_columns = set().union(*data_file_schemas.values()) if data_file_schemas else set()
    if reconciliation.get("mode") == "remapped":
        LOG.warning(
            "data 与 meta 的 episode 编号空间不同，已按顺序建立映射并通过证据校验：%s",
            {k: reconciliation[k] for k in ("data_ids", "meta_ids", "overlap",
                                            "length_agreement", "video_agreement")
             if k in reconciliation},
        )
    elif reconciliation.get("mode") == "ambiguous":
        LOG.warning("episode 编号无法可靠对齐，依赖 meta 的定位检查将标记为「不可评估」：%s",
                    reconciliation.get("reason"))

    if max_episodes is not None and max_episodes > 0:
        # 一律按 data 侧的实际编号截断：流式模式没有 frames 时，旧实现会退回
        # meta 编号，再用 meta 编号去过滤 data 行，结果一帧都匹配不上。
        if data_summary is not None and len(data_summary):
            all_eps = [int(x) for x in data_summary["episode_index"].tolist()]
        else:
            all_eps = _episode_order(episodes_meta, data_files)
        keep = set(all_eps[:max_episodes])
        data_episode_ids = [ep for ep in data_episode_ids if ep in keep]
        # 只有真截掉了 episode 才算部分视图：max_episodes 大于实际集数时数据是
        # 完整的，置位会让下游（清洗、stats 对账、报告 partial 标记）误以为
        # 拿到的是子集，白跑一次逐集重建。
        if len(keep) < len(set(all_eps)):
            truncated_to = len(keep)
            LOG.info("--max_episodes 生效：只加载前 %d 个 episode", truncated_to)

    if load_frames:
        corrupted: list[dict[str, str]] = []
        frames = _read_frames(data_files, keep, exclude=tuple(heavy), corrupted=corrupted)
        if episodes_meta is None or episodes_meta.empty:
            LOG.warning("meta/episodes 缺失，回退为从帧数据推导 episode 元信息")
            episodes_meta = _episodes_from_frames(frames)

    if keep is not None and episodes_meta is not None and not episodes_meta.empty:
        wanted_meta = {int(meta_id_map.get(k, k)) for k in keep}
        meta_ids = set(pd.to_numeric(episodes_meta["episode_index"], errors="coerce").dropna().astype(int))
        if meta_id_map or wanted_meta & meta_ids:
            episodes_meta = episodes_meta[episodes_meta["episode_index"].isin(wanted_meta)].reset_index(drop=True)
            if len(episodes_raw):
                episodes_raw = episodes_raw[episodes_raw["episode_index"].isin(wanted_meta)].reset_index(drop=True)
            if meta_id_map:
                meta_id_map = {k: v for k, v in meta_id_map.items() if k in keep}
        else:
            LOG.warning(
                "--max_episodes 的 data 编号与 meta 编号无法对齐（ambiguous），"
                "保留完整 meta 行以免定位信息丢失"
            )

    if episodes_meta is None:
        episodes_meta = pd.DataFrame(columns=["episode_index", "length"])
    if episodes_raw is None:
        episodes_raw = pd.DataFrame()

    view = LeRobotDatasetView(
        root=root,
        info=info,
        stats=stats,
        features=features,
        tasks=tasks,
        episodes=episodes_meta,
        episodes_raw=episodes_raw,
        frames=frames,
        video_index=video_index,
        codebase_version=version,
        fps=fps,
        truncated_to=truncated_to,
        data_files=data_files,
        data_episode_indices=data_episode_ids,
        heavy_features=heavy,
        corrupted_files=corrupted if load_frames else [],
        meta_id_map=meta_id_map,
        id_reconciliation=reconciliation,
        data_columns=data_columns,
        meta_duplicate_conflicts=meta_duplicates,
    )
    # info.total_frames 必须与 data 的实际行数对账：流式模式下 view.num_frames 来自
    # meta 的 length 之和，用它校验等于 meta 自证，抓不到 data 被截断而 meta/info
    # 内部一致的情况。data_summary 始终来自逐文件实际读取；仅无数据文件时退回 num_frames。
    data_rows_actual = (
        counted_rows
        if counted_rows is not None
        else (
            int(data_summary["rows"].sum())
            if data_summary is not None and len(data_summary) and "rows" in data_summary.columns
            else view.num_frames
        )
    )
    view.schema_contract = audit_schema(
        features=features,
        splits=info.get("splits"),
        total_episodes=info.get("total_episodes") or view.num_episodes,
        data_columns=data_columns,
        data_summary=data_summary,
        data_file_schemas=data_file_schemas,
        info_total_episodes=info.get("total_episodes"),
        info_total_frames=info.get("total_frames"),
        meta_episode_rows=len(view.episodes),
        data_rows=data_rows_actual,
        codebase_version=str(version),
        truncated=bool(view.truncated_to),
    )
    for item in view.schema_contract:
        LOG.warning("Schema 违约 [%s] %s：%s", item["severity"], item["column"], item["rule"])
    # 统一 info 中的 total_episodes / total_frames：以实际读到的为准（元数据可能已失真）
    LOG.info(
        "已加载 %d 个 episode / %d 帧（info.json 记录 %s episodes / %s frames），%d 个相机",
        view.num_episodes,
        view.num_frames,
        info.get("total_episodes"),
        info.get("total_frames"),
        len(video_index),
    )
    return view


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise DatasetFormatError(f"{path} 不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetFormatError(
            f"{path} 顶层必须是 JSON 对象，实际是 {type(data).__name__}"
        )
    return data


def _as_int(value: Any) -> int | None:
    """把可能带脏值的标量转成 int；NaN/Inf/字符串/非整数一律返回 None。"""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or not num.is_integer():
        return None
    return int(num)


def _as_float(value: Any) -> float | None:
    """把可能带脏值的标量转成有限 float；NaN/Inf/不可解析一律返回 None。"""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_fps(value: Any) -> float:
    """fps 缺失/非数字/非有限/非正时回退 30.0，避免后续帧数换算崩溃。"""
    fps = _as_float(value)
    if fps is None or fps <= 0:
        LOG.warning("info.json fps 非法（%r），回退为 30.0", value)
        return 30.0
    return fps


def _read_info(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise DatasetFormatError(f"缺少 meta/info.json，不是合法的 LeRobot 数据集: {root}")
    info = _read_json(info_path)
    if not info:
        raise DatasetFormatError(f"meta/info.json 为空: {info_path}")
    return info


def _read_tasks(root: Path) -> dict[int, str]:
    """task_index -> 任务文本。v3 用 tasks.parquet，v2.1 用 tasks.jsonl。"""
    pq_path = root / "meta" / "tasks.parquet"
    if pq_path.is_file():
        try:
            df = pq.read_table(pq_path).to_pandas()
        except Exception as exc:  # noqa: BLE001 - 损坏的元数据不应中断加载
            LOG.warning("读取 tasks.parquet 失败: %s", exc)
            df = pd.DataFrame()
        if not df.empty:
            tasks: dict[int, str] = {}
            if "task_index" in df.columns and "task" in df.columns:
                for ti, task in zip(df["task_index"], df["task"]):
                    key = _as_int(ti)
                    if key is not None:
                        tasks[key] = str(task)
            elif df.index.dtype.kind in "iu":
                tasks = {int(i): str(row.iloc[0]) for i, row in df.iterrows()}
            elif "task_index" in df.columns and len(df.columns) == 1:
                # 任务文本存放在索引里的变体（如 nsgzfei/w01_v3）：
                # index="Put the sweet potato into the white basket."、列只保留 task_index
                for text, ti in df["task_index"].items():
                    key = _as_int(ti)
                    if key is not None:
                        tasks[key] = str(text).strip()
            if tasks:
                return tasks

    jsonl = root / "meta" / "tasks.jsonl"
    if jsonl.is_file():
        tasks = {}
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and "task_index" in obj:
                    key = _as_int(obj["task_index"])
                    if key is not None:
                        tasks[key] = str(obj.get("task", ""))
        return tasks

    LOG.warning("未找到 meta/tasks.parquet 或 tasks.jsonl，任务描述将无法解析")
    return {}


def _discover_data_files(root: Path, info: dict) -> list[Path]:
    """按 info.json 的 data_path 模板扫描磁盘上实际存在的分片。

    模板只决定目录与文件名模式，编号一律以磁盘为准。旧实现把 chunks_size
    当作 chunk 总数、并在连续两个编号空洞处提前 break——前者在 chunks_size
    小于真实 chunk 数时漏扫整个 chunk，后者在 000/003 这种双空洞时丢掉 003
    及其后的文件；而 found 非空又阻止了 glob 兜底，最终静默漏掉数据。
    """
    tmpl = str(info.get("data_path") or DEFAULT_DATA_PATH)
    pattern = re.sub(r"\{[^{}]*\}", "*", tmpl)
    try:
        found = sorted(path for path in root.glob(pattern) if path.is_file())
    except (ValueError, NotImplementedError, OSError):
        found = []
    if not found and (root / "data").is_dir():
        # 模板异常（绝对路径/自定义占位符）时退回 data/ 全量扫描
        found = sorted((root / "data").rglob("*.parquet"))
    return found


def _discover_videos(root: Path) -> dict[str, dict[tuple[int, int], Path]]:
    """camera_key -> {(chunk, file): path}。兼容 v3 和 v2.1 两种命名。"""
    index: dict[str, dict[tuple[int, int], Path]] = {}
    vroot = root / "videos"
    if not vroot.is_dir():
        return index
    for path in sorted(vroot.rglob("*.mp4")):
        rel = path.relative_to(vroot)
        parts = rel.parts
        # v3: <camera>/chunk-000/file-000.mp4
        if len(parts) >= 3 and parts[1].startswith("chunk-"):
            cam = parts[0]
            try:
                chunk = int(parts[1].split("-")[1])
                file = int(path.stem.split("-")[1])
            except (IndexError, ValueError):
                continue
            index.setdefault(cam, {})[(chunk, file)] = path
        # v2.1: chunk-000/<camera>/episode_000000.mp4
        elif parts[0].startswith("chunk-") and len(parts) >= 3:
            cam = parts[1]
            try:
                chunk = int(parts[0].split("-")[1])
                ep = int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            index.setdefault(cam, {})[(chunk, ep)] = path
    return index


def _normalize_episodes_meta(df: pd.DataFrame) -> pd.DataFrame:
    """把 episode_index 统一成可比较的 int；非法行丢弃并告警。"""
    if "episode_index" not in df.columns:
        LOG.warning("meta/episodes 缺少 episode_index 列，无法用于定位")
        return df.reset_index(drop=True)
    numeric = pd.to_numeric(df["episode_index"], errors="coerce")
    bad = int(numeric.isna().sum())
    if bad:
        LOG.warning("meta/episodes 有 %d 行 episode_index 非法，已丢弃", bad)
    df = df.loc[numeric.notna()].copy()
    df["episode_index"] = numeric[numeric.notna()].astype("int64")
    if "length" in df.columns:
        df["length"] = pd.to_numeric(df["length"], errors="coerce").fillna(0).astype("int64")
    return df.sort_values("episode_index", kind="stable").reset_index(drop=True)


def _read_episodes_meta(
    root: Path, info: dict
) -> tuple[pd.DataFrame | None, dict[str, Any], pd.DataFrame]:
    """episode 级元数据（length / tasks / from_index / 视频区间）。

    返回 (去重后的元数据, 重复行冲突诊断, 未去重的原始行)。多行本身可安全去重，
    但同一 episode 的 length 或视频窗口互相矛盾时说明多次导出叠加，必须报出来；
    另外未去重的原始行要保留下来——同一集的多行也可能是多段 take，需要按段拆分。
    """
    ep_root = root / "meta" / "episodes"
    if ep_root.is_dir():
        files = sorted(ep_root.rglob("*.parquet"))
        if files:
            frames = []
            for f in files:
                try:
                    frames.append(pq.read_table(f).to_pandas())
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("读取 episode 元数据 %s 失败: %s", f, exc)
            if frames:
                df = pd.concat(frames, ignore_index=True)
                df = _normalize_episodes_meta(df)
                conflicts = _meta_duplicate_conflicts(df)
                raw = df.reset_index(drop=True)
                df = df.drop_duplicates(subset=["episode_index"]).reset_index(drop=True)
                return df, conflicts, raw

    jsonl = root / "meta" / "episodes.jsonl"
    if jsonl.is_file():
        rows = []
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if rows:
            raw = _normalize_episodes_meta(pd.DataFrame(rows))
            return raw.drop_duplicates(subset=["episode_index"]).reset_index(drop=True), {}, raw
    return None, {}, pd.DataFrame()


def _meta_duplicate_conflicts(df: pd.DataFrame) -> dict[str, Any]:
    """同一 episode_index 多行时，检查 length / 视频窗口是否互相矛盾。

    重复行内容一致可以安全去重；一旦 length 或视频时间窗不同，说明同一集
    被多次导出（甚至拼接了两次录制），静默保留首行会把长度不符误归因为
    视频帧数问题。
    """
    if "episode_index" not in df.columns or not df.duplicated("episode_index").any():
        return {}
    columns = ["length"] if "length" in df.columns else []
    columns += [
        c
        for c in df.columns
        if c.startswith("videos/")
        and (c.endswith("/from_timestamp") or c.endswith("/to_timestamp"))
    ]
    conflicting: list[int] = []
    for ep, group in df.groupby("episode_index", sort=True):
        if len(group) < 2:
            continue
        if any(group[c].nunique(dropna=False) > 1 for c in columns):
            conflicting.append(int(ep))
    if not conflicting:
        return {}
    return {
        "episodes": conflicting,
        "rows": int(len(df)),
        "unique_episodes": int(df["episode_index"].nunique()),
        "duplicate_rows": int(df.duplicated("episode_index").sum()),
    }


def _read_frames(
    files: list[Path], keep: set[int] | None, exclude: tuple[str, ...] = (),
    corrupted: list[dict[str, str]] | None = None,
) -> pd.DataFrame:
    """把 data/*.parquet 读成一张长表，记录来源文件便于清洗阶段原地重写。

    exclude 用于跳过点云/embedding 这类二维重型列：不读出来才不会占用 GB 级内存。

    毒数据防冲击：传入 corrupted 列表时，单个文件损坏（schema 读不出 / parquet
    截断 / 缺列）不再中断整个加载，而是记录 {"file", "error"} 后跳过；
    全部文件都不可读时仍抛 DatasetFormatError（没有数据就没有质检的意义）。
    """
    parts: list[pd.DataFrame] = []
    for path in files:
        try:
            cols = _columns_excluding(path, exclude)
            df: pd.DataFrame | None = None
            if keep is not None and _episode_index_is_integer(path):
                try:
                    table = pq.read_table(
                        path, columns=cols, filters=[("episode_index", "in", sorted(keep))]
                    )
                    df = table.to_pandas()
                except Exception as exc:  # noqa: BLE001 - 不支持 filter 时退回全量读
                    LOG.debug("按 episode 过滤读取 %s 失败，改为全量读取: %s", path.name, exc)
                    df = None
            if df is None:
                df = pq.read_table(path, columns=cols).to_pandas()
        except Exception as exc:  # noqa: BLE001
            if corrupted is None:
                raise DatasetFormatError(f"读取 parquet 失败: {path} -> {exc}") from exc
            LOG.error("数据文件损坏，已跳过（其中 episode 将标记 episode_read_error）: %s -> %s",
                      path.name, exc)
            corrupted.append({"file": str(path), "error": str(exc)})
            continue
        if df.empty:
            continue
        df[SOURCE_COL] = str(path)
        parts.append(df)

    if not parts:
        return pd.DataFrame()

    out = pd.concat(parts, ignore_index=True)
    # 类型归一必须在白名单过滤之前：字符串 episode_index 列与整数 keep 比较永远不命中，
    # 先过滤会把所有帧静默丢光（--max_episodes 下数据集看起来是空的）。
    for col in ("episode_index", "frame_index", "task_index", "index"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if keep is not None and "episode_index" in out.columns:
        out = out[out["episode_index"].isin(keep)]
    sort_cols = [c for c in ("episode_index", "frame_index") if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="stable")
    out = out.reset_index(drop=True)
    return out


def _episodes_from_frames(frames: pd.DataFrame) -> pd.DataFrame:
    if frames.empty or "episode_index" not in frames.columns:
        return pd.DataFrame(columns=["episode_index", "length"])
    grp = frames.groupby("episode_index")
    df = pd.DataFrame({"length": grp.size()}).reset_index()
    df["dataset_from_index"] = grp["index"].min().values if "index" in frames.columns else 0
    df["dataset_to_index"] = df["dataset_from_index"] + df["length"]
    return df


def _episode_order(episodes_meta: pd.DataFrame | None, data_files: list[Path]) -> list[int]:
    if episodes_meta is not None and not episodes_meta.empty and "episode_index" in episodes_meta.columns:
        values = pd.to_numeric(episodes_meta["episode_index"], errors="coerce").dropna()
        return sorted({int(x) for x in values})
    # 没有 episode 元数据时，从 parquet 里只读 episode_index 一列拿顺序
    seen: set[int] = set()
    for path in data_files:
        try:
            col = pq.read_table(path, columns=["episode_index"]).column("episode_index").to_pylist()
        except Exception:  # noqa: BLE001
            continue
        values = pd.to_numeric(pd.Series(col), errors="coerce").dropna()
        seen.update(int(x) for x in values)
    return sorted(seen)


def _scan_data_file_meta(
    data_files: list[Path],
) -> tuple[dict[str, set[str]], int | None]:
    """一次打开逐分片读 schema 与行数；坏文件跳过（由 corrupted_files 另行记录）。"""
    schemas: dict[str, set[str]] = {}
    total_rows = 0
    seen = 0
    for path in data_files:
        try:
            parquet = pq.ParquetFile(path)
            schemas[str(path)] = set(parquet.schema_arrow.names)
            total_rows += int(parquet.metadata.num_rows)
            seen += 1
        except Exception:  # noqa: BLE001
            continue
    return schemas, (total_rows if seen else None)


def _data_episode_summary(
    frames: pd.DataFrame | None, data_files: list[Path]
) -> pd.DataFrame:
    """数据侧每个 episode 的行数与首次出现顺序。

    有帧表时直接分组（零额外 IO）；流式模式下只读 episode_index 一列扫描，
    单列 IO 相对整表很小（128 万行约 10MB），是判定「能否安全映射」的必要代价。
    """
    if frames is not None and len(frames) and "episode_index" in frames.columns:
        episode_ids = pd.to_numeric(frames["episode_index"], errors="coerce")
        valid = episode_ids.notna()
        if not valid.all():
            LOG.warning("data 中有 %d 行 episode_index 非法，编号对齐扫描已跳过这些行",
                        int((~valid).sum()))
        if not valid.any():
            return pd.DataFrame(columns=["episode_index", "rows"])
        # 只拷贝必要列，避免把 state/action 等大列复制一份
        work = pd.DataFrame({"episode_index": episode_ids[valid].astype("int64")})
        has_index = "index" in frames.columns
        agg = {"rows": ("episode_index", "size")}
        if has_index:
            work["__idx"] = pd.to_numeric(frames.loc[valid, "index"], errors="coerce")
            agg["idx_min"] = ("__idx", "min")
            agg["idx_max"] = ("__idx", "max")
            agg["idx_nunique"] = ("__idx", "nunique")
        out = work.groupby("episode_index", sort=False).agg(**agg).reset_index()
        out["episode_index"] = out["episode_index"].astype("int64")
        for name in ("idx_min", "idx_max"):
            if name in out.columns:
                # -1 表示该集 index 全为非法值，schema 审计会据此报断裂
                out[name] = out[name].fillna(-1).astype("int64")
        return out
    if not data_files:
        return pd.DataFrame(columns=["episode_index", "rows"])

    # 顺带取 index 的每集极值：这是判定「index 是否还是全局帧号」的唯一证据，
    # 与 episode_index 同一趟读取，多一列的 IO 成本可忽略。
    # 注意逐分片判断 index 是否存在：旧实现只看首个分片，后续分片缺 index 时
    # 整文件被 except 跳过，data_summary 少算行数，误报 total_frames 缺口。
    order: list[int] = []
    counts: dict[int, int] = {}
    lows: dict[int, int] = {}
    highs: dict[int, int] = {}
    # 每集 index 的唯一值个数（按贡献文件分别记）：只判「跨度和行数相等」会漏掉
    # 「重复与断号互相抵消」——[0,1,1,3] 4 行、跨度 4，却有两个 1、缺一个 2。
    # 唯一值个数是唯一能戳穿它的廉价证据，与极值同一趟算出。
    uniques: dict[int, list[int]] = {}
    has_any_index = False
    invalid_rows = 0
    for path in data_files:
        try:
            names = set(pq.read_schema(path).names)
            if "episode_index" not in names:
                LOG.warning("分片 %s 缺少 episode_index，编号对齐扫描跳过该分片", path.name)
                continue
            file_has_index = "index" in names
            cols = ["episode_index", "index"] if file_has_index else ["episode_index"]
            table = pq.read_table(path, columns=cols)
            raw_ep = table.column("episode_index").to_pandas()
        except Exception as exc:  # noqa: BLE001 - 损坏文件交由 corrupted_files 记录
            LOG.debug("编号对齐扫描跳过 %s: %s", path.name, exc)
            continue
        has_any_index = has_any_index or file_has_index
        ep_values = pd.to_numeric(raw_ep, errors="coerce").to_numpy(dtype=float)
        keep = np.isfinite(ep_values)
        invalid_rows += int((~keep).sum())
        ep_values = ep_values[keep].astype("int64")
        idx_values = None
        if file_has_index:
            raw_idx = pd.to_numeric(table.column("index").to_pandas(), errors="coerce")
            idx_values = raw_idx.to_numpy(dtype=float)[keep]
        # 按物理行序的首次出现排序：np.unique 默认升序，会把乱序的 data 伪装成
        # 「顺序正常」，让下游的顺序配对失去唯一的兜底证据。
        uniq_vals, first_pos = np.unique(ep_values, return_index=True)
        for value in uniq_vals[np.argsort(first_pos, kind="stable")]:
            ep = int(value)
            mask = ep_values == value
            if ep not in counts:
                order.append(ep)
                counts[ep] = 0
            counts[ep] += int(mask.sum())
            if idx_values is not None:
                sub = idx_values[mask]
                finite = sub[np.isfinite(sub)]
                if finite.size:
                    lo, hi = int(finite.min()), int(finite.max())
                    lows[ep] = min(lows.get(ep, lo), lo)
                    highs[ep] = max(highs.get(ep, hi), hi)
                    uniques.setdefault(ep, []).append(int(np.unique(finite).size))
                else:
                    # 该集 index 全是 NaN/Inf：用 -1 占位，schema 审计会报断裂
                    lows.setdefault(ep, -1)
                    highs.setdefault(ep, -1)
                    uniques.setdefault(ep, []).append(0)
    if invalid_rows:
        LOG.warning("data 中有 %d 行 episode_index 非法，编号对齐扫描已跳过这些行", invalid_rows)
    if not order:
        return pd.DataFrame(columns=["episode_index", "rows"])
    data = {"episode_index": order, "rows": [counts[e] for e in order]}
    if has_any_index:
        data["idx_min"] = [lows.get(e, -1) for e in order]
        data["idx_max"] = [highs.get(e, -1) for e in order]
        # 跨多个文件的 episode 无法在这里合并去重（避免为几百 MB 数据建全量集合），
        # 记 NaN 表示「未知」，由 schema 侧跳过唯一性判据而不是猜一个值。
        data["idx_nunique"] = [
            float(uniques[e][0]) if len(uniques.get(e) or ()) == 1 else float("nan")
            for e in order
        ]
    out = pd.DataFrame(data)
    for name in out.columns:
        out[name] = out[name].astype("float64" if name == "idx_nunique" else "int64")
    return out


def _reconcile_episode_ids(
    episodes_meta: pd.DataFrame | None,
    data_summary: pd.DataFrame | None,
    fps: float,
    *,
    min_agreement: float = 0.99,
) -> tuple[dict[int, int], dict[str, Any]]:
    """建立 data episode_index -> meta episode_index 的映射，并给出可核查的证据。

    只在两侧编号集合不一致、但能通过「顺序 + 行数 + 视频窗口」三重校验证明是同一批
    episode 时才映射；任何一项证据不足都退回 ambiguous，禁止猜测——猜错的映射会把
    视频窗口、任务全部错配，比不映射更危险。

    Returns:
        (映射表, 诊断信息)。映射表为空表示两侧同名或无法映射。
    """
    if episodes_meta is None or episodes_meta.empty or "episode_index" not in episodes_meta.columns:
        return {}, {"mode": "unavailable", "reason": "缺少 meta/episodes，无处对齐"}
    if data_summary is None or data_summary.empty:
        return {}, {"mode": "unavailable", "reason": "缺少数据侧 episode 信息，无处对齐"}

    data_values = pd.to_numeric(data_summary["episode_index"], errors="coerce").dropna()
    meta_values = pd.to_numeric(episodes_meta["episode_index"], errors="coerce")
    dropped = int(meta_values.isna().sum())
    if dropped:
        LOG.warning("meta/episodes 有 %d 行 episode_index 非法，编号对齐已跳过这些行", dropped)
    data_ids = [int(x) for x in data_values.tolist()]
    meta_ids = sorted(int(x) for x in meta_values.dropna().tolist())
    if not data_ids or not meta_ids:
        return {}, {"mode": "unavailable", "reason": "episode_index 全为非法值，无处对齐"}
    data_set, meta_set = set(data_ids), set(meta_ids)
    diag: dict[str, Any] = {
        "data_ids": len(data_set),
        "meta_ids": len(meta_set),
        "overlap": len(data_set & meta_set),
        "data_id_range": [min(data_ids), max(data_ids)],
        "meta_id_range": [min(meta_ids), max(meta_ids)],
        "data_order_sorted": data_ids == sorted(data_ids),
    }

    if data_set == meta_set:
        diag.update(mode="native", note="两侧 episode 编号一致，未做映射")
        return {}, diag

    if len(data_ids) != len(meta_ids):
        diag.update(
            mode="ambiguous",
            reason=f"episode 数量不一致（data {len(data_ids)} / meta {len(meta_ids)}），"
                   "无法建立一一映射，需人工确认后再质检",
        )
        return {}, diag

    if not diag["data_order_sorted"]:
        diag.update(
            mode="ambiguous",
            reason="data 中 episode 编号非升序，顺序配对不可信，需人工确认后再质检",
        )
        return {}, diag

    # 顺序假设验证：同名位置上的行数、视频窗口必须自洽
    rows_arr = data_summary["rows"].to_numpy(dtype="int64")
    meta_sorted = (
        episodes_meta.assign(episode_index=meta_values)
        .dropna(subset=["episode_index"])
        .sort_values("episode_index")
    )
    length_arr = None
    if "length" in meta_sorted.columns:
        lengths = pd.to_numeric(meta_sorted["length"], errors="coerce")
        if len(lengths) == len(rows_arr):
            length_arr = lengths.fillna(-1).to_numpy(dtype="int64")

    length_ok = int((rows_arr == length_arr).sum()) if length_arr is not None else 0
    diag["length_agreement"] = round(length_ok / len(data_ids), 4) if length_arr is not None else None

    video_ok, video_total = 0, 0
    for col_to in meta_sorted.columns:
        if not col_to.startswith("videos/") or not col_to.endswith("/to_timestamp"):
            continue
        col_from = col_to[: -len("/to_timestamp")] + "/from_timestamp"
        if col_from not in meta_sorted.columns:
            continue
        to_vals = pd.to_numeric(meta_sorted[col_to], errors="coerce").to_numpy(dtype=float)
        from_vals = pd.to_numeric(meta_sorted[col_from], errors="coerce").to_numpy(dtype=float)
        window = to_vals - from_vals
        frames_in_window = np.rint(window * max(fps, 1e-6))
        frames_in_window = np.where(np.isfinite(frames_in_window), frames_in_window, -1).astype("int64")
        n = min(len(frames_in_window), len(rows_arr))
        video_ok += int((frames_in_window[:n] == rows_arr[:n]).sum())
        video_total += n
    diag["video_agreement"] = round(video_ok / video_total, 4) if video_total else None

    evidence = [
        ratio for ratio in (diag.get("length_agreement"), diag.get("video_agreement"))
        if ratio is not None
    ]
    agreement = min(evidence) if evidence else 0.0
    diag["agreement"] = round(float(agreement), 4)
    diag["meta_id_step"] = int(np.median(np.diff(meta_ids))) if len(meta_ids) > 1 else None
    diag["meta_id_gaps"] = int((np.diff(meta_ids) != (diag["meta_id_step"] or 0)).sum()) if len(meta_ids) > 1 else 0

    if not evidence or agreement < min_agreement:
        diag.update(
            mode="ambiguous",
            reason="两侧编号不同且顺序映射的证据不足"
                   f"（行数一致率 {diag.get('length_agreement')}, 视频窗口一致率 {diag.get('video_agreement')}），"
                   "不做猜测映射",
        )
        return {}, diag

    mapping = {d: m for d, m in zip(data_ids, meta_ids)}
    diag.update(
        mode="remapped",
        note="两侧编号空间不同（meta 为全局 ID），已按顺序映射并通过行数/视频窗口校验",
        sample=[
            {"data": d, "meta": m, "rows": int(r), "meta_length": int(length_arr[i]) if length_arr is not None else None}
            for i, (d, m, r) in enumerate(zip(data_ids, meta_ids, rows_arr))
            if i < 3
        ],
    )
    return mapping, diag


def heavy_feature_keys(features: dict[str, Any]) -> list[str]:
    """识别二维重型特征（点云 / embedding）：shape=[N, D] 且 N*D 达到阈值。

    这类列用 pandas 读出来是「每行一个 ndarray」的对象列，Python 对象开销可达
    原始数据的数十倍；主质检流程不需要它们，因此默认不载入。
    """
    out: list[str] = []
    for key, spec in (features or {}).items():
        if not isinstance(spec, dict):
            continue
        shape = spec.get("shape")
        if not isinstance(shape, (list, tuple)) or len(shape) != 2:
            continue
        try:
            values = int(shape[0]) * int(shape[1])
        except (TypeError, ValueError):
            continue
        if values >= HEAVY_FEATURE_MIN_VALUES:
            out.append(key)
    return out


def _episode_index_is_integer(path: Path) -> bool:
    """parquet 下推过滤只对整数列安全：字符串列与整数白名单比较永远不命中。"""
    try:
        field = pq.read_schema(path).field("episode_index")
    except Exception:  # noqa: BLE001 - schema 读不出来交给全量读取兜底
        return False
    return field is not None and pa.types.is_integer(field.type)


def _columns_excluding(path: Path, exclude: tuple[str, ...]) -> list[str] | None:
    """parquet 实际列名去掉 exclude；无 exclude 时返回 None 表示读取全部列。"""
    if not exclude:
        return None
    try:
        names = pq.ParquetFile(path).schema_arrow.names
    except Exception:  # noqa: BLE001 - schema 读不出来就退回全量
        return None
    cols = [n for n in names if n not in set(exclude)]
    return cols or None


def _feature_dim(spec: dict[str, Any]) -> int:
    """从 info.json 的 feature 描述里推断该特征的维度。"""
    shape = spec.get("shape")
    if isinstance(shape, (list, tuple)) and shape:
        if len(shape) == 1:
            return int(shape[0])
        # 图像/视频 shape 是 [C, H, W]，不是向量维度
        return 0
    if isinstance(shape, int):
        return int(shape)
    names = spec.get("names")
    if isinstance(names, (list, tuple)):
        return len(names)
    return 0


def iter_frame_chunks(
    dataset: LeRobotDatasetView,
    columns: list[str] | None = None,
    episodes: Iterator[int] | list[int] | set[int] | None = None,
    corrupted: list[dict[str, str]] | None = None,
) -> Iterator[pd.DataFrame]:
    """按 data/*.parquet 分片顺序逐块产出帧数据（流式模式使用）。

    只读当前文件需要的列，内存峰值约等于单个 parquet 文件；episodes 非空时
    借助 pyarrow 的 row-group filter 只取这些 episode 的行。

    毒数据防冲击（与内存路径 _read_frames 同口径）：传入 corrupted 列表时，
    单个文件损坏不再抛 DatasetFormatError 中断整次扫描，而是记录
    {"file", "error"} 后跳过——其中的 episode 由调用方按
    「meta 有记录但没读到行」兜底标记 episode_read_error。
    """
    wanted: list[str] | None = None
    if columns is not None:
        available = set(dataset.column_names)
        wanted = [c for c in columns if c in available]
    keep = None if episodes is None else {int(e) for e in episodes}

    for path in dataset.data_files:
        file_wanted = wanted
        if wanted is not None:
            # 部分 v3 数据集（如 behavior1k）缺少 frame_index 等列；按文件真实 schema 过滤
            try:
                names = set(pq.ParquetFile(path).schema_arrow.names)
                file_wanted = [c for c in wanted if c in names]
            except Exception:  # noqa: BLE001 - schema 读不出来时让 read_table 报错
                pass
        # 下推过滤只对整数 episode_index 列安全：字符串/浮点列与整数白名单
        # 比较永不命中（数据集看起来变空），与内存路径 _read_frames 口径一致
        pushdown = keep is not None and _episode_index_is_integer(path)
        try:
            if pushdown:
                try:
                    table = pq.read_table(path, columns=file_wanted, filters=[("episode_index", "in", sorted(keep))])
                except Exception:  # noqa: BLE001 - 老版本 pyarrow 不支持 filter
                    table = pq.read_table(path, columns=file_wanted)
            else:
                table = pq.read_table(path, columns=file_wanted)
        except Exception as exc:  # noqa: BLE001
            if corrupted is None:
                raise DatasetFormatError(f"读取 parquet 失败: {path} -> {exc}") from exc
            LOG.error("数据分片损坏，已跳过（其中 episode 将标记 episode_read_error）: %s -> %s",
                      path.name, exc)
            corrupted.append({"file": str(path), "error": str(exc)})
            continue
        df = table.to_pandas()
        if df.empty:
            continue
        if keep is not None and "episode_index" in df.columns:
            # 类型归一必须在白名单过滤之前：字符串列与整数 keep 比较永不命中，
            # 先过滤会把所有帧静默丢光（--max_episodes 下数据集看起来是空的）
            df = df[pd.to_numeric(df["episode_index"], errors="coerce").isin(keep)]
            if df.empty:
                continue
        df[SOURCE_COL] = str(path)
        yield df
