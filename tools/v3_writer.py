#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""LeRobot v3 合成数据集的公共写盘件（仅供数据构造脚本使用，不属于主流程）。

make_demo_dataset.py（直写 v3 演示集）与 adapters/sim_acquisition.py（采集包
转 v3）共用三件事：向量列 + 索引列拼 arrow 表、stats.json 计算、ffmpeg 原始
帧编码。抽到这里避免三份同构实现漂移；主流程的清洗写盘在 pipeline/cleaner，
不受本模块影响。

调用方是 `python tools/xxx.py` 这类直跑脚本，导入前需把仓库根放进 sys.path
（tools/demo.py 有同款引导）。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa

#: 默认的向量特征列（两个调用方的列名一致）
VEC_COLUMNS = ("observation.state", "action")


def frames_table(rows: list[dict], vec_columns: tuple[str, ...] = VEC_COLUMNS) -> pa.Table:
    """把多个 episode 的行拼成一张 arrow 表，向量列用 fixed_size_list<float32>。

    rows 的每个元素是 {向量列: [1-D 数组, ...], 索引列: np.ndarray}；向量维度
    取第一行第一个向量列的首元素长度。
    """
    vec_dim = len(rows[0][vec_columns[0]][0])
    vec_type = pa.list_(pa.float32(), vec_dim)
    cols: dict[str, pa.Array] = {}
    for key in vec_columns:
        cols[key] = pa.array([v for r in rows for v in r[key]], type=vec_type)
    for key in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        cols[key] = pa.array(np.concatenate([r[key] for r in rows]))
    return pa.table(cols)


def compute_stats(state: np.ndarray, action: np.ndarray) -> dict:
    """observation.state / action 的逐维统计（有限行过滤，四分位 + 尾部分位）。"""
    out = {}
    for key, arr in (("observation.state", state), ("action", action)):
        finite = arr[np.isfinite(arr).all(axis=1)]
        out[key] = {
            "mean": np.round(finite.mean(axis=0), 6).tolist(),
            "std": np.round(finite.std(axis=0), 6).tolist(),
            "min": np.round(finite.min(axis=0), 6).tolist(),
            "max": np.round(finite.max(axis=0), 6).tolist(),
            "q01": np.round(np.quantile(finite, 0.01, axis=0), 6).tolist(),
            "q10": np.round(np.quantile(finite, 0.10, axis=0), 6).tolist(),
            "q50": np.round(np.quantile(finite, 0.50, axis=0), 6).tolist(),
            "q90": np.round(np.quantile(finite, 0.90, axis=0), 6).tolist(),
            "q99": np.round(np.quantile(finite, 0.99, axis=0), 6).tolist(),
        }
    return out


class VideoEncoder:
    """ffmpeg 原始帧编码器（H.264）；找不到 ffmpeg 时回退 opencv。

    逐帧 write() 流式喂帧，避免整段视频驻留内存；close() 负责收尾并在
    ffmpeg 失败时抛出带 stderr 摘要的异常。
    """

    def __init__(self, path: Path, *, size: tuple[int, int], fps: int,
                 input_pix_fmt: str = "bgr24", crf: int = 20,
                 preset: str = "veryfast", choice: str = "auto"):
        self.path = path
        self.use_ffmpeg = False
        self.writer = None
        self.proc = None
        if choice == "ffmpeg" or (choice == "auto" and shutil.which("ffmpeg")):
            self.tmp = tempfile.TemporaryFile()
            self.proc = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", input_pix_fmt,
                 "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
                 "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.tmp)
            self.use_ffmpeg = True
        else:
            try:
                import cv2  # 回退路径，仅在选择 opencv 或无 ffmpeg 时导入
            except ImportError as exc:
                raise RuntimeError("没有可用的 ffmpeg，且未安装 opencv-python，无法编码视频") from exc
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          fps, size)
            if not self.writer.isOpened():
                raise RuntimeError("opencv VideoWriter 打开失败，且没有可用的 ffmpeg")

    def write(self, frame: np.ndarray) -> None:
        if self.use_ffmpeg:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.writer.write(frame)

    def close(self) -> None:
        if self.use_ffmpeg:
            self.proc.stdin.close()
            rc = self.proc.wait()
            self.tmp.seek(0)
            err = self.tmp.read().decode("utf-8", "replace").strip()
            self.tmp.close()
            if rc != 0:
                raise RuntimeError(f"ffmpeg 编码失败（rc={rc}）：{err[-400:]}")
        else:
            self.writer.release()
