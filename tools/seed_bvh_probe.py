# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""BONES-SEED（bones-studio/seed）极简探查脚本：只取样本，不下全量。

背景
----
BONES-SEED 是 NVIDIA SONIC / GR00T-WBC 使用的动捕数据集：
142,220 条动作、约 288 小时、采集帧率 120 fps。仓库是 Gated（需申请），
全量约 114 GB，其中：
  - soma_uniform.tar.gz       ~45 GB  SOMA 统一骨骼 BVH（每个动作一个 .bvh）
  - soma_proportional.tar.gz  ~45 GB  按演员身材缩放的 SOMA BVH
  - g1.tar.gz                 ~24 GB  Unitree G1 的 MuJoCo CSV
  - soma_shapes/              很小    基础骨架 BVH + 身材参数 npz
  - metadata/*.parquet        4.5 MB  142,220 行元数据

因此本脚本分两条下载路径：
  1) snapshot_download(allow_patterns=...) 只拉「小文件」：
     README / LICENSE / soma_base_skel_minimal.bvh / 基础身材 npz / metadata parquet。
  2) 大 tar.gz 不整包下载：用 HTTP Range 只请求前 N MB（默认 50MB），
     再用 tarfile 流式解压，取出开头 1~2 个 .bvh 就立刻中断连接。
     gzip 不支持随机 seek，但「从头顺序解压到够用为止」是可行的。

前置条件
--------
需要在 https://huggingface.co/datasets/bones-studio/seed 申请访问权限，
然后设置环境变量 HF_TOKEN（或先执行 huggingface-cli login）：
    PowerShell:  $env:HF_TOKEN = "hf_xxxxxxxx"
    bash:        export HF_TOKEN=hf_xxxxxxxx
未配置 token 时脚本会在下载前给出明确报错，而不是静默下载失败。

用法
----
    # 1. 只下小文件 + 前 50MB 动作样本，然后解析
    python tools/seed_bvh_probe.py

    # 2. 已手动拿到某个 BVH，只跑解析与 DataFrame
    python tools/seed_bvh_probe.py --bvh data/external/seed_sample/xxx.bvh

    # 3. 完全离线，只解析本地 LAFAN1 做对照组
    python tools/seed_bvh_probe.py --local-only

输出内容
--------
    - 关节命名规范（并与 LAFAN1 做集合对比）
    - 帧率 fps（由 BVH 头部 Frame Time 反推）
    - 骨骼树层级 + 每关节通道数与通道顺序
    - 两个 DataFrame：逐帧原始通道值 / 前向运动学算出的世界坐标
"""

from __future__ import annotations

import argparse
import io
import math
import os
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO_ID = "bones-studio/seed"
# 只下载这些「小文件」：合计约 4.6 MB，不含任何动作大包
SMALL_PATTERNS = [
    "README.md",
    "LICENSE.md",
    "soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh",
    "soma_shapes/soma_base_fit_mhr_params.npz",
    "metadata/seed_metadata_v004.parquet",
]
# 大包默认只流式读取前 50MB
DEFAULT_ARCHIVE = "soma_uniform.tar.gz"
DEFAULT_MAX_MB = 50


# ---------------------------------------------------------------------------
# 一、下载：小文件走 snapshot_download，大包走 Range 流式截断
# ---------------------------------------------------------------------------

def require_token() -> str:
    """提前检查 gated 访问凭证，避免下载到一半才报 401。"""
    from huggingface_hub import get_token

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    if not token:
        raise SystemExit(
            "该数据集是 Gated（需申请）。请先到\n"
            "  https://huggingface.co/datasets/bones-studio/seed\n"
            "申请访问，然后执行 huggingface-cli login，或设置环境变量：\n"
            '  PowerShell:  $env:HF_TOKEN = "hf_xxxxxxxx"\n'
            "未配置 token 时无法下载任何文件。"
        )
    return token


def download_small(local_dir: Path) -> None:
    """只拉元数据和骨架定义等小文件；整包动捕数据一个字节都不下。"""
    from huggingface_hub import snapshot_download  # 延迟导入，--local-only 时无依赖

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=SMALL_PATTERNS,
        max_workers=4,
    )
    print(f"[小文件] 已下载到 {local_dir}")


class _ByteLimit(io.RawIOBase):
    """把 HTTP 流包一层「最多读 N 字节」的限流器，超限直接 EOF。

    tarfile 需要的是文件对象语义的 read()，urllib3 的响应也能直接 read(n)，
    所以这里只实现最少的 readable/readinto 即可。
    """

    def __init__(self, raw, limit: int):
        self._raw = raw
        self._left = limit
        self.bytes_read = 0

    def readable(self) -> bool:  # tarfile 会检查
        return True

    def readinto(self, buf) -> int:  # BufferedReader 底层调用
        if self._left <= 0:
            return 0
        want = min(len(buf), self._left)
        data = self._raw.read(want) or b""
        if not data:
            return 0
        buf[: len(data)] = data
        self._left -= len(data)
        self.bytes_read += len(data)
        return len(data)


def fetch_motion_samples(
    local_dir: Path,
    archive: str,
    max_mb: int,
    n_motions: int,
) -> list[Path]:
    """只下载大 tar.gz 的前 max_mb MB，流式解出前 n_motions 个 .bvh。

    gzip 是顺序流，tar 也是顺序格式：从头解压、按需读压缩字节，
    取够样本就 close()，实际网络传输量 ≈ 解压到该位置所需的压缩字节数，
    上限由 max_mb 硬性卡住。
    """
    import requests
    from huggingface_hub import hf_hub_url

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        from huggingface_hub import get_token
        token = get_token()
    if not token:
        raise SystemExit("缺少 HF_TOKEN，无法访问 gated 数据集。")

    url = hf_hub_url(REPO_ID, archive, repo_type="dataset")
    limit = max_mb * 1024 * 1024
    headers = {"Authorization": f"Bearer {token}", "Range": f"bytes=0-{limit - 1}"}
    resp = requests.get(url, headers=headers, stream=True, timeout=60)
    resp.raise_for_status()
    if resp.status_code != 206:
        resp.close()
        raise SystemExit(
            f"服务器未返回 206 Partial Content（实际 {resp.status_code}），"
            "为避免误下全量已中止。请检查镜像是否支持 Range 请求。"
        )

    out_dir = local_dir / "bvh"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    stream = io.BufferedReader(_ByteLimit(resp.raw, limit), buffer_size=1 << 16)
    try:
        with tarfile.open(fileobj=stream, mode="r|gz") as tf:
            for member in tf:  # 流式迭代：必须按 tar 顺序消费
                if not member.isfile() or not member.name.endswith(".bvh"):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                try:
                    data = fh.read()
                except tarfile.ReadError:
                    # 字节上限正好切在文件中间：当前样本不完整，直接丢弃
                    print(f"[动作样本] 达到 {max_mb} MB 上限，{member.name} 不完整已跳过")
                    break
                dst = out_dir / Path(member.name).name
                dst.write_bytes(data)
                saved.append(dst)
                print(f"[动作样本] {member.name} -> {dst} ({dst.stat().st_size / 1024:.1f} KB)")
                if len(saved) >= n_motions:
                    break  # 关键：取够就退出，with 关闭时截断连接
    finally:
        resp.close()
    if not saved:
        raise SystemExit(
            f"在 {max_mb} MB 内没有取到完整的 BVH。可加大 --max-mb（例如 200）重试。"
        )
    print(f"[动作样本] 本次最多读取 {max_mb} MB 压缩数据，实得 {len(saved)} 个 BVH")
    return saved


# ---------------------------------------------------------------------------
# 二、BVH 解析：层级 + 通道 + 帧率（不依赖项目内部 IR，保持可独立运行）
# ---------------------------------------------------------------------------

@dataclass
class Joint:
    name: str
    parent: int | None          # 父关节下标，根为 None
    offset: tuple[float, float, float]
    channels: list[str] = field(default_factory=list)


@dataclass
class BvhFile:
    path: Path
    joints: list[Joint]
    nframes: int
    frame_time: float
    values: np.ndarray          # (T, 总通道数)，原始数值

    @property
    def fps(self) -> float:
        return round(1.0 / self.frame_time, 6)

    @property
    def n_channels(self) -> int:
        return sum(len(j.channels) for j in self.joints)

    def channel_slices(self) -> list[slice]:
        """每个关节在本帧行内的通道切片（按声明顺序累计）。"""
        out, cur = [], 0
        for j in self.joints:
            out.append(slice(cur, cur + len(j.channels)))
            cur += len(j.channels)
        return out


def _parse_block(tokens: list[list[str]], pos: int, name: str,
                 parent: int | None, joints: list[Joint]) -> int:
    """递归解析一个 { ... } 块；joints 按声明顺序追加，保证父在子前。"""
    idx = len(joints)
    joints.append(Joint(name=name, parent=parent, offset=(0.0, 0.0, 0.0)))
    if pos >= len(tokens) or tokens[pos] != ["{"]:
        got = tokens[pos] if pos < len(tokens) else "<EOF>"
        raise ValueError(f"第 {pos} 个 token 应为 '{{'，实际 {got}")
    pos += 1
    while pos < len(tokens):
        tok = tokens[pos]
        head = tok[0]
        if head == "OFFSET":
            joints[idx].offset = (float(tok[1]), float(tok[2]), float(tok[3]))
            pos += 1
        elif head == "CHANNELS":
            n = int(tok[1])
            joints[idx].channels = tok[2:2 + n]
            pos += 1
        elif head == "JOINT":
            pos = _parse_block(tokens, pos + 1, tok[1], idx, joints)
        elif head == "End" and len(tok) > 1 and tok[1] == "Site":
            # End Site 也是叶子骨骼，补一个 <父名>_end，便于统计骨骼数量
            pos = _parse_block(tokens, pos + 1, f"{name}_end", idx, joints)
        elif tok == ["}"]:
            return pos + 1
        else:
            pos += 1
    raise ValueError(f"关节 {name} 的块没有闭合（文件可能被截断）")


def parse_bvh(path: Path) -> BvhFile:
    """解析 BVH 文本 → 层级 + 帧率 + (T, C) 数值矩阵。"""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if ln.strip()]
    tokens = [ln.split() for ln in lines]
    hier = next(i for i, t in enumerate(tokens) if t[0] == "HIERARCHY")
    motion = next(i for i, t in enumerate(tokens) if t[0] == "MOTION")

    joints: list[Joint] = []
    root_name = tokens[hier + 1][1]
    _parse_block(tokens, hier + 2, root_name, None, joints)

    nframes = int(tokens[motion + 1][1])          # Frames: N
    frame_time = float(tokens[motion + 2][2])     # Frame Time: 0.0083333
    total = sum(len(j.channels) for j in joints)
    rows = tokens[motion + 3: motion + 3 + nframes]
    values = np.asarray([ln for ln in rows], dtype=np.float64)
    if values.shape != (nframes, total):
        raise ValueError(f"{path.name} 帧数据形状 {values.shape} ≠ 期望 {(nframes, total)}")
    return BvhFile(path=path, joints=joints, nframes=nframes,
                   frame_time=frame_time, values=values)


_AXIS = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _rot_mat(axis: str, deg: float) -> np.ndarray:
    """绕单轴旋转矩阵（列向量约定）。"""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def frames_to_dataframes(bvh: BvhFile) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """把逐帧通道值转成三个 DataFrame：

    channels_df：(T, C) 原始通道，列名 "<关节>.<通道>"
    world_df   ：(T, J*3) 前向运动学算出的世界坐标（单位同源文件）
    root_df    ：(T, 4) 根位置 + 时间戳，最常看的一张表
    """
    ch_cols, ch_data = [], []
    world = np.zeros((bvh.nframes, len(bvh.joints), 3), dtype=np.float64)
    slices = bvh.channel_slices()
    world_rot: list[np.ndarray | None] = [None] * len(bvh.joints)

    for ji, (joint, sl) in enumerate(zip(bvh.joints, slices)):
        block = bvh.values[:, sl]
        for k, ch in enumerate(joint.channels):
            ch_cols.append(f"{joint.name}.{ch}")
        ch_data.append(block)

        # --- 前向运动学：局部旋转按 CHANNELS 声明顺序左乘（内旋） ---
        local = np.tile(np.eye(3), (bvh.nframes, 1, 1))
        pos = np.zeros((bvh.nframes, 3))
        for k, ch in enumerate(joint.channels):
            col = block[:, k]
            if ch.endswith("position"):
                pos[:, "XYZ".index(ch[0])] = col
            elif ch.endswith("rotation"):
                mats = np.stack([_rot_mat(ch[0], v) for v in col])
                local = np.einsum("nij,njk->nik", local, mats)
        if joint.parent is None:
            world_rot[ji] = local
            world[:, ji] = pos
        else:
            p = joint.parent
            world_rot[ji] = np.einsum("nij,njk->nik", world_rot[p], local)
            offset = np.asarray(joint.offset)
            world[:, ji] = world[:, p] + np.einsum("nij,j->ni", world_rot[p], offset)

    channels_df = pd.DataFrame(np.concatenate(ch_data, axis=1), columns=ch_cols)
    channels_df.index.name = "frame"
    channels_df.insert(0, "time_s", np.arange(bvh.nframes) * bvh.frame_time)

    world_cols = [f"{j.name}.{a}" for j in bvh.joints for a in "xyz"]
    world_df = pd.DataFrame(world.reshape(bvh.nframes, -1), columns=world_cols)
    world_df.index.name = "frame"
    world_df.insert(0, "time_s", channels_df["time_s"])

    root = bvh.joints[0]
    root_cols = [f"{root.name}.{a}" for a in "xyz"]
    root_df = world_df[root_cols].copy()
    root_df.insert(0, "time_s", channels_df["time_s"])
    return channels_df, world_df, root_df


# ---------------------------------------------------------------------------
# 三、报告：命名 / 帧率 / 层级 / 数据结构
# ---------------------------------------------------------------------------

def print_hierarchy(bvh: BvhFile, max_joints: int = 120) -> None:
    print("\n骨骼树（缩进 = 层级深度，括号内为 OFFSET 与通道数）：")
    children: dict[int | None, list[int]] = {}
    for i, j in enumerate(bvh.joints):
        children.setdefault(j.parent, []).append(i)

    shown = 0

    def walk(i: int, depth: int) -> None:
        nonlocal shown
        if shown >= max_joints:
            return
        j = bvh.joints[i]
        ox, oy, oz = j.offset
        print(f"{'  ' * depth}{j.name}  offset=({ox:.4f}, {oy:.4f}, {oz:.4f})  ch={len(j.channels)}")
        shown += 1
        for c in children.get(i, []):
            walk(c, depth + 1)

    for r in children.get(None, []):
        walk(r, 0)


def report(bvh: BvhFile) -> None:
    sig = Counter(tuple(j.channels) for j in bvh.joints)  # 通道组合去重，看导出器习惯
    print("\n==================== BVH 概览 ====================")
    print(f"文件      : {bvh.path.name}")
    print(f"帧数      : {bvh.nframes}")
    print(f"Frame Time: {bvh.frame_time:.10f} s  →  fps = {bvh.fps:g}")
    print(f"时长      : {bvh.nframes * bvh.frame_time:.3f} s")
    print(f"关节数    : {len(bvh.joints)}（含 End Site）")
    print(f"通道总数  : {bvh.n_channels}（每帧 {bvh.values.shape[1]} 个数值）")
    print("通道组合  :")
    for channels, cnt in sig.most_common():
        print(f"    {cnt:3d} 个关节 × {list(channels)}")
    print(f"根关节    : {bvh.joints[0].name}，通道 {bvh.joints[0].channels}")

    # 单位是启发式判断：BVH 不声明单位。取骨长的 P90（避开手指短骨），
    # 厘米级人体大腿/小腿约 35~45，米级约 0.35~0.45。
    offsets = np.array([j.offset for j in bvh.joints if j.parent is not None])
    p90 = float(np.percentile(np.linalg.norm(offsets, axis=1), 90))
    unit_guess = "厘米（cm）" if p90 > 5 else "米（m）"
    print(f"骨长 P90  : {p90:.4f} → 推测单位 {unit_guess}")

    print("\n关节命名（按骨架声明顺序）：")
    names = [j.name for j in bvh.joints]
    for i in range(0, len(names), 6):
        print("    " + ", ".join(names[i:i + 6]))


def compare_with_lafan1(local_lafan1: Path | None, seed: BvhFile | None) -> None:
    """并排打印 SOMA 与 LAFAN1 的命名 / 通道差异。"""
    if local_lafan1 is None or not local_lafan1.is_file():
        print("\n[提示] 未找到本地 LAFAN1 样本，跳过命名对比。")
        return
    lafan = parse_bvh(local_lafan1)
    print("\n==================== 与 LAFAN1 对比 ====================")
    print(f"LAFAN1 样本: {local_lafan1.name}")
    print(f"    fps={lafan.fps:g}  关节数={len(lafan.joints)}  通道总数={lafan.n_channels}")
    for channels, cnt in Counter(tuple(j.channels) for j in lafan.joints).most_common():
        print(f"    {cnt:3d} 个关节 × {list(channels)}")
    if seed is None:
        return
    if seed.path.resolve() == local_lafan1.resolve():
        print("（当前解析的就是 LAFAN1 样本，跳过自我对比；设置 HF_TOKEN 后重跑即可看到 SOMA 差异）")
        return
    lafan_names = {j.name.removesuffix("_end") for j in lafan.joints}
    seed_names = {j.name.removesuffix("_end") for j in seed.joints}
    print(f"SOMA 独有({len(seed_names - lafan_names)}): {sorted(seed_names - lafan_names)}")
    print(f"LAFAN1 独有({len(lafan_names - seed_names)}): {sorted(lafan_names - seed_names)}")
    print(f"同名({len(seed_names & lafan_names)}): {sorted(seed_names & lafan_names)}")


def print_dataframes(bvh: BvhFile) -> None:
    channels_df, world_df, root_df = frames_to_dataframes(bvh)
    print("\n==================== DataFrame：原始通道 ====================")
    print(f"shape = {channels_df.shape}   columns = {channels_df.shape[1]}")
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(channels_df.iloc[:5, :10])

    print("\n==================== DataFrame：根轨迹（世界坐标） ====================")
    with pd.option_context("display.width", 200, "display.max_columns", 8):
        print(root_df.head(8))

    print("\n==================== DataFrame：全部关节世界坐标 ====================")
    print(f"shape = {world_df.shape}")
    with pd.option_context("display.width", 200, "display.max_columns", 7):
        print(world_df.iloc[:4, :6])


def save_parquet(bvh: BvhFile, out_dir: Path) -> None:
    """把完整数据落盘，方便后续 pandas 探索（列太多不适合全部打印）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    channels_df, world_df, root_df = frames_to_dataframes(bvh)
    base = bvh.path.stem
    channels_df.to_parquet(out_dir / f"{base}__channels.parquet")
    world_df.to_parquet(out_dir / f"{base}__world.parquet")
    root_df.to_parquet(out_dir / f"{base}__root.parquet")
    print(f"[保存] {out_dir}/{base}__*.parquet")


# ---------------------------------------------------------------------------
# 四、入口
# ---------------------------------------------------------------------------

def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BONES-SEED BVH 样本级探查（只下 50MB）")
    parser.add_argument("--out", default="data/external/seed_sample", help="样本落地目录")
    parser.add_argument("--bvh", default=None, help="直接解析指定 BVH，跳过下载")
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE, help="大包名称")
    parser.add_argument("--max-mb", type=int, default=DEFAULT_MAX_MB, help="大包最大下载 MB")
    parser.add_argument("--n-motions", type=int, default=2, help="最多取几个动作 BVH")
    parser.add_argument("--local-only", action="store_true", help="完全不联网，仅做本地解析")
    parser.add_argument("--lafan1", default="data/external/lafan1_resolved/extracted/bvh/walk1_subject1.bvh",
                        help="本地 LAFAN1 参照文件（仅用于命名对比）")
    parser.add_argument("--no-save", action="store_true", help="不落盘 parquet")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_dir = Path(args.out)
    lafan1 = Path(args.lafan1)

    if args.bvh:
        target = Path(args.bvh)
    else:
        targets: list[Path] = []
        if not args.local_only:
            require_token()
            download_small(out_dir)
            targets = fetch_motion_samples(out_dir, args.archive, args.max_mb, args.n_motions)
        if not targets:
            # 兜底：解析数据集自带的基础骨架定义（1 帧，主要看命名与层级）
            skeleton = out_dir / "soma_shapes" / "soma_base_rig" / "soma_base_skel_minimal.bvh"
            if skeleton.is_file():
                targets = [skeleton]
            else:
                raise SystemExit(
                    "没有可用 BVH。请设置 HF_TOKEN 后重跑，或手动用 --bvh 指定文件。"
                )
        target = targets[0]

    bvh = parse_bvh(target)
    report(bvh)
    print_hierarchy(bvh)
    compare_with_lafan1(lafan1, bvh)
    print_dataframes(bvh)
    if not args.no_save:
        save_parquet(bvh, out_dir)
    print("\n[完成] 若要看全量列，请用 pandas 读取上面的 parquet。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
