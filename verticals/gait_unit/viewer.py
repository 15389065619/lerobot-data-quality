# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""质检结果回放：把 clip + 报告区间推给 Rerun 查看器（可选依赖）。

用法：
    python -m verticals.gait_unit.viewer \
        --clip data/lafan1/extracted/bvh/walk1_subject1.bvh \
        --report reports/gait/lafan1_bvh_report.json \
        --scale 0.01 [--save out.rrd]

设计边界：
  - 只读：不重新跑规则、不改报告，只把已有证据可视化；
  - Rerun 是可选依赖：未安装时返回 EXIT_NO_RERUN，核心质检链路不受影响；
  - 骨架画线框、marker 画点；SOMA 蒙皮与网格碰撞不在本模块范围；
  - 报告里的 rule_intervals 逐帧展开成 0/1 标量，在 Rerun 时间轴上是色带。

三种输入按表头/BVH 文本自动识别，与 report.py 的分类口径一致。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from verticals.gait_unit.adapters import (
    load_fzmotion_points,
    load_motiondecode_csv,
    parse_bvh,
)
from verticals.gait_unit.ir import GaitClip
from verticals.gait_unit.kinematics import fk_motion_clip, load_skeleton

LOG = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_URDF = REPO / "data/external/g1_description/g1_29dof.urdf"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NO_RERUN = 3

# 骨架配色（仅用于 3D 视图，不参与 UI 主题）
_SKELETON_RGB = (200, 200, 205)


def classify_clip(path: str | Path) -> str:
    """按内容识别输入类型：bvh / motiondecode / points；无法识别返回 unknown。

    先看扩展名，再看首行表头——不猜、不按目录名推断。
    """
    path = Path(path)
    if path.suffix.lower() == ".bvh":
        return "bvh"
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            header = fh.readline()
    except OSError:
        return "unknown"
    if "root_pos_x(m)" in header:
        return "motiondecode"
    if "marker_id" in header:
        return "points"
    return "unknown"


def load_clip_for_viewer(path: str | Path, *, scale: float = 1.0,
                         up_axis: str = "y",
                         urdf: Path | None = None) -> tuple[GaitClip, str]:
    """加载任意支持的 clip → GaitClip；motiondecode 需要 URDF 做 FK。"""
    path = Path(path)
    kind = classify_clip(path)
    if kind == "bvh":
        return parse_bvh(path, scale=scale, up_axis=up_axis), kind
    if kind == "points":
        return load_fzmotion_points(path), kind
    if kind == "motiondecode":
        urdf_path = Path(urdf) if urdf is not None else DEFAULT_URDF
        if not urdf_path.is_file():
            raise FileNotFoundError(f"motiondecode 需要 URDF 做 FK，未找到: {urdf_path}")
        return fk_motion_clip(load_motiondecode_csv(path),
                              load_skeleton(urdf_path)), kind
    raise ValueError(f"无法识别的 clip 类型: {path}")


def select_episode(report: dict, clip_path: str | Path) -> dict | None:
    """在报告里找与 clip 对应的 episode：先按文件名，再退回第一个有区间的。"""
    episodes = report.get("episodes") or []
    name = Path(clip_path).name
    for episode in episodes:
        file = episode.get("file")
        if file and Path(str(file)).name == name:
            return episode
    for episode in episodes:
        if episode.get("rule_intervals"):
            return episode
    return episodes[0] if episodes else None


def scalar_track(intervals: list, n_frames: int) -> np.ndarray:
    """区间 → 逐帧 0/1 标量；越界部分按帧数裁剪，不做静默扩帧。"""
    track = np.zeros(int(n_frames), dtype=np.int64)
    for item in intervals or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        start, end = int(item[0]), int(item[1])
        start, end = max(0, start), min(int(n_frames), end)
        if end > start:
            track[start:end] = 1
    return track


def _load_rerun():
    """延迟导入：没装 rerun 时给出明确安装提示，而不是在模块导入期炸掉。"""
    try:
        import rerun as rr
    except ImportError as exc:                      # pragma: no cover - 依赖环境
        raise ImportError("未安装 rerun：pip install rerun-sdk") from exc
    return rr


def _set_frame(rr, frame: int) -> None:
    """跨版本帧轴设置：新 API 优先，旧 API 兜底。"""
    setter = getattr(rr, "set_time", None)
    if callable(setter):
        try:
            setter("frame", sequence=frame)
            return
        except TypeError:
            pass
    rr.set_time_sequence("frame", frame)


def _log_static(rr, entity: str, payload) -> None:
    """静态实体：兼容 static/new 与旧版 timeless 参数。"""
    try:
        rr.log(entity, payload, static=True)
    except TypeError:                                # pragma: no cover - 旧版本
        rr.log(entity, payload, timeless=True)


def _scalar_payload(rr, value: int):
    """跨版本标量：新版 SDK 只有批量 Scalars，旧版才有单帧 Scalar。"""
    scalar = getattr(rr, "Scalar", None)
    if scalar is not None:
        return scalar(value)
    return rr.Scalars([value])


def _bone_pairs(parents) -> list[tuple[int, int]]:
    """父→子关节对；根关节（parent < 0）不产生骨段。"""
    if parents is None:
        return []
    return [(int(parent), child) for child, parent in enumerate(parents)
            if parent is not None and int(parent) >= 0]


def _bone_segments(points: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """(J,3) + 关节对 → (E,2,3) 骨段数组；空骨架返回 (0,2,3)。"""
    if not pairs:
        return np.zeros((0, 2, 3))
    return np.stack([points[[parent, child], :] for parent, child in pairs])


def _send_blueprint(rr) -> None:
    """尝试给查看器一个 3D + 时间序列的初始布局；跨版本失败不影响数据。"""
    try:
        rrb = rr.blueprint
        blueprint = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="world", name="skeleton"),
                rrb.TimeSeriesView(origin="rules", name="rules"),
            ),
            collapse_panels=True,
        )
        rr.send_blueprint(blueprint)
    except Exception:                                # noqa: BLE001 - 蓝图 API 不稳定
        LOG.debug("Rerun 蓝图 API 不可用，使用默认布局")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="质检结果 Rerun 回放")
    ap.add_argument("--clip", required=True, help="BVH / MotionDecode CSV / marker CSV")
    ap.add_argument("--report", default=None, help="质检报告 JSON（缺省只回放骨架）")
    ap.add_argument("--urdf", default=str(DEFAULT_URDF),
                    help="motiondecode 做 FK 用的 URDF")
    ap.add_argument("--scale", type=float, default=1.0, help="BVH 位置缩放")
    ap.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    ap.add_argument("--save", default=None, help="保存 .rrd；缺省弹窗查看")
    args = ap.parse_args(argv)

    try:
        rr = _load_rerun()
    except ImportError as exc:
        print(f"错误: {exc}")
        return EXIT_NO_RERUN

    try:
        clip, kind = load_clip_for_viewer(
            args.clip, scale=args.scale, up_axis=args.up_axis,
            urdf=Path(args.urdf) if args.urdf else None)
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误: {exc}")
        return EXIT_USAGE

    episode = None
    if args.report:
        report_path = Path(args.report)
        if not report_path.is_file():
            print(f"错误: 报告不存在: {report_path}")
            return EXIT_USAGE
        episode = select_episode(
            json.loads(report_path.read_text(encoding="utf-8")), args.clip)

    rr.init("gait_unit", spawn=args.save is None)
    if args.save:
        rr.save(str(args.save))

    _log_static(rr, "world/axes", rr.Arrows3D(
        origins=np.zeros((3, 3)),
        vectors=np.eye(3) * 0.3,
        colors=np.array([[232, 70, 58], [15, 220, 120], [128, 193, 255]]),
    ))

    tracks: dict[str, np.ndarray] = {}
    if episode:
        for rule, info in (episode.get("rule_intervals") or {}).items():
            tracks[rule] = scalar_track(info.get("intervals", []), clip.n_frames)

    parents = clip.parents
    pairs = _bone_pairs(parents)
    for frame in range(clip.n_frames):
        _set_frame(rr, frame)
        points = clip.positions[frame]
        finite = np.isfinite(points).all(axis=1)
        if finite.any():
            rr.log("world/skeleton", rr.Points3D(
                points[finite], colors=np.array(_SKELETON_RGB), radii=0.008))
        if pairs:
            segments = _bone_segments(points, pairs)
            valid = np.isfinite(segments).all(axis=(1, 2))
            if valid.any():
                rr.log("world/bones", rr.LineStrips3D(
                    segments[valid], colors=np.array(_SKELETON_RGB)))
        for rule, track in tracks.items():
            rr.log(f"rules/{rule}", _scalar_payload(rr, int(track[frame])))

    _send_blueprint(rr)
    LOG.info("回放 %s：%d 帧 × %d 关节，规则 %d 条",
             Path(args.clip).name, clip.n_frames, clip.n_joints, len(tracks))
    if args.save:
        print(f"已保存: {args.save}")
    return EXIT_OK


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())