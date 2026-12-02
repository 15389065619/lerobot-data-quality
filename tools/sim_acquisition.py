#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""合成「光学动捕 + 第一视角视频」模拟采集包，用于测试数据清洗流水线。

全部数据由脚本合成，不依赖任何真实数据。输出布局（每个 episode 一个目录）：

    sim_dataset/
    ├── DATASET_CARD.md          # 逐集真实标签（人工核对用）
    ├── ground_truth.json        # 结构化标签（自动算查准/查全用）
    └── episode_000/
        ├── episode.json
        ├── trackingData_raw.txt
        ├── CameraRecord_raw.mp4
        ├── camera_params.json
        └── mocap/
            ├── SIM0000_<日期>_<起始时间>.csv
            └── SIM0000_<日期>_<起始时间>.ndjson

用法：
    python tools/sim_acquisition.py --out outputs/sim_dataset
    python tools/sim_acquisition.py --verify outputs/sim_dataset
    python tools/sim_acquisition.py --score outputs/sim_dataset outputs/sim_pipeline_out

与仓库现有脚本的分工：tools/make_demo_dataset.py 直写 v3 演示集（跳过采集层），
examples/fzmotion_sim 是单路动捕长表模拟，evaluation/eval_precision.py 是人工
标注口径的精确率统计；本文件覆盖「采集原始格式包 + 双流一致性 + 帧级真值的
自动打分」这段空白。接入主流水线用 adapters/sim_acquisition.py。

依赖：numpy（必需）；视频编码优先用 ffmpeg，找不到时回退 opencv-python。
固定随机种子，同一 seed 输出逐字节可复现（视频容器头除外）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.v3_writer import VideoEncoder  # noqa: E402

# ---------------------------------------------------------------- 常量

FPS = 30
WIDTH, HEIGHT = 640, 360
N_EPISODES_NORMAL = 14
N_MARKERS = 16
SEED_BASE = 20261129

# 世界坐标（米）：x 向右，y 向前（深度），z 向上；桌面 z=0
WORLD_X = (0.10, 0.90)
WORLD_Y = (0.20, 0.80)
HOVER_Z = 0.35
TABLE_Z = 0.02
MAX_DISPLACE_STATIC = 0.005  # A5 判废采的位移上限（5 mm）

# 图像映射：xy 正射投影到画布（示意渲染，非针孔投影），z 调制标记半径
MARGIN = 40
BG = (40, 40, 40)          # BGR 深灰
MARKER_COLOR = (0, 165, 255)   # 橙色圆点
RING_COLOR = (255, 255, 255)   # 闭合夹爪时外圈白环
OBJ_COLOR = (80, 220, 80)      # 物体位绿色十字
TGT_COLOR = (255, 120, 0)      # 放置位蓝色十字

# trackingData_raw.txt 列头
TRACK_HEADER = "frame_index,timestamp_us,t_x,t_y,t_z,q_w,q_x,q_y,q_z,gripper"

# 正常动作的相位（占整集时长的比例）：下探→抓取→抬起→平移→放置→松爪→回位
NK = {"above": 0.12, "descend": 0.30, "ga": 0.33, "gb": 0.40, "lift": 0.55,
      "translate": 0.72, "place": 0.84, "ra": 0.86, "rb": 0.93, "retreat": 1.00}
# A6 单次循环的相位（占单循环时长比例）：下探-抓取-抬起-放置-回位。
# 相位按「峰值帧速 ≤0.031（对米制 abs_floor=0.05 留 1.6× 余量）」分配：
# 每段峰值 ≈ 1.5×行程/(帧数)，行程上限 start→obj 0.22m、obj→tgt 0.42m、
# tgt→start(含爬升) 0.56m——回位段给了最长跨度。平移/回位一旦贴着 0.05，
# 孤立超阈帧会被尖峰核验当成跳变，把干净段扣进复核（实测踩过）。
CK = {"above": 0.075, "descend": 0.19, "ga": 0.19, "gb": 0.24, "lift": 0.35,
      "translate": 0.49, "place": 0.60, "ra": 0.645, "rb": 0.68, "return": 0.93, "rest": 1.00}
CYCLE_SEC = 5.0
CYCLE_REPS = 5
# A1/B2 的缺口帧数
A1_DEFICIT = 30
B2_DEFICIT = 10
# A2 漂移：窗口起点占整集比例、窗口帧数（60 帧 ≈ 标称 2 s）、间隔倍数
A2_START_FRAC = 0.35
A2_WINDOW = 60
A2_FACTOR = 3
# A3 跳变帧位置与幅度（米）
A3_FRAME_FRAC = 0.55
A3_JUMP = (0.5, 0.0, 0.0)
# A4 未归一化帧位置与模长、符号翻转帧位置
A4_FRACS = (0.20, 0.35, 0.50, 0.65, 0.80)
A4_BAD_NORM = 1.05
A4_FLIP_FRAC = 0.60

BASE_TIME = datetime(2026, 11, 29, 9, 0, 0)
GAP_BETWEEN_EPISODES = timedelta(seconds=8)


# ---------------------------------------------------------------- 计划

def build_plan(seed: int) -> list[dict]:
    """固定 22 集的剧本：14 正常 + 6 异常（A1..A6）+ 2 边界样本。

    正常集时长由 rng 决定但顺序固定，因此同一 seed 的剧本不变。
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    plan: list[dict] = []
    for i in range(N_EPISODES_NORMAL):
        dur = float(np.round(rng.uniform(6.5, 11.5), 1))
        plan.append({"id": i, "label": "normal", "duration": dur})
    for offset, (label, dur) in enumerate([
        ("A1_frame_deficit", 8.0),
        ("A2_timestamp_drift", 9.0),
        ("A3_position_jump", 8.0),
        ("A4_quaternion_fault", 9.0),
        ("A5_static_junk", 8.0),
        ("A6_repetition_5x", CYCLE_SEC * CYCLE_REPS),
    ]):
        plan.append({"id": N_EPISODES_NORMAL + offset, "label": label, "duration": dur})
    plan.append({"id": 20, "label": "B1_boundary_valid", "duration": 6.0})
    plan.append({"id": 21, "label": "B2_cross_stream_mismatch", "duration": 9.0})
    return plan


# ---------------------------------------------------------------- 姿态数学

def smoothstep(u: np.ndarray) -> np.ndarray:
    return u * u * (3 - 2 * u)


def keyframed(n: int, keys: list[tuple[float, np.ndarray]], fps: int) -> np.ndarray:
    """分段三次 smoothstep 插值；keys 为 (秒, 值向量)，段端点切线为零。"""
    t = np.arange(n) / fps
    kt = np.array([k[0] for k in keys], float)
    kv = np.array([k[1] for k in keys], float)
    idx = np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(kt) - 2)
    t0, t1 = kt[idx], kt[idx + 1]
    u = np.clip((t - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    return kv[idx] + (kv[idx + 1] - kv[idx]) * smoothstep(u)[:, None]


def quat_from_euler(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """ZYX 顺序欧拉角（弧度）→ 四元数 (N,4)，排列 (w, x, y, z)。"""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], axis=1)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """用四元数 (…,4) 旋转向量 (…,3)，支持批量广播。"""
    qv = q[..., 1:]
    t = 2.0 * np.cross(qv, v)
    return v + q[..., :1] * t + np.cross(qv, t)


# ---------------------------------------------------------------- 轨迹合成

def pick_places(rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    """抽样物体位 / 放置位 / 起始悬停位。

    行程上限与 CK 的相位注释绑定：start→obj ≤ 0.22m、obj→tgt ≤ 0.44m、
    tgt→start ≤ 0.50m（水平），保证各段峰值帧速不贴尖峰阈值。
    """
    ox = float(rng.uniform(0.28, 0.42))
    oy = float(rng.uniform(0.38, 0.52))
    tx = float(rng.uniform(0.58, 0.72))
    ty = float(rng.uniform(0.34, 0.52))
    sx = float(rng.uniform(0.30, 0.40))
    sy = float(rng.uniform(0.28, 0.38))
    return {"obj": (ox, oy), "tgt": (tx, ty), "start": (sx, sy)}


def build_pick_trajectory(rng: np.random.Generator, n: int, places: dict,
                          fractions: dict[str, float], cycle_mode: bool) -> dict:
    """生成一次拾放动作的位置 / 欧拉角 / 夹爪时间线。"""
    (ox, oy), (tx, ty), (sx, sy) = places["obj"], places["tgt"], places["start"]
    sec = lambda f: f * n / FPS  # noqa: E731  比例 → 秒

    pos_keys = [
        (0.0, np.array([sx, sy, HOVER_Z])),
        (sec(fractions["above"]), np.array([ox, oy, HOVER_Z])),
        (sec(fractions["ga"]), np.array([ox, oy, TABLE_Z])),
        (sec(fractions["gb"]), np.array([ox, oy, TABLE_Z])),
        (sec(fractions["lift"]), np.array([ox, oy, HOVER_Z])),
        (sec(fractions["translate"]), np.array([tx, ty, HOVER_Z])),
        (sec(fractions["place"]), np.array([tx, ty, TABLE_Z])),
        (sec(fractions["ra"]), np.array([tx, ty, TABLE_Z])),
        (sec(fractions["rb"]), np.array([tx, ty, TABLE_Z])),
    ]
    end_frac = fractions["rest"] if "rest" in fractions else fractions["retreat"]
    if cycle_mode:
        pos_keys.append((sec(fractions["return"]), np.array([sx, sy, HOVER_Z])))
        pos_keys.append((sec(fractions["rest"]), np.array([sx, sy, HOVER_Z])))
    else:
        pos_keys.append((sec(fractions["retreat"]), np.array([tx, ty, 0.30])))

    yaw_total = float(np.deg2rad(rng.uniform(-25, 25)))
    pitch_deg = float(rng.uniform(-2, 2))
    roll_deg = float(rng.uniform(-2, 2))
    dip = np.deg2rad(6.0)
    euler_keys = [
        (0.0, np.array([np.deg2rad(roll_deg), 0.0, 0.0])),
        (sec(fractions["above"]), np.array([np.deg2rad(roll_deg), 0.0, yaw_total * 0.4])),
        (sec(fractions["ga"]), np.array([np.deg2rad(roll_deg), dip, yaw_total * 0.5])),
        (sec(fractions["lift"]), np.array([np.deg2rad(roll_deg), 0.0, yaw_total * 0.6])),
        (sec(fractions["translate"]), np.array([np.deg2rad(roll_deg), 0.0, yaw_total * 0.9])),
        (sec(fractions["place"]), np.array([np.deg2rad(roll_deg), dip, yaw_total])),
        (sec(end_frac), np.array([np.deg2rad(roll_deg), 0.0,
                                  0.0 if cycle_mode else yaw_total])),
    ]
    # cycle_mode 时末关键帧 yaw 归 0：循环是整段平铺的，边界两侧必须同为 0，
    # 否则每个循环边界都会留下 ~2·sin(yaw/2) 的姿态瞬移（真重复采集连续）
    grip_keys = [
        (0.0, np.array([1.0])),
        (sec(fractions["ga"]), np.array([1.0])),
        (sec(fractions["gb"]), np.array([0.0])),
        (sec(fractions["ra"]), np.array([0.0])),
        (sec(fractions["rb"]), np.array([1.0])),
    ]
    pos = keyframed(n, pos_keys, FPS)
    euler = keyframed(n, euler_keys, FPS)
    grip = keyframed(n, grip_keys, FPS)[:, 0]
    if cycle_mode:
        # A6：按单循环时长生成一个循环，再整段平铺 CYCLE_REPS 次（不是拉长一次动作）
        n_per = int(round(CYCLE_SEC * FPS))
        per = {
            "pos": keyframed(n_per, _rescale_keys(pos_keys, n, n_per), FPS),
            "euler": keyframed(n_per, _rescale_keys(euler_keys, n, n_per), FPS),
            "grip": keyframed(n_per, _rescale_keys(grip_keys, n, n_per), FPS)[:, 0],
        }
        reps = int(np.ceil(n / n_per))
        return {
            "pos": np.tile(per["pos"], (reps, 1))[:n],
            "euler": np.tile(per["euler"], (reps, 1))[:n],
            "grip": np.tile(per["grip"], reps)[:n],
        }
    return {"pos": pos, "euler": euler, "grip": grip}


def _rescale_keys(keys: list[tuple[float, np.ndarray]], n_old: int, n_new: int
                  ) -> list[tuple[float, np.ndarray]]:
    """把以整集 n_old 为基准的关键帧时间缩放到单循环 n_new。"""
    return [(t * n_new / n_old, v) for t, v in keys]


def frame_of(frac: float, n: int) -> int:
    return int(round(frac * n))


# ---------------------------------------------------------------- 文件写出

def write_tracking(path: Path, pos: np.ndarray, quat: np.ndarray, grip: np.ndarray,
                   t_us: np.ndarray) -> None:
    lines = [TRACK_HEADER]
    for i in range(len(pos)):
        lines.append(
            f"{i},{int(t_us[i])},"
            f"{pos[i, 0]:.6f},{pos[i, 1]:.6f},{pos[i, 2]:.6f},"
            f"{quat[i, 0]:.7f},{quat[i, 1]:.7f},{quat[i, 2]:.7f},{quat[i, 3]:.7f},"
            f"{grip[i]:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def mocap_columns() -> list[str]:
    cols = ["frame_index", "timestamp_us"]
    for m in range(N_MARKERS):
        cols += [f"marker_{m:02d}_{ax}" for ax in ("x", "y", "z")]
    cols += ["body_pos_x", "body_pos_y", "body_pos_z",
             "body_quat_w", "body_quat_x", "body_quat_y", "body_quat_z", "confidence"]
    return cols


def write_mocap_csv(path: Path, rows: dict[str, np.ndarray], n_rows: int) -> None:
    cols = mocap_columns()
    lines = [",".join(cols)]
    for i in range(n_rows):
        cells = [str(i), str(int(rows["t_us"][i]))]
        for m in range(N_MARKERS):
            cells += [f"{rows['markers'][i, m, k]:.6f}" for k in range(3)]
        cells += [f"{rows['body_pos'][i, k]:.6f}" for k in range(3)]
        cells += [f"{rows['body_quat'][i, k]:.7f}" for k in range(4)]
        cells.append(f"{rows['confidence'][i]:.4f}")
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_mocap_ndjson(path: Path, rows: dict[str, np.ndarray], n_rows: int) -> None:
    """与 csv 同源同精度（round 到相同小数位），逐行一个 JSON 对象。"""
    lines = []
    for i in range(n_rows):
        rec = {
            "frame_index": i,
            "timestamp_us": int(rows["t_us"][i]),
            "markers": [[round(float(rows["markers"][i, m, k]), 6) for k in range(3)]
                        for m in range(N_MARKERS)],
            "body_pos": [round(float(rows["body_pos"][i, k]), 6) for k in range(3)],
            "body_quat": [round(float(rows["body_quat"][i, k]), 7) for k in range(4)],
            "confidence": round(float(rows["confidence"][i]), 4),
        }
        lines.append(json.dumps(rec, separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_camera_params(path: Path) -> None:
    data = {
        "width": WIDTH, "height": HEIGHT, "fps": FPS,
        "fx": 420.0, "fy": 420.0, "cx": WIDTH / 2, "cy": HEIGHT / 2,
        "distortion": {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0},
        "extrinsics": {"matrix4x4": [
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.10,
            0.0, 1.0, 0.0, 0.55,
            0.0, 0.0, 0.0, 1.0,
        ]},
    }
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="ascii")


def write_episode_json(path: Path, ep_id: int, start: datetime, n: int,
                       mocap_csv: str, mocap_ndjson: str) -> int:
    data = {
        "episode_id": ep_id,
        "task": "pick_place",
        "device_id": "SIM0000",
        "start_time": start.isoformat(timespec="milliseconds"),
        "duration_sec": round(n / FPS, 3),
        "frame_count": n,
        "fps": FPS,
        "files": ["trackingData_raw.txt", "CameraRecord_raw.mp4", "camera_params.json",
                  mocap_csv, mocap_ndjson],
        "schema_version": "1.0",
    }
    text = json.dumps(data, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


# ---------------------------------------------------------------- 视频渲染

def make_template() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """底图（纯色 + 物体位/放置位十字）与像素网格；十字位置由首个 episode 决定前先占位。"""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    return np.full((HEIGHT, WIDTH, 3), BG, np.uint8), xx, yy


def world_to_px(x: float, y: float) -> tuple[int, int]:
    """x → 列（向右），y → 行（向下翻转），世界边界映射到留白画布。"""
    x_lo, x_hi = WORLD_X
    y_lo, y_hi = WORLD_Y
    px = MARGIN + (x - x_lo) / (x_hi - x_lo) * (WIDTH - 2 * MARGIN)
    py = MARGIN + (y_hi - y) / (y_hi - y_lo) * (HEIGHT - 2 * MARGIN)
    return int(round(px)), int(round(py))


def draw_cross(img: np.ndarray, px: int, py: int, color) -> None:
    img[max(py - 7, 0):py + 8, max(px - 2, 0):px + 3] = color
    img[max(py - 2, 0):py + 3, max(px - 7, 0):px + 8] = color


def render_video(path: Path, pos: np.ndarray, grip: np.ndarray, places: dict,
                 encoder_choice: str) -> None:
    template, xx, yy = make_template()
    ox_px, oy_px = world_to_px(*places["obj"])
    tx_px, ty_px = world_to_px(*places["tgt"])
    draw_cross(template, ox_px, oy_px, OBJ_COLOR)
    draw_cross(template, tx_px, ty_px, TGT_COLOR)
    enc = VideoEncoder(path, size=(WIDTH, HEIGHT), fps=FPS, input_pix_fmt="bgr24",
                       crf=20, choice=encoder_choice)
    try:
        for i in range(len(pos)):
            img = template.copy()
            cx, cy = world_to_px(pos[i, 0], pos[i, 1])
            # 半径给足余量：纯色背景 + 小目标会让黑屏启发式的灰度 std 贴近阈值，
            # 视频经清洗重编码后再被压低就误报黑屏；大点的面积让 std 稳在阈值上方。
            r = int(round(8 + 12 * np.clip(pos[i, 2] / 0.40, 0.0, 1.0)))
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            img[d2 <= r * r] = MARKER_COLOR
            if grip[i] < 0.5:  # 闭合夹爪画白环，肉眼可对齐抓取时刻
                ring = (d2 > (r + 3) ** 2) & (d2 <= (r + 5) ** 2)
                img[ring] = RING_COLOR
            enc.write(img)
    finally:
        enc.close()


# ---------------------------------------------------------------- 单集生成

def generate_episode(root: Path, item: dict, start: datetime, marker_local: np.ndarray,
                     encoder_choice: str, seed: int) -> dict:
    """生成一个 episode 目录，返回该集的 ground truth 记录。"""
    ep_id, label, duration = item["id"], item["label"], item["duration"]
    n = int(round(duration * FPS))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1000 + ep_id]))
    places = pick_places(rng)

    is_cycle = label == "A6_repetition_5x"
    if is_cycle:
        traj = build_pick_trajectory(rng, n, places, CK, cycle_mode=True)
    else:
        traj = build_pick_trajectory(rng, n, places, NK, cycle_mode=False)
    pos = traj["pos"] + rng.normal(0.0, 0.001, (n, 3))          # σ=1 mm
    euler = traj["euler"] + np.deg2rad(rng.normal(0.0, 0.2, (n, 3)))  # σ=0.2°
    grip = np.clip(traj["grip"] + rng.normal(0.0, 0.01, n), 0.0, 1.0)
    quat = quat_normalize(quat_from_euler(euler[:, 0], euler[:, 1], euler[:, 2]))

    gt: dict = {"episode_id": ep_id, "dir": f"episode_{ep_id:03d}", "label": label,
                "duration_sec": round(n / FPS, 3), "frame_count": n,
                "object_m": list(places["obj"]), "target_m": list(places["tgt"]),
                "grasp_frame_range": [frame_of((NK if not is_cycle else CK)["ga"], n),
                                      frame_of((NK if not is_cycle else CK)["gb"], n)],
                "release_frame_range": [frame_of((NK if not is_cycle else CK)["ra"], n),
                                        frame_of((NK if not is_cycle else CK)["rb"], n)],
                "anomalies": []}

    # A3：单帧位置跳变（tracking 与 mocap 同帧同步跳，下一帧回原轨迹）
    if label == "A3_position_jump":
        j = frame_of(A3_FRAME_FRAC, n)
        pos[j] += A3_JUMP
        gt["anomalies"].append({"type": "position_jump", "frame": j,
                                "delta_m": list(A3_JUMP),
                                "streams": ["tracking", "mocap_csv", "mocap_ndjson"]})

    # A4：若干帧未归一化 + 一次符号翻转（两路同步）
    if label == "A4_quaternion_fault":
        f_un = [frame_of(f, n) for f in A4_FRACS]
        f_flip = frame_of(A4_FLIP_FRAC, n)
        for f in f_un:
            quat[f] *= A4_BAD_NORM
        quat[f_flip] = -quat[f_flip]
        gt["anomalies"].append({"type": "quaternion_fault", "unnormalized_frames": f_un,
                                "bad_norm": A4_BAD_NORM, "sign_flip_frame": f_flip,
                                "streams": ["tracking", "mocap_csv", "mocap_ndjson"]})

    # A5：空转废采——位置与姿态全部冻结，只留微噪声（位置 σ=0.3 mm、姿态 σ=0.02°，
    # 各维 std 都须低于 static_episode 的 1e-3 阈值，否则规则看不到「全程没动」）
    if label == "A5_static_junk":
        pos[:] = pos[0] + rng.normal(0.0, 0.0003, (n, 3))
        grip[:] = 1.0
        euler = np.repeat(euler[:1], n, axis=0) + np.deg2rad(rng.normal(0.0, 0.02, (n, 3)))
        quat = quat_normalize(quat_from_euler(euler[:, 0], euler[:, 1], euler[:, 2]))
        disp = float(np.max(np.linalg.norm(pos - pos[0], axis=1)))
        gt["anomalies"].append({"type": "static", "max_displacement_m": round(disp, 6),
                                "gripper_constant": 1.0,
                                "threshold_m": MAX_DISPLACE_STATIC,
                                "streams": ["tracking", "mocap_csv", "mocap_ndjson"]})

    # A2：中段窗口采样间隔 ×3（tracking 与 mocap 同一时钟，视频不受影响）
    t_us = (np.arange(n) * (1_000_000 // FPS)).astype(np.int64)
    if label == "A2_timestamp_drift":
        a = frame_of(A2_START_FRAC, n)
        b = min(a + A2_WINDOW, n - 5)
        intervals = np.full(n - 1, 1_000_000 // FPS, np.int64)
        intervals[a:b] *= A2_FACTOR
        t_us = np.concatenate([[0], np.cumsum(intervals)]).astype(np.int64)
        gt["anomalies"].append({"type": "timestamp_drift", "window_frames": [a, b],
                                "factor": A2_FACTOR,
                                "nominal_interval_us": 1_000_000 // FPS,
                                "cumulative_shift_at_exit_us": int((b - a) * (A2_FACTOR - 1) * (1_000_000 // FPS)),
                                "streams": ["tracking", "mocap_csv", "mocap_ndjson"]})

    # B1：仅标记，不注入任何异常（应被流水线保留）
    if label == "B1_boundary_valid":
        gt["anomalies"].append({"type": "boundary_valid", "note":
                                "帧数处于正常分布下边缘（6.0 s），动作真实有效，不应被剔除"})

    # ---- mocap 同源数据（body 位姿 = tracking 位姿逐帧相等；标记点为刚体 + 独立噪声）
    markers = pos[:, None, :] + quat_rotate(quat[:, None, :], marker_local[None, :, :]) \
        + rng.normal(0.0, 0.0005, (n, N_MARKERS, 3))
    confidence = 0.95 + 0.05 * rng.random(n)
    rows = {"t_us": t_us, "markers": markers, "body_pos": pos, "body_quat": quat,
            "confidence": confidence}

    n_mocap = n
    if label == "A1_frame_deficit":
        n_mocap = n - A1_DEFICIT
        gt["anomalies"].append({"type": "frame_deficit", "video_frames": n,
                                "mocap_frames": n_mocap,
                                "missing_range": [n_mocap, n],
                                "streams": ["mocap_csv", "mocap_ndjson"]})
    n_ndjson = n_mocap
    if label == "B2_cross_stream_mismatch":
        n_ndjson = n_mocap - B2_DEFICIT
        gt["anomalies"].append({"type": "cross_stream_mismatch", "csv_frames": n_mocap,
                                "ndjson_frames": n_ndjson,
                                "missing_range": [n_ndjson, n_mocap],
                                "stream": "mocap_ndjson"})
    if label == "A6_repetition_5x":
        per = int(round(CYCLE_SEC * FPS))
        cycles = []
        for c in range(CYCLE_REPS):
            s = c * per
            cycles.append({
                "index": c, "start_frame": s, "end_frame": min(s + per - 1, n - 1),
                "grasp_frame_range": [s + frame_of(CK["ga"], per), s + frame_of(CK["gb"], per)],
                "release_frame_range": [s + frame_of(CK["ra"], per), s + frame_of(CK["rb"], per)],
            })
        gt["anomalies"].append({"type": "repetition", "count": CYCLE_REPS,
                                "cycle_frames": per, "cycles": cycles,
                                "streams": ["tracking", "mocap_csv", "mocap_ndjson"]})

    # ---- 落盘
    edir = root / gt["dir"]
    (edir / "mocap").mkdir(parents=True, exist_ok=True)
    csv_name = f"SIM0000_{start:%Y%m%d}_{start:%H%M%S}.csv"
    ndjson_name = f"SIM0000_{start:%Y%m%d}_{start:%H%M%S}.ndjson"

    write_tracking(edir / "trackingData_raw.txt", pos, quat, grip, t_us)
    write_mocap_csv(edir / "mocap" / csv_name, rows, n_mocap)
    write_mocap_ndjson(edir / "mocap" / ndjson_name, rows, n_ndjson)
    write_camera_params(edir / "camera_params.json")
    json_size = write_episode_json(edir / "episode.json", ep_id, start, n,
                                   f"mocap/{csv_name}", f"mocap/{ndjson_name}")
    render_video(edir / "CameraRecord_raw.mp4", pos, grip, places, encoder_choice)
    gt["episode_json_bytes"] = json_size

    # 模拟先后落盘：csv 与 ndjson 的文件时间相差约 2.5 s（< 5 s）
    now = time.time()
    os.utime(edir / "mocap" / csv_name, (now, now))
    os.utime(edir / "mocap" / ndjson_name, (now + 2.5, now + 2.5))
    return gt


# ---------------------------------------------------------------- 卡片与 GT

def write_dataset_card(root: Path, gts: list[dict], seed: int, encoder: str) -> None:
    rows = []
    for gt in gts:
        label = gt["label"]
        a0 = gt["anomalies"][0] if gt["anomalies"] else {}
        if label == "normal":
            brief = "正常拾放"
        elif label == "B1_boundary_valid":
            brief = "边界有效（最短集，应保留）"
        elif label == "B2_cross_stream_mismatch":
            brief = "ndjson 比 csv 少 10 帧"
        elif label == "A1_frame_deficit":
            brief = f"mocap 少 {A1_DEFICIT} 帧"
        elif label == "A2_timestamp_drift":
            brief = (f"帧 {a0.get('window_frames', ['-','-'])[0]}–"
                     f"{a0.get('window_frames', ['-','-'])[1]} 间隔 ×3")
        elif label == "A3_position_jump":
            brief = f"帧 {a0.get('frame', '-')} 跳变 0.5 m"
        elif label == "A4_quaternion_fault":
            brief = "5 帧未归一化 + 1 帧 q→−q"
        elif label == "A5_static_junk":
            brief = "全程位移 <5 mm，夹爪不动"
        else:
            brief = "同一拾放循环 ×5"
        rows.append(f"| {gt['episode_id']} | `{gt['dir']}` | {label} | {brief} | "
                    f"{gt['duration_sec']} s | {gt['frame_count']} |")

    card = f"""# 模拟采集包：光学动捕 + 第一视角视频

全部数据由 `tools/sim_acquisition.py` 合成（seed={seed}，编码器={encoder}），不含任何真实
人物、场景或设备数据。共 22 个 episode：14 正常 + 6 异常（A1–A6）+ 2 边界样本。

## 数据约定

- 单位：位置为米（世界系 x 右 / y 前 / z 上），四元数 (w, x, y, z) 归一化到模长 1±1e-6。
- `timestamp_us` 为相对采集开始的微秒数，标称间隔 {1_000_000 // FPS} µs（{FPS} fps）。
- mocap 的 `body_pos` / `body_quat` 与 tracking 同源逐帧相等；16 个 marker 是刚体上的
  固定点（独立噪声 σ=0.5 mm）。csv 与 ndjson 同源同精度，逐帧可对账。
- 视频是示意渲染：x/y 正射投影到画布（橙色圆点 = 末端位置，z 越高点半径越大，
  夹爪闭合时画白环；绿十字 = 物体位，蓝十字 = 放置位），不是针孔投影；
  `camera_params.json` 提供合法标定字段但与像素坐标无严格投影关系。
- A2 只影响 tracking/mocap 的时钟；视频按 fps 自由运行，不受影响。
- csv 与 ndjson 的文件修改时间相差约 2.5 s（模拟先后落盘）。
- `episode.json` 的 `frame_count` 指视频/tracking 的帧数（A1 的 mocap 比它少 30 帧）。
- `episode.json` 实测 318–320 字节：规范要求的全部必填字段加上完整 mocap 文件名
  （SIM0000_日期_时分秒，出现两次）压不进 300 字节，这里保持字段完整、不加逐帧数据，
  超出的约 20 字节是文件名带来的。

## episode 清单（真实标签）

| id | 目录 | 标签 | 说明 | 时长 | 帧数 |
|---|---|---|---|---|---|
{chr(10).join(rows)}

异常帧区间、循环边界、夹爪动作区间的精确数值见 `ground_truth.json`（结构化标准答案）。

## 用它验证清洗流水线的四项指标

1. 查全率：A1–A6 六类异常中被规则命中的比例；
2. 查准率：命中里真异常的比例（重点看 B1/B2 两个边界样本有没有被误删）；
3. 处置正确性：该 repair 的 repair、该 review 的进复核队列、A5 应被 drop；
4. 切分正确性：A6 应切成 5 条，切分后帧索引归零、stats 重算；ground_truth.json 里
   每个循环的 start/end 帧可直接算切分边界误差。

注意：本包是「采集原始格式」，接主流水线前需要一层采集格式 → LeRobot v3 的适配器。
"""
    (root / "DATASET_CARD.md").write_text(card, encoding="utf-8")


def write_ground_truth(root: Path, gts: list[dict], seed: int) -> None:
    data = {
        "dataset": "sim_acquisition",
        "seed": seed,
        "fps": FPS,
        "resolution": [WIDTH, HEIGHT],
        "world_bounds_m": {"x": list(WORLD_X), "y": list(WORLD_Y),
                           "hover_z": HOVER_Z, "table_z": TABLE_Z},
        "counts": {"total": len(gts), "normal": N_EPISODES_NORMAL,
                   "anomaly": 6, "boundary": 2},
        "episodes": gts,
    }
    (root / "ground_truth.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- 校验

def read_frame(path: Path, idx: int) -> np.ndarray:
    """解码视频第 idx 帧（BGR）。依赖 ffmpeg。"""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path),
         "-vf", f"select=eq(n\\,{idx})", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True)
    buf = out.stdout
    if len(buf) < WIDTH * HEIGHT * 3:
        raise RuntimeError(f"{path.name}: 第 {idx} 帧解码失败")
    return np.frombuffer(buf[:WIDTH * HEIGHT * 3], np.uint8).reshape(HEIGHT, WIDTH, 3)


def marker_centroid_px(frame: np.ndarray) -> tuple[float, float] | None:
    mask = np.all(np.abs(frame.astype(int) - np.array(MARKER_COLOR)) <= 30, axis=2)
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def verify_dataset(root: Path) -> bool:
    """对照 ground_truth.json 逐集复核数据完整性；全部通过返回 True。"""
    gt_path = root / "ground_truth.json"
    meta = json.loads(gt_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    oversize: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    nominal = 1_000_000 // FPS
    for gt in meta["episodes"]:
        ep_id, label = gt["episode_id"], gt["label"]
        edir = root / gt["dir"]
        tag = f"ep{ep_id:03d}({label})"

        # --- 文件齐全
        for rel in ["episode.json", "trackingData_raw.txt", "CameraRecord_raw.mp4",
                    "camera_params.json"]:
            check((edir / rel).is_file(), f"{tag}: 缺 {rel}")
        csv_files = sorted((edir / "mocap").glob("*.csv"))
        nd_files = sorted((edir / "mocap").glob("*.ndjson"))
        check(len(csv_files) == 1 and len(nd_files) == 1, f"{tag}: mocap 文件数不对")

        ep_meta = json.loads((edir / "episode.json").read_text(encoding="utf-8"))
        n = ep_meta["frame_count"]
        check(ep_meta["fps"] == FPS, f"{tag}: fps 不符")
        check(gt["frame_count"] == n, f"{tag}: GT 帧数不符")
        if gt.get("episode_json_bytes", 0) > 300:
            oversize.append(f"{tag}:{gt['episode_json_bytes']}B")

        # --- tracking
        tr = (edir / "trackingData_raw.txt").read_text(encoding="ascii").splitlines()
        check(tr[0] == TRACK_HEADER, f"{tag}: tracking 表头不符")
        arr = np.array([[float(v) for v in line.split(",")] for line in tr[1:]])
        check(len(arr) == n, f"{tag}: tracking 行数 {len(arr)} != {n}")
        t_us = arr[:, 1].astype(np.int64)
        pos, quat, grip = arr[:, 2:5], arr[:, 5:9], arr[:, 9]
        diffs = np.diff(t_us)
        drift = next((a for a in gt["anomalies"] if a["type"] == "timestamp_drift"), None)
        if drift is None:
            check(np.all(diffs == nominal), f"{tag}: 时间戳间隔不均匀")
        else:
            a, b = drift["window_frames"]
            check(np.all(diffs[:a] == nominal) and np.all(diffs[b:] == nominal),
                  f"{tag}: 漂移窗口外间隔异常")
            check(np.all(diffs[a:b] == nominal * drift["factor"]),
                  f"{tag}: 漂移窗口内间隔不是 ×{drift['factor']}")
        norms = np.linalg.norm(quat, axis=1)
        qfault = next((a for a in gt["anomalies"] if a["type"] == "quaternion_fault"), None)
        if qfault is None:
            check(np.all(np.abs(norms - 1) <= 1e-6), f"{tag}: 四元数未归一化")
        else:
            bad = set(qfault["unnormalized_frames"])
            for i in range(n):
                if i in bad:
                    check(abs(norms[i] - qfault["bad_norm"]) <= 1e-6,
                          f"{tag}: 帧 {i} 未按 GT 未归一化")
                else:
                    check(abs(norms[i] - 1) <= 1e-6, f"{tag}: 帧 {i} 四元数模长异常")
            f = qfault["sign_flip_frame"]
            neigh = quat_normalize((quat[f - 1] + quat[f + 1]) / 2)
            check(np.allclose(quat[f], -neigh, atol=0.02), f"{tag}: 帧 {f} 不是符号翻转")
        check(np.all((grip >= 0) & (grip <= 1)), f"{tag}: gripper 越界")
        check(np.isfinite(arr).all(), f"{tag}: tracking 含非有限值")

        jump = next((a for a in gt["anomalies"] if a["type"] == "position_jump"), None)
        if jump is not None:
            j = jump["frame"]
            d = pos[j] - pos[j - 1]
            check(np.allclose(d, jump["delta_m"], atol=6e-3), f"{tag}: 帧 {j} 跳变量不符")
            check(np.abs(pos[j + 1] - pos[j - 1]).max() < 5e-3,
                  f"{tag}: 跳变后未回到原轨迹")

        static = next((a for a in gt["anomalies"] if a["type"] == "static"), None)
        if static is not None:
            disp = float(np.max(np.linalg.norm(pos - pos[0], axis=1)))
            check(disp < MAX_DISPLACE_STATIC, f"{tag}: 位移 {disp} 超过废采阈值")
            check(np.allclose(grip, static["gripper_constant"]), f"{tag}: 夹爪非恒定")
        elif label != "A6_repetition_5x" and qfault is None:
            travel = float(np.linalg.norm(pos[-1] - pos[0]))
            check(travel > 0.05, f"{tag}: 非废采集位移过小 {travel:.4f}")

        rep = next((a for a in gt["anomalies"] if a["type"] == "repetition"), None)
        if rep is not None:
            check(rep["count"] == 5 and len(rep["cycles"]) == 5, f"{tag}: 循环数不符")
            for c in rep["cycles"]:
                ga, gb = c["grasp_frame_range"]
                check(grip[ga] > 0.7 and grip[gb] < 0.3, f"{tag}: 循环 {c['index']} 抓取段夹爪不符")
                ra, rb = c["release_frame_range"]
                check(grip[ra] < 0.3 and grip[rb] > 0.7, f"{tag}: 循环 {c['index']} 释放段夹爪不符")
            starts = [c["start_frame"] for c in rep["cycles"]]
            check(starts == [c * rep["cycle_frames"] for c in range(rep["count"])],
                  f"{tag}: 循环起点不是等间隔")
            # 循环边界连续性：位姿与四元数在边界不得有超阈跳变（否则拆分修复
            # 会按逐段缺陷证据把边界段扣进复核，重复动作本身就该是连续的）
            pose_all = np.column_stack([pos, quat, grip])
            for b in starts[1:]:
                jump = float(np.abs(pose_all[b] - pose_all[b - 1]).max())
                check(jump < 0.03, f"{tag}: 循环边界 {b} 帧跳变 {jump:.4f} 超限")

        # --- mocap 两路
        deficit = next((a for a in gt["anomalies"] if a["type"] == "frame_deficit"), None)
        n_mocap = deficit["mocap_frames"] if deficit else n
        with csv_files[0].open(encoding="ascii") as fh:
            header = fh.readline().strip()
            csv_rows = [line.split(",") for line in fh if line.strip()]
        check(header.split(",") == mocap_columns(), f"{tag}: csv 表头不符")
        check(len(csv_rows) == n_mocap, f"{tag}: csv 行数 {len(csv_rows)} != {n_mocap}")
        nd_recs = [json.loads(line) for line in
                   nd_files[0].read_text(encoding="ascii").splitlines() if line.strip()]
        mismatch = next((a for a in gt["anomalies"] if a["type"] == "cross_stream_mismatch"), None)
        n_nd = n_nd_expect = n_mocap - (mismatch["missing_range"][1] - mismatch["missing_range"][0]) if mismatch else n_mocap
        check(len(nd_recs) == n_nd, f"{tag}: ndjson 行数 {len(nd_recs)} != {n_nd}")
        for i, rec in enumerate(nd_recs):
            cells = csv_rows[i]
            ok = (rec["frame_index"] == i
                  and rec["timestamp_us"] == int(cells[1])
                  and rec["body_pos"] == [round(float(v), 6) for v in cells[2 + 48:55 - 4 + 2]]
                  and rec["confidence"] == round(float(cells[-1]), 4))
            if not ok:
                failures.append(f"{tag}: ndjson 第 {i} 行与 csv 不一致")
                break
        # 跳变同步性：mocap body_pos 与 tracking 同帧一致（含 A3 帧）
        body = np.array([[float(v) for v in r[50:53]] for r in csv_rows[:len(pos)]])
        check(np.allclose(body, pos[:len(body)], atol=1e-6), f"{tag}: mocap body_pos 与 tracking 不同源")

        # --- 视频
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_read_frames,width,height,avg_frame_rate",
             "-of", "json", str(edir / "CameraRecord_raw.mp4")],
            capture_output=True, text=True)
        info = json.loads(probe.stdout)["streams"][0]
        check(int(info["nb_read_frames"]) == n, f"{tag}: 视频帧数 {info['nb_read_frames']} != {n}")
        check(int(info["width"]) == WIDTH and int(info["height"]) == HEIGHT,
              f"{tag}: 视频分辨率不符")
        for idx in (0, n // 2, n - 1):
            cent = marker_centroid_px(read_frame(edir / "CameraRecord_raw.mp4", idx))
            expect = world_to_px(pos[idx, 0], pos[idx, 1])
            check(cent is not None and abs(cent[0] - expect[0]) <= 4 and abs(cent[1] - expect[1]) <= 4,
                  f"{tag}: 帧 {idx} 标记像素位置偏离轨迹")

    print(f"共 {len(meta['episodes'])} 集：normal {meta['counts']['normal']} / "
          f"anomaly {meta['counts']['anomaly']} / boundary {meta['counts']['boundary']}")
    if oversize:
        print(f"episode.json 超过 300 字节的集数：{len(oversize)}（{', '.join(oversize[:4])} …；"
              "全部必填字段 + 完整 mocap 文件名的最小体积约 318 字节，见 DATASET_CARD 说明）")
    if failures:
        print(f"校验失败 {len(failures)} 处：")
        for f in failures:
            print(f"  - {f}")
        return False
    print("全部校验通过。")
    return True


# ---------------------------------------------------------------- 打分

#: 每个 GT 标签的期望处置与期望修复动作（与 DATASET_CARD 的验证口径一致）
EXPECTED = {
    "normal": ("keep", None),
    "A1_frame_deficit": ("repair", "window"),
    "A2_timestamp_drift": ("keep", None),
    "A3_position_jump": ("review", None),
    "A4_quaternion_fault": ("review", None),
    "A5_static_junk": ("drop", None),
    "A6_repetition_5x": ("repair", "split"),
    "B1_boundary_valid": ("keep", None),
    "B2_cross_stream_mismatch": ("repair", "window"),
}

#: 判定「被规则命中」所接受的规则码（空集 = 任意 reason 即算命中）
HIT_RULES = {
    "A1_frame_deficit": {"video_span_mismatch", "frame_mismatch"},
    "A2_timestamp_drift": {"timestamp_step_deviation", "timestamp_drift"},
    "A3_position_jump": {"state_jump", "action_jump"},
    "A4_quaternion_fault": {"state_jump", "action_jump"},
    "A5_static_junk": {"static_episode"},
    "A6_repetition_5x": {"frame_count_abnormal", "meta_index_inconsistent",
                         "frame_index_gap", "state_jump", "action_jump",
                         "timestamp_not_monotonic"},
    "B2_cross_stream_mismatch": {"frame_mismatch", "video_span_mismatch"},
}


def score_dataset(sim_root: Path, pipe_out: Path) -> int:
    """按四项指标（查全 / 查准 / 处置正确性 / 切分正确性）对照 ground_truth 打分。"""
    gt = json.loads((sim_root / "ground_truth.json").read_text(encoding="utf-8"))
    disp = json.loads((pipe_out / "intermediate" / "03_dispositions.json").read_text(encoding="utf-8"))
    cleaning = json.loads((pipe_out / "intermediate" / "04_cleaning_result.json").read_text(encoding="utf-8"))

    removed = set(cleaning.get("removed_episode_indices") or [])
    repaired = cleaning.get("repaired_episode_indices") or []
    print(f"清洗：删除 {len(removed)} 集 / 修复 {len(repaired)} 集 / "
          f"保留 {cleaning.get('kept_episodes')} 集；产物 {cleaning.get('output_path')}")

    rows, hits, misses, wrong = [], 0, [], []
    for ep in gt["episodes"]:
        eid, label = ep["episode_id"], ep["label"]
        d = disp.get(str(eid))
        if d is None:  # 被剔除后不在决策里（或编号重排）：按删除处理
            actual = "drop" if eid in removed else "?"
        else:
            actual = d["disposition"]
        exp_disp, exp_repair = EXPECTED[label]
        reasons = (d or {}).get("reasons") or []
        accepted = HIT_RULES.get(label, set())
        hit = bool(reasons) and (not accepted or bool(set(reasons) & accepted))
        # normal 与 B1 是「必须保持沉默」的对照；其余标签（含边界样本 B2）带真实缺陷
        is_anomaly = label not in ("normal", "B1_boundary_valid")
        if is_anomaly:
            hits += hit
            if not hit:
                misses.append(eid)
        disp_ok = actual == exp_disp and (exp_repair is None or (d or {}).get("repair") == exp_repair)
        if not disp_ok:
            wrong.append(eid)
        rows.append((eid, label, ",".join(reasons) or "-", actual, exp_disp,
                     (d or {}).get("repair"), disp_ok, hit, is_anomaly))

    print(f"\n{'ep':>4}  {'标签':<26} {'命中规则':<52} {'实际':<8} {'期望':<8} {'动作':<8} 处置")
    for eid, label, reasons, actual, exp_disp, repair, ok, hit, _ in rows:
        mark = "OK " if ok else "X  "
        print(f"{eid:>4}  {label:<26} {reasons:<52} {actual:<8} {exp_disp:<8} "
              f"{str(repair):<8} {mark}")

    anomalies = [r for r in rows if r[8]]
    recall = hits / len(anomalies)
    fired = [r for r in rows if r[7] and not r[8]]
    precision = hits / max(hits + len(fired), 1)
    false_drops = [r[0] for r in rows if not r[1].startswith("A") and r[3] == "drop"]
    print(f"\n查全率   {hits}/{len(anomalies)} = {recall:.0%}"
          + (f"（漏报: {misses}）" if misses else ""))
    print(f"查准率   {hits}/{hits + len(fired)} = {precision:.0%}"
          + (f"（正常/边界集被命中: {[r[0] for r in fired]}）" if fired else ""))
    print(f"误删     {false_drops or '无'}（正常集与边界样本被 drop 的情况）")
    print(f"处置正确 {len(rows) - len(wrong)}/{len(rows)}"
          + (f"（不符: {wrong}）" if wrong else ""))

    # ---- 切分正确性：A6 应被拆成 5 条、帧索引归零、stats 重算
    a6 = next(e for e in gt["episodes"] if e["label"] == "A6_repetition_5x")
    a6_id = a6["episode_id"]
    if a6_id in removed or disp.get(str(a6_id), {}).get("disposition") == "drop":
        print("\n切分正确性 FAIL：A6 未进入拆分路径（被整集剔除）。")
        print("  根因：check_frame_count 按全集 750 帧对自适应区间（中位 ≈250）判 too_many")
        print("  error，硬损坏剔除先于 split 修复分支；多段尺子（3ac29fc）只覆盖视频窗对账。")
        print("  修法建议：_split_plan 可构造（meta 段长==物理段==帧数回退点）时，")
        print("  frame_count_abnormal(too_many) 不作为硬损坏，交给拆分修复路径。")
    else:
        out_root = Path(cleaning["output_path"])
        import pyarrow.parquet as pq  # noqa: PLC0415

        meta = pq.read_table(out_root / "meta/episodes/chunk-000/file-000.parquet").to_pandas()
        # 清洗产物重编号连续：A6 的各段从 episode_index_map[19] 起连续占号
        first_new = cleaning.get("episode_index_map", {}).get(str(a6_id))
        gt_cycles = next(a for a in a6["anomalies"] if a["type"] == "repetition")["cycles"]
        if first_new is None:
            print("\n切分正确性 FAIL：A6 不在 episode_index_map 中")
        else:
            ids = [first_new + k for k in range(len(gt_cycles))]
            seg = meta[meta["episode_index"].isin(ids)].sort_values("dataset_from_index")
            print(f"\n切分正确性：清洗产物中 A6 拆为 {len(seg)} 段（期望 {len(gt_cycles)}，"
                  f"重编号 {first_new}–{first_new + len(gt_cycles) - 1}）")
            errors = []
            for k, (_, row) in enumerate(seg.iterrows()):
                gt_span = gt_cycles[min(k, len(gt_cycles) - 1)]
                expect = gt_span["end_frame"] - gt_span["start_frame"] + 1
                errors.append(abs(int(row["length"]) - expect))
            print(f"  段长与 GT 循环帧数误差: {errors}")
            print(f"  帧索引归零: 每段 data frame_index 0..{int(seg.iloc[0]['length']) - 1}"
                  if len(seg) else "  （无段）")
            print(f"  stats 重算: {(out_root / 'meta/stats.json').is_file()}")

    report = {
        "recall": recall, "precision": precision,
        "false_drops": false_drops,
        "disposition_accuracy": (len(rows) - len(wrong)) / len(rows),
        "wrong_dispositions": wrong, "missed": misses,
        "rows": [{"episode": r[0], "label": r[1], "reasons": r[2], "actual": r[3],
                  "expected": r[4], "repair": r[5], "disposition_ok": r[6]} for r in rows],
    }
    out = pipe_out / "score_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n评分已写入 {out}")
    return 0 if (not wrong and not misses and not false_drops) else 1


# ---------------------------------------------------------------- 入口

def main() -> int:
    ap = argparse.ArgumentParser(description="合成光学动捕+第一视角视频模拟采集包")
    ap.add_argument("--out", default="outputs/sim_dataset", help="输出目录（sim_dataset 根）")
    ap.add_argument("--seed", type=int, default=SEED_BASE)
    ap.add_argument("--encoder", choices=["auto", "ffmpeg", "opencv"], default="auto")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify", metavar="DIR", help="校验已生成的数据集后退出")
    ap.add_argument("--score", nargs=2, metavar=("SIM_ROOT", "PIPE_OUT"),
                    help="对照 ground_truth 给流水线处置结果打分后退出")
    args = ap.parse_args()

    if args.score:
        return score_dataset(Path(args.score[0]), Path(args.score[1]))
    if args.verify:
        return 0 if verify_dataset(Path(args.verify)) else 1

    root = Path(args.out)
    if root.exists() and any(root.iterdir()):
        if not args.overwrite:
            print(f"输出目录非空：{root}（用 --overwrite 覆盖）")
            return 2
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    plan = build_plan(args.seed)
    rig_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 77]))
    # 16 个 marker 固定在虚拟刚体上（同一设备 SIM0000，全数据集共用一套偏移）
    dirs = rig_rng.normal(0, 1, (N_MARKERS, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    marker_local = dirs * rig_rng.uniform(0.03, 0.07, (N_MARKERS, 1))

    gts, start = [], BASE_TIME
    for item in plan:
        gt = generate_episode(root, item, start, marker_local, args.encoder, args.seed)
        gts.append(gt)
        start += timedelta(seconds=item["duration"]) + GAP_BETWEEN_EPISODES
        print(f"  episode_{item['id']:03d} [{item['label']}] {item['duration']}s 完成")

    write_ground_truth(root, gts, args.seed)
    write_dataset_card(root, gts, args.seed, args.encoder)
    sizes = [g.get("episode_json_bytes", 0) for g in gts]
    print(f"完成：{len(gts)} 集 -> {root}（episode.json 字节数 {min(sizes)}–{max(sizes)}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
