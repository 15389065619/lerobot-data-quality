#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""把 tools/sim_acquisition.py 生成的模拟采集包转换成 LeRobot v3 数据集。

转换规则（缺陷原样保留给规则层判定，不做修复）：
- 行数取三路（tracking / mocap csv / ndjson）的最短流：某路缺帧时，表现为
  data 行数少于视频帧数（v3 里「流缺失」的原生形态），由流水线自己判定；
- observation.state = [t_x, t_y, t_z, quat_w..quat_z, gripper]，维度名含
  `quat`，action/state 的符号翻转豁免（q ≡ -q）按名字匹配生效；
- gripper 在转换时量化为 {0,1}：采集包里的缓动斜坡属于执行器细节，二值化后
  该维作为离散维被尖峰核验豁免，不会把每次抓取都报成跳变；
- action = 下一帧 state - 当前帧（delta 语义，最后一帧重复）；
- A6 的重复动作按 take 清单（ground_truth.json 的 cycles，对应真实采集里的
  take 表）写成单 episode + 多行 meta + frame_index 每段归零，交给流水线的
  拆分修复路径处理；
- 视频始终携带全部帧，不按最短流截断。
- 另写一份 robot_config.yaml：米制单位的 abs_floor 需按机器人量纲配置
  （内置默认 1.0 是关节弧度量纲），运行主流水线时用 --config 传入。

与 tools/make_demo_dataset.py 的分工：那个直写 v3 演示集，本模块从采集原始
格式包转换而来；两边共用的 v3 写盘件在 tools/v3_writer.py。

用法：
    python adapters/sim_acquisition.py --sim-root outputs/sim_dataset \
        --out outputs/sim_dataset_lerobot --config-out outputs/sim_follower.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.v3_writer import VideoEncoder, compute_stats, frames_table  # noqa: E402

FPS = 30
CAM = "observation.images.head"
WIDTH, HEIGHT = 640, 360
STATE_DIMS = ["t_x", "t_y", "t_z", "quat_w", "quat_x", "quat_y", "quat_z", "gripper"]
TASK = "pick_place"
EPISODES_PER_FILE = 11  # 每个 data/视频分片容纳的 episode 数（第 12 集起开新文件）

ROBOT_CONFIG_YAML = """# sim_acquisition 模拟数据集的运行配置：本数据集量纲为米，
# action/state 的 abs_floor 需按量纲配置（代码内置默认 1.0 对应关节弧度）。
defaults:
  action_jump:
    abs_floor: 0.05
  state_jump:
    abs_floor: 0.05
"""


def read_episode(edir: Path) -> dict:
    """读取一个原始 episode：tracking 全量数组 + 三路的行数。"""
    tr = np.atleast_2d(np.loadtxt(edir / "trackingData_raw.txt", delimiter=",", skiprows=1))
    n_tracking = len(tr)
    csv_files = sorted((edir / "mocap").glob("*.csv"))
    nd_files = sorted((edir / "mocap").glob("*.ndjson"))
    if not csv_files or not nd_files:
        raise ValueError(f"{edir.name} 缺少 mocap 的 csv/ndjson 流"
                         f"（csv={len(csv_files)}，ndjson={len(nd_files)}）")
    # 逐文件累加：一个 episode 的 mocap 被拆成多文件时，只数第一个会低估行数，
    # 进而让 min(...) 在无告警的情况下截断其它流。
    n_csv = sum(1 for f in csv_files
                for line in f.read_text(encoding="ascii").splitlines()[1:] if line)
    n_ndjson = sum(1 for f in nd_files
                   for line in f.read_text(encoding="ascii").splitlines() if line)
    return {"dir": edir, "tracking": tr, "n_tracking": n_tracking,
            "n_csv": n_csv, "n_ndjson": n_ndjson}


def take_boundaries(gt_root: Path, ep_id: int, rows: int) -> list[int]:
    """A6 的分段边界（帧号）。来自 ground_truth.json 的 take 清单；默认单段。"""
    gt_path = gt_root / "ground_truth.json"
    if not gt_path.is_file():
        return [0, rows]
    meta = json.loads(gt_path.read_text(encoding="utf-8"))
    try:
        ep = next(e for e in meta["episodes"] if e["episode_id"] == ep_id)
    except StopIteration:
        raise ValueError(f"ground_truth.json 缺少 episode_id={ep_id}") from None
    rep = next((a for a in ep["anomalies"] if a["type"] == "repetition"), None)
    if rep is None:
        return [0, rows]
    starts = [c["start_frame"] for c in rep["cycles"]] + [rows]
    return [s for s in starts if s <= rows]


def decode_video_frames(path: Path, proc_in) -> int:
    """把一个 episode 的视频解码成 bgr24 原始帧，泵入组编码器 stdin；返回帧数。

    解码器 stderr 落临时文件：编码器先退出时 write 只会抛 BrokenPipeError，
    不带 stderr 就完全看不出真实原因。
    """
    err = tempfile.TemporaryFile()
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path),
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=err)
    count = 0
    frame_bytes = WIDTH * HEIGHT * 3

    def err_tail() -> str:
        err.seek(0)
        return err.read().decode("utf-8", "replace").strip()[-400:]

    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            try:
                proc_in.write(buf)
            except (BrokenPipeError, OSError):
                dec.kill()
                dec.wait()
                raise RuntimeError(f"编码器提前退出，写入失败 {path}: {err_tail()}") from None
            count += 1
    finally:
        dec.stdout.close()
    rc = dec.wait()
    tail = err_tail()
    err.close()
    if rc != 0:
        raise RuntimeError(f"解码失败 {path}: rc={rc}{(' ' + tail) if tail else ''}")
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description="模拟采集包 -> LeRobot v3 转换器")
    ap.add_argument("--sim-root", required=True, help="sim_dataset 根目录")
    ap.add_argument("--out", required=True, help="输出 LeRobot v3 数据集根目录")
    ap.add_argument("--config-out", default=None,
                    help="同时写一份运行配置 yaml（米制 abs_floor）")
    args = ap.parse_args()

    sim_root, out = Path(args.sim_root), Path(args.out)
    episode_dirs = sorted(sim_root.glob("episode_*"))
    if not episode_dirs:
        print(f"没有 episode_* 目录：{sim_root}")
        return 2
    if out.exists() and any(out.iterdir()):
        print(f"输出目录非空：{out}")
        return 2
    for sub in ("data/chunk-000", "meta/episodes/chunk-000", f"videos/{CAM}/chunk-000"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    eps = [read_episode(d) for d in episode_dirs]

    # ---- 逐集构造行数据（最短流为准，缺帧流记录进转换日志）
    per_ep: dict[int, dict] = {}
    log: list[dict] = []
    for ep_id, e in enumerate(eps):
        rows = min(e["n_tracking"], e["n_csv"], e["n_ndjson"])
        tr = e["tracking"][:rows]
        state = np.column_stack([tr[:, 2:5], tr[:, 5:9], tr[:, 9]])  # pos+quat+gripper
        state[:, 7] = np.round(state[:, 7])  # gripper 量化为 {0,1}
        state = state.astype(np.float32)
        action = np.vstack([state[1:], state[-1:]]).astype(np.float32)
        bounds = take_boundaries(sim_root, ep_id, rows)
        frame_index = np.concatenate([np.arange(b - a) for a, b in zip(bounds[:-1], bounds[1:])])
        per_ep[ep_id] = {
            "state": state, "action": action,
            "timestamp": (tr[:, 1] / 1e6).astype(np.float32),
            "frame_index": frame_index.astype(np.int64),
            "n_video": e["n_tracking"], "bounds": bounds, "rows": rows,
        }
        truncated = [name for name, n in (("tracking", e["n_tracking"]),
                                          ("mocap_csv", e["n_csv"]),
                                          ("mocap_ndjson", e["n_ndjson"])) if n > rows]
        log.append({"episode_id": ep_id, "dir": e["dir"].name, "rows_used": rows,
                    "stream_frames": {"tracking": e["n_tracking"], "mocap_csv": e["n_csv"],
                                      "mocap_ndjson": e["n_ndjson"]},
                    "truncated_streams": truncated,
                    "takes": len(bounds) - 1})

    # ---- 分组写 data parquet + 视频 + meta/episodes 行
    groups = [list(range(i, min(i + EPISODES_PER_FILE, len(eps))))
              for i in range(0, len(eps), EPISODES_PER_FILE)]
    ep_meta_rows: list[dict] = []
    global_index = 0
    dataset_from = 0
    for gi, group in enumerate(groups):
        rows: list[dict] = []
        for ep_id in group:
            d = per_ep[ep_id]
            n = d["rows"]
            rows.append({
                "observation.state": [x for x in d["state"]],
                "action": [x for x in d["action"]],
                "timestamp": d["timestamp"],
                "frame_index": d["frame_index"],
                "episode_index": np.full(n, ep_id, dtype=np.int64),
                "index": np.arange(global_index, global_index + n, dtype=np.int64),
                "task_index": np.zeros(n, dtype=np.int64),
            })
            global_index += n
        table = frames_table(rows)
        pq.write_table(table, out / f"data/chunk-000/file-{gi:03d}.parquet")

        enc = VideoEncoder(out / f"videos/{CAM}/chunk-000/file-{gi:03d}.mp4",
                           size=(WIDTH, HEIGHT), fps=FPS, input_pix_fmt="bgr24", crf=20)
        if not enc.use_ffmpeg:
            raise RuntimeError("解码原始视频需要 ffmpeg（opencv 回退只支持直接写帧）")
        cursor = 0.0
        for ep_id in group:
            e = eps[ep_id]
            d = per_ep[ep_id]
            n_video = decode_video_frames(e["dir"] / "CameraRecord_raw.mp4", enc.proc.stdin)
            if n_video != d["n_video"]:
                raise RuntimeError(
                    f"episode_{ep_id:03d} 视频帧数 {n_video} != tracking {d['n_video']}")
            start = cursor / FPS
            cursor += n_video
            end = cursor / FPS
            # 视频窗必须覆盖视频帧跨度（缺陷集的数据行比视频短，窗口不能跟着数据行收窄，
            # 否则「流缺帧」的缺陷会被 meta 自己抹掉）；多 take 按段在视频轴上切窗。
            takes = list(zip(d["bounds"][:-1], d["bounds"][1:]))
            if len(takes) == 1:
                windows = [(start, end)]
            else:
                windows = [(start + a / FPS, start + b / FPS) for a, b in takes]
            for (a, b), (w_from, w_to) in zip(takes, windows):
                ep_meta_rows.append({
                    "episode_index": ep_id,
                    "length": int(b - a),
                    "tasks": [TASK],
                    "dataset_from_index": dataset_from + int(a),
                    "dataset_to_index": dataset_from + int(b),
                    "data/chunk_index": 0,
                    "data/file_index": gi,
                    f"videos/{CAM}/chunk_index": 0,
                    f"videos/{CAM}/file_index": gi,
                    f"videos/{CAM}/from_timestamp": w_from,
                    f"videos/{CAM}/to_timestamp": w_to,
                })
            dataset_from += d["rows"]
        enc.close()

    pq.write_table(pa.Table.from_pylist(ep_meta_rows), out / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"task_index": pa.array([0], type=pa.int64()),
                             "task": pa.array([TASK], type=pa.string())}),
                   out / "meta/tasks.parquet")

    total_frames = int(sum(per_ep[e]["rows"] for e in per_ep))
    total_episodes = len(eps)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "sim_follower",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [len(STATE_DIMS)],
                                  "names": list(STATE_DIMS)},
            "action": {"dtype": "float32", "shape": [len(STATE_DIMS)],
                       "names": list(STATE_DIMS)},
            CAM: {"dtype": "video", "shape": [3, HEIGHT, WIDTH],
                  "info": {"video.codec": "h264", "video.fps": FPS, "video.height": HEIGHT,
                           "video.width": WIDTH, "video.channels": 3, "video.pix_fmt": "yuv420p"}},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (out / "meta/info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    state_all = np.concatenate([per_ep[e]["state"] for e in sorted(per_ep)])
    action_all = np.concatenate([per_ep[e]["action"] for e in sorted(per_ep)])
    (out / "meta/stats.json").write_text(
        json.dumps(compute_stats(state_all, action_all), indent=2), encoding="utf-8")

    (out / "conversion_log.json").write_text(
        json.dumps({"rows_policy": "min(tracking, mocap_csv, mocap_ndjson)",
                    "episodes": log}, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.config_out:
        Path(args.config_out).write_text(ROBOT_CONFIG_YAML, encoding="utf-8")

    print(f"转换完成：{total_episodes} 集 / {total_frames} 行 -> {out}")
    for item in log:
        if item["truncated_streams"] or item["takes"] > 1:
            note = f"  episode_{item['episode_id']:03d}: rows={item['rows_used']} takes={item['takes']}"
            if item["truncated_streams"]:
                note += f" 截断流={','.join(item['truncated_streams'])}"
            print(note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
