# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""C3D → marker 长表 CSV，喂给 fzmotion_points 适配器。

用法：
    python -m verticals.gait_unit.c3d_to_csv --source <c3d目录或文件> --out <csv目录>

为什么保留 NaN：C3D 里未被相机看到的点 residual = -1。这些帧是**真实
缺陷**（marker_dropout 的判定对象），不能插值补掉——补点等于在质检前
把脏数据洗掉。转换器只做「格式搬运」，绝不做修补。

单位：C3D 通常是毫米，输出默认除以 1000 转米（--unit-scale 可改）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# 长表列序与 fzmotion 适配器约定一致
COLUMNS = ("timestamp", "marker_id", "x", "y", "z")


def c3d_to_long(positions_mm: np.ndarray, camera_counts: np.ndarray,
                labels: list[str], fps: float,
                unit_scale: float = 0.001) -> tuple[np.ndarray, dict[int, str]]:
    """把 (T, M, 3) 坐标 + (T, M) 相机计数转成长表。

    camera_counts < 0 表示该帧该 marker 未被标记（遮挡/掉点）→ NaN。
    返回 (T*M, 5) 的数组和 id→label 映射；id 用 0 起的下标，与适配器
    「marker_id 升序 → joint_names」的规则对齐。
    """
    frames, n_markers = positions_mm.shape[:2]
    times = np.arange(frames, dtype=np.float64) / fps
    ids = np.arange(n_markers)
    rows = np.empty((frames * n_markers, len(COLUMNS)), dtype=np.float64)
    xyz = positions_mm.astype(np.float64) * unit_scale
    valid = camera_counts >= 0
    rows[:, 0] = np.repeat(times, n_markers)
    rows[:, 1] = np.tile(ids, frames)
    for axis in range(3):
        col = xyz[:, :, axis].copy()
        col[~valid] = np.nan
        rows[:, 2 + axis] = col.reshape(-1)
    return rows, {i: str(label) for i, label in enumerate(labels)}


def write_csv(rows: np.ndarray, path: Path) -> None:
    """手写 CSV：空字段表示 NaN，pandas 读回即 NaN（不引入额外依赖）。"""
    lines = [",".join(COLUMNS)]
    for row in rows:
        cells = [repr(float(v)) if np.isfinite(v) else "" for v in row]
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert_file(path: Path, out_dir: Path, unit_scale: float = 0.001) -> dict:
    import c3d  # 可选依赖，延迟导入

    with open(path, "rb") as fh:
        reader = c3d.Reader(fh)
        labels = list(reader.point_labels)
        fps = float(reader.point_rate or reader.header.frame_rate)
        chunks = [pts for _, pts, _ in reader.read_frames()]
    if not chunks:
        raise ValueError(f"{path.name} 没有任何帧")
    data = np.stack(chunks)                       # (T, M, 4): xyz + camera count
    rows, id_to_label = c3d_to_long(data[:, :, :3], data[:, :, 3], labels, fps,
                                    unit_scale)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out_dir / f"{path.stem}.csv")
    (out_dir / f"{path.stem}.markers.json").write_text(
        json.dumps(id_to_label, ensure_ascii=False, indent=2), encoding="utf-8")
    missing = float(np.isnan(rows[:, 2]).mean())
    return {"file": path.name, "frames": data.shape[0], "markers": data.shape[1],
            "fps": round(fps, 3), "missing_ratio": round(missing, 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C3D → marker 长表 CSV")
    ap.add_argument("--source", required=True, help="C3D 文件或目录")
    ap.add_argument("--out", required=True, help="输出 CSV 目录")
    ap.add_argument("--unit-scale", type=float, default=0.001,
                    help="坐标单位换算（默认毫米→米）")
    args = ap.parse_args(argv)

    src = Path(args.source)
    files = [src] if src.is_file() else sorted(src.rglob("*.c3d"))
    if not files:
        print(f"错误: {src} 下没有 .c3d")
        return 2
    print(f"{'file':24s} {'frames':>7s} {'markers':>8s} {'fps':>7s} {'缺失率':>8s}")
    for path in files:
        try:
            stats = convert_file(path, Path(args.out), args.unit_scale)
        except Exception as exc:                  # noqa: BLE001 - 单文件失败不中断
            print(f"{path.name:24s} 失败: {exc}")
            continue
        print(f"{stats['file']:24s} {stats['frames']:7d} {stats['markers']:8d} "
              f"{stats['fps']:7.1f} {stats['missing_ratio']:8.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())