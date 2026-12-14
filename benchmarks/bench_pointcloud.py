# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""点云扫描 / 清洗基准：复跑 README 与选型论证里的耗时数字。

    python benchmarks/bench_pointcloud.py --dataset data/gym_xarm_pointcloud --workers 8

只读源数据集：清洗基准写到临时目录，退出即删。输出一张 markdown 表，
可直接贴进文档；`--json` 另存一份机器可读结果。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.config import load_config                       # noqa: E402
from pipeline.pointcloud import (                            # noqa: E402
    clean_pointclouds,
    decide,
    validate_pointcloud_dataset,
)


def _timeit(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def _signature(validation) -> dict:
    """(ep, frame) -> (reasons, metrics)，用于核对两种 backend 的结论一致性。"""
    return {k: (tuple(r.reasons), str(r.metrics)) for k, r in validation.results.items()}


def _fmt(seconds: float) -> str:
    return f"{seconds:.1f} s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="点云扫描/清洗基准（只读源数据集）")
    parser.add_argument("--dataset", default="data/gym_xarm_pointcloud")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--max-frames", type=int, help="只校验前 N 帧（调试用，耗时不代表全量）")
    parser.add_argument("--force-rewrite", type=int, default=0, metavar="N",
                        help="把前 N 帧标为 repair，强制清洗走重写路径（健康数据集默认走 noop）")
    parser.add_argument("--json", help="把结果另存为 JSON")
    args = parser.parse_args(argv)

    root = Path(args.dataset)
    if not root.is_dir():
        raise SystemExit(f"数据集不存在: {root}")
    cfg = load_config()

    v_serial, t_scan_serial = _timeit(
        lambda: validate_pointcloud_dataset(root, cfg, max_frames=args.max_frames, workers=1))
    v_pool, t_scan_pool = _timeit(
        lambda: validate_pointcloud_dataset(root, cfg, max_frames=args.max_frames, workers=args.workers))
    same: bool | None = None
    if args.max_frames:
        # 串行按文件序截断、并发扫全量后统一截取，两者窗口不同：既不可比耗时，也不比一致性
        print("注意：--max-frames 只用于快速试跑，串行/并发截断窗口不同，下面不比对一致性")
    else:
        same = _signature(v_serial) == _signature(v_pool)

    decisions = decide(v_serial)
    if args.force_rewrite:
        # 健康数据集没有修复帧时会走 noop 快路径（只复制文件），测不到重写吞吐；
        # 这里把前 N 帧标成 repair 强制走重写路径，源数据不受影响
        picked = sorted(decisions)[: args.force_rewrite]
        for key in picked:
            decisions[key].disposition = "repair"
        print(f"强制重写：把 {len(picked)} 帧标为 repair（仅影响本次基准，不改源数据）")
    with tempfile.TemporaryDirectory(prefix="bench_pc_") as tmp:
        clean_serial, t_clean_serial = _timeit(
            lambda: clean_pointclouds(root, v_serial, decisions, Path(tmp) / "serial"))
        clean_pool, t_clean_pool = _timeit(
            lambda: clean_pointclouds(root, v_pool, decisions, Path(tmp) / "pool",
                                      workers=args.workers))

    frames = v_serial.total_frames
    episodes = len({ep for ep, _ in v_serial.results})
    print(f"数据集 {root}｜{frames} 帧｜{episodes} episode")
    print(f"环境 python {platform.python_version()}｜cpu {os.cpu_count()}｜并发 {args.workers}")
    print()
    print("| 阶段 | 串行 | 并发 | 加速 |")
    print("|---|---|---|---|")
    print(f"| 点云扫描（{frames} 帧） | {_fmt(t_scan_serial)} | {_fmt(t_scan_pool)} | "
          f"{t_scan_serial / t_scan_pool:.1f}× |")
    print(f"| 点云清洗（{frames} 帧） | {_fmt(t_clean_serial)} | {_fmt(t_clean_pool)} | "
          f"{t_clean_serial / t_clean_pool:.1f}× |")
    print()
    if not clean_serial.repaired_frames and not clean_serial.held_frames:
        print("（该数据集无需修复，清洗走 noop 快路径，这两个耗时不代表重写吞吐）")
    if same is None:
        print("结论一致性：未比对（--max-frames）")
    else:
        print(f"结论一致性（逐帧 reasons + metrics）：{'一致' if same else '不一致'}")
    print(f"清洗计数：修复 {len(clean_serial.repaired_frames)} / 占位 {len(clean_serial.held_frames)} / "
          f"待复核 {len(clean_serial.reviewed_frames)} / 保留 {clean_serial.kept_frames}；"
          f"加点 {clean_serial.added_points}、删点 {clean_serial.removed_points}")
    if len(clean_pool.warnings) != len(clean_serial.warnings):
        print(f"警告条数不一致：串行 {len(clean_serial.warnings)} / 并发 {len(clean_pool.warnings)}")

    if args.json:
        Path(args.json).write_text(json.dumps({
            "dataset": str(root), "frames": frames, "episodes": episodes,
            "workers": args.workers, "cpu_count": os.cpu_count(),
            "scan_serial_s": round(t_scan_serial, 2), "scan_pool_s": round(t_scan_pool, 2),
            "clean_serial_s": round(t_clean_serial, 2), "clean_pool_s": round(t_clean_pool, 2),
            "conclusions_identical": same,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if same is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
