# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""gait_unit 基线标定 CLI：逐类别统计 mad_jump 本底报警率 + run 级置信区间。

用法：
    # LAFAN1 BVH（关节角通道，60fps）
    python tools/gait_baseline.py --kind bvh \
        --source data/external/lafan1_resolved/extracted/bvh \
        --out reports/gait/lafan1_baseline.json --jobs 8

    # MotionDecode CSV（G1 原始通道，120fps）
    python tools/gait_baseline.py --kind motiondecode \
        --source data/chingmu_motiondecode/samples \
        --out reports/gait/motiondecode_baseline.json --jobs 8

只聚合统计量（帧数/命中/run 数），不保留媒体内容；每类片段数不足
--min-clips 时归入 insufficient，不产出"可用基线"结论。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _one(job: dict) -> dict:
    """单文件统计（子进程）：只返回标量，避免跨进程搬运大数组。"""
    import numpy as np

    from verticals.gait_unit.adapters import load_motiondecode_csv, parse_bvh
    from verticals.gait_unit.benchmark import _category_of
    from verticals.gait_unit.motion import MotionClip
    from verticals.gait_unit.qc_rules.channel_rules import rule_mad_jump

    path = Path(job["path"])
    try:
        if job["kind"] == "bvh":
            clip = parse_bvh(path, scale=job["scale"], up_axis=job["up_axis"])
            angles = 2.0 * np.arccos(np.clip(np.abs(clip.rotations[..., 0]), 0, 1))
            mc = MotionClip(fps=clip.fps, channel_names=clip.joint_names,
                            channels=angles, source={"source": "angle"})
            category = _category_of(path.stem)
        else:
            mc = load_motiondecode_csv(path)
            category = path.relative_to(Path(job["root"])).parts[0]
    except Exception as exc:                      # 单文件失败不拖垮全批
        return {"error": f"{path}: {exc!r}"}

    findings = rule_mad_jump(mc, k=job["k"],
                             skip_channel_patterns=job["skip_patterns"])
    return {
        "category": category,
        "frames": mc.n_frames,
        "channels": mc.n_channels,
        "flagged": sum(f["n_flagged"] for f in findings),
        "runs": sum(len(f["runs"]) for f in findings),
        "file": str(path),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="gait_unit mad_jump 基线标定")
    ap.add_argument("--kind", choices=("bvh", "motiondecode"), required=True)
    ap.add_argument("--source", required=True, help="数据目录（递归扫描）")
    ap.add_argument("--out", required=True, help="基线 JSON 输出路径")
    ap.add_argument("--k", type=float, default=6.0, help="mad_jump 阈值（默认 6）")
    ap.add_argument("--min-clips", type=int, default=10,
                    help="每类最少片段数，不足进 insufficient（默认 10）")
    ap.add_argument("--jobs", type=int, default=8, help="并行解析进程数")
    ap.add_argument("--scale", type=float, default=1.0, help="BVH 位置缩放")
    ap.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    ap.add_argument("--skip", default=None,
                    help="逗号分隔的通道 fnmatch 模式（如 root_pos_*）")
    args = ap.parse_args(argv)

    source = Path(args.source)
    suffix = "*.bvh" if args.kind == "bvh" else "*.csv"
    files = sorted(source.rglob(suffix)) if source.is_dir() else [source]
    if not files:
        print(f"错误：{source} 下没有 {suffix}", file=sys.stderr)
        return 2

    patterns = [p.strip() for p in (args.skip or "").split(",") if p.strip()]
    jobs = [{"path": str(p), "root": str(source), "kind": args.kind,
             "k": args.k, "scale": args.scale, "up_axis": args.up_axis,
             "skip_patterns": patterns} for p in files]

    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        results = list(ex.map(_one, jobs, chunksize=4))

    errors = [r["error"] for r in results if "error" in r]
    records = [r for r in results if "error" not in r]

    from verticals.gait_unit.benchmark import summarize_baseline
    summary = summarize_baseline(records, min_clips=args.min_clips, k=args.k)
    summary["_provenance"] = {
        "source": str(source), "kind": args.kind,
        "n_files": len(files), "n_errors": len(errors),
        "channel_domain": "joint_angle" if args.kind == "bvh" else "raw_motiondecode",
        "k": args.k, "skip_patterns": patterns,
        "note": "run 级 CI；n_clips < min_clips 的类别不作为基线",
    }
    if errors:
        summary["_errors"] = errors[:20]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    agg = summary["aggregate"]
    print(f"文件 {len(records)}/{len(files)}，错误 {len(errors)}")
    print(f"聚合：{agg['flagged']} 命中 / {agg['cells']} cells = "
          f"{agg['rate_per_1k_cells']}/千（{agg['runs']} runs，"
          f"±{agg['ci95_pct']}%）")
    print(f"可用类别 {len(summary['categories'])}，样本不足 "
          f"{len(summary['insufficient'])} -> {out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
