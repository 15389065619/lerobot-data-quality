#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""B+ 臂训练启动脚本（Kaggle，SmolVLA，与 A/B′ 同参同 seed）。

为什么要多训一臂
    A (157 块 / 81,229 帧) 比 B′ (106 集 / 55,632 帧) 多 45.9% 数据，
    现有结论 A 胜无法区分「脏数据有信号」与「数据多就是好」。
    B+ = B′ + 51 块好集重复采样 = 157 块 / 81,229 帧，与 A 完全等量，
    只把「脏」换成「重复」——这是唯一的变量。

训练配置来源
    从归档 notebook 里逐字复原的 A/B 命令（lerobot==0.7.0）：
        lerobot-train --policy.type=smolvla --policy.push_to_hub=false
          --policy.load_vlm_weights=true --dataset.video_backend=pyav
          --batch_size=4 --seed=0 --num_workers=2 --log_freq=50
          --accelerator.gradient_accumulation.steps=2 --tolerance_s=0.01
    本脚本只改三处：--steps / --dataset.root / --output_dir。
    注意不要动 batch_size、累积步数、tolerance_s、video_backend——动一个就不可比。

为什么是 10000 步
    A@10000 与 B+@10000 都约等于 0.99 epoch（10,000×4×2 = 80k 样本 / 81,229 帧）。
    「同 epoch」正是本实验的控制变量；B′ 用 7000 步是因为它 1.01 epoch 就平台了
    （55,632 帧 × 1.01 / 8 ≈ 7,000）。三臂各自训满约 1 epoch，谁都不吃亏。

用法
    # 0) 上传前先打包（本地）
    python evaluation/kaggle_ab/build_bplus.py --zip

    # 1) Kaggle 里先解包
    mkdir -p /kaggle/working/data
    unzip -q /kaggle/input/so101-kaggle-ab-bplus/so101_ab_bplus.zip -d /kaggle/working/data

    # 2) 预检 + 打印命令（不训练）
    python train_bplus.py --dry-run

    # 3) 正式训练
    python train_bplus.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

EXPECTED_BLOCKS = 157
EXPECTED_FRAMES = 81229

# 三臂口径，仅用于打印对照表
ARMS = [
    ("A  (minrepair)", 157, 81229, 10000),
    ("B' (clean_v2)", 106, 55632, 7000),
    ("B+ (this run)", EXPECTED_BLOCKS, EXPECTED_FRAMES, 10000),
]


def _read_counts(root: Path) -> tuple[int, int]:
    import pyarrow.parquet as pq

    meta_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not meta_files:
        raise SystemExit(f"[错误] {root}/meta/episodes 下没有 parquet")
    blocks = sum(pq.ParquetFile(f).metadata.num_rows for f in meta_files)

    data_files = sorted((root / "data").rglob("*.parquet"))
    frames = sum(pq.ParquetFile(f).metadata.num_rows for f in data_files)
    return blocks, frames


def _check_videos(root: Path) -> None:
    """确认每个 episode 声明的视频文件都在（解包不全时最常见的翻车点）。"""
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    tmpl = info.get("video_path") or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    cams = [k for k, v in (info.get("features") or {}).items() if (v or {}).get("dtype") == "video"]
    meta_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    missing = set()
    for mf in meta_files:
        table = pq.read_table(mf)
        for cam in cams:
            c_idx, c_file = f"videos/{cam}/chunk_index", f"videos/{cam}/file_index"
            if c_idx not in table.column_names:
                missing.add(f"{cam}: 缺列 {c_idx}")
                continue
            for chunk, file_idx in zip(table.column(c_idx).to_pylist(),
                                       table.column(c_file).to_pylist()):
                rel = tmpl.format(video_key=cam, chunk_index=int(chunk), file_index=int(file_idx))
                if not (root / rel).is_file():
                    missing.add(rel)
    if missing:
        for rel in sorted(missing)[:10]:
            print(f"  [缺失] {rel}")
        raise SystemExit(f"[错误] {len(missing)} 个视频文件缺失，解包不完整")


def preflight(root: Path, allow_mismatch: bool) -> None:
    if not root.is_dir():
        raise SystemExit(f"[错误] 数据集目录不存在: {root}\n先 unzip so101_ab_bplus.zip")
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(f"[错误] 缺少 {info_path}")

    blocks, frames = _read_counts(root)
    print(f"数据集: {root}")
    print(f"  实际 {blocks} 块 / {frames} 帧")
    print(f"  预期 {EXPECTED_BLOCKS} 块 / {EXPECTED_FRAMES} 帧（与 A 等量）")
    if blocks != EXPECTED_BLOCKS or frames != EXPECTED_FRAMES:
        msg = "块数或帧数与 A 不等量，B+ 失去对照意义"
        if allow_mismatch:
            print(f"  [警告] {msg}（--allow-mismatch 已放行，但结论不可用于归因）")
        else:
            raise SystemExit(f"[错误] {msg}；确要用请加 --allow-mismatch")

    _check_videos(root)
    print("  视频文件: 全部存在")


def build_command(args) -> list[str]:
    return [
        "lerobot-train",
        "--policy.type=smolvla",
        "--policy.push_to_hub=false",
        "--policy.load_vlm_weights=true",
        "--dataset.video_backend=pyav",
        f"--batch_size={args.batch_size}",
        f"--steps={args.steps}",
        f"--save_freq={args.save_freq}",
        f"--seed={args.seed}",
        f"--num_workers={args.num_workers}",
        f"--log_freq={args.log_freq}",
        "--accelerator.gradient_accumulation.steps=2",
        f"--tolerance_s={args.tolerance}",
        f"--policy.repo_id={args.policy_repo}",
        f"--dataset.repo_id={args.dataset_repo}",
        f"--dataset.root={args.dataset_root}",
        f"--output_dir={args.output_dir}",
        *args.extra,
    ]


def print_arms(steps: int) -> None:
    print("\n三臂口径（同 seed=0 / batch=4 / 累积 2 / pyav / 同 stats）")
    print(f"  {'臂':<18}{'块/集':>7}{'帧数':>10}{'步数':>8}{'epoch':>8}")
    for name, blocks, frames, arm_steps in ARMS:
        n_steps = steps if name.startswith("B+") else arm_steps
        epoch = n_steps * 4 * 2 / frames
        print(f"  {name:<18}{blocks:>7}{frames:>10}{n_steps:>8}{epoch:>8.2f}")
    print("  判读: B+ ≈ A → 数据量解释；B+ ≈ B' → 内容解释（脏数据确有信号）\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="B+ 等量对照臂训练（SmolVLA / lerobot 0.7.0）")
    parser.add_argument("--dataset-root", default="/kaggle/working/data/so101_clean_bplus")
    parser.add_argument("--output-dir", default="/kaggle/working/arm_Bplus")
    parser.add_argument("--steps", type=int, default=10000, help="与 A 同步：约 0.99 epoch")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--save-freq", type=int, default=None, help="默认 = --steps（只留最终 ckpt）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-freq", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=0.01,
                        help="保持 0.01；B+ 视频复用 B' 的零漂移产物，无需放宽")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--policy-repo", default="happyday1223/smolvla-arm-bplus")
    parser.add_argument("--dataset-repo", default="happyday1223/so101_clean_bplus")
    parser.add_argument("--log", default="/kaggle/working/train_Bplus.log")
    parser.add_argument("--dry-run", action="store_true", help="只预检并打印命令")
    parser.add_argument("--allow-mismatch", action="store_true", help="块数/帧数不等量时也放行")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="追加给 lerobot-train 的原始参数（放在最后）")
    args = parser.parse_args()

    if args.save_freq is None:
        args.save_freq = args.steps

    print("=" * 78)
    print("B+ 等量对照臂训练")
    print("=" * 78)
    preflight(Path(args.dataset_root), args.allow_mismatch)
    print_arms(args.steps)

    cmd = build_command(args)
    print("命令：")
    print("  CUDA_VISIBLE_DEVICES={} \\\n  {}".format(args.gpu, " \\\n  ".join(cmd)))
    if args.dry_run:
        if shutil.which("lerobot-train") is None:
            print("\n[提示] 本机没有 lerobot-train（正常，训练在 Kaggle 跑）")
        print("\n[dry-run] 未执行")
        return 0
    if shutil.which("lerobot-train") is None:
        print("[错误] 找不到 lerobot-train；先 pip install 'lerobot[smolvla]==0.7.0'")
        return 2

    env = dict(**__import__("os").environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n开始训练，日志: {log_path}")
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
        rc = proc.wait()

    print(f"\n退出码: {rc}")
    if rc == 0:
        print(f"最终 ckpt: {Path(args.output_dir) / 'checkpoints' / 'last' / 'pretrained_model'}")
        print("下一步: 用 so101_eval_v2 + eval_windows.json 评 320 窗口，"
              "与 A@10000 / B'@007000 同表对比")
    else:
        print(f"失败，先看日志尾部: {log_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
