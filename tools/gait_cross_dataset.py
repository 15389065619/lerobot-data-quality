# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""gait_unit 跨源对照：新数据集的 mad_jump 本底报警率 vs LAFAN1 校准带。

回答的是阈值能不能直接迁移：同一个 k 下，新数据集每千帧×通道的报警率
落在 LAFAN1 同类动作校准值的 ±50% 带内记 in_band，高于记 out_above，
低于记 out_below。

口径（与 reports/gait/lafan1_calibration.json 一致）：
  报警率 = Σflagged / Σ(T×C) × 1000，C 为参与统计的通道数
  主口径 dof-only：只用 29 个 dof_* 关节角通道（与 LAFAN1 骨骼角同质）
  参考口径 all：全部 36 通道（含 root 位置与朝向）

容器 episode 与源 CSV 的对应靠逐行值匹配（float32 逐位相等的连续子序列），
不依赖采样脚本。类别由源 CSV 的路径段映射到 LAFAN1 的 15 个类别；
没有对应类别的只报实测值，不判读。

用法：
    python tools/gait_cross_dataset.py \\
        --container chingmu_subset=data/chingmu_subset \\
        --container classical_dance=data/chingmu_classical_dance \\
        --csv-set dance_full_library="data/chingmu_motiondecode/samples/1.14.Dance_and_Performance" \\
        --source-root data/chingmu_motiondecode/samples \\
        --out reports/gait/cross_dataset_generalization.json

退出码：0 全部容器 episode 都找到了来源；1 有 episode 没匹配上（结果照常写出）；
2 参数或数据错误。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verticals.gait_unit.adapters import load_motiondecode_csv
from verticals.gait_unit.motion import MotionClip
from verticals.gait_unit.qc_rules.channel_rules import rule_mad_jump

# 源 CSV 路径段 → LAFAN1 类别（校准表的键）；路径自顶向下，先命中先算
_CATEGORY_KEYS = (
    ("Dance_and_Performance", "dance"),
    ("High_Dynamic_Movement", "jumps"),
    ("Crawling", "ground"),
    ("Action_Sequences", "multipleActions"),
    ("Weight_Carrying", "walk"),
    ("Gait", "walk"),
)
_ROOT_POS = ("root_pos_x(m)", "root_pos_y(m)", "root_pos_z(m)")


def lafan1_category(source: Path) -> str | None:
    """源 CSV 路径里对得上 LAFAN1 类别的取类别名，对不上返回 None。"""
    for part in source.parts:
        for key, category in _CATEGORY_KEYS:
            if key in part:
                return category
    return None


def source_group(source: Path) -> str:
    """源 CSV 的一级类目名（去掉编号前缀），没有对应类别时按它归组报实测值。"""
    return re.sub(r"^\d+(\.\d+)*\.", "", source.parts[0]).strip()


def _check_layout(names: tuple[str, ...]) -> tuple[int, ...]:
    """确认是 MotionDecode 标准宽表，返回 dof_* 通道的下标。"""
    dof_idx = tuple(i for i, c in enumerate(names) if c.startswith("dof_"))
    if names[:3] != _ROOT_POS or len(dof_idx) != len(names) - 7:
        raise ValueError(f"不是 MotionDecode 标准布局（root_pos×3 + root_rot×4 + dof_*）：{names[:8]}")
    return dof_idx


def _load_csv_index(source_root: Path) -> tuple[tuple[str, ...], list[tuple[Path, np.ndarray]], int]:
    """读入 source_root 下全部 CSV，取第一份的列名做标准布局，统一成 float32 数组。

    返回 (列名, 索引, 列布局不同而被跳过的份数)。
    """
    index: list[tuple[Path, np.ndarray]] = []
    skipped = 0
    names: tuple[str, ...] | None = None
    for path in sorted(source_root.rglob("*.csv")):
        mc = load_motiondecode_csv(path)
        if names is None:
            names = mc.channel_names
            _check_layout(names)
        elif mc.channel_names != names:
            skipped += 1                 # 列布局不同的文件不参与匹配
            continue
        index.append((path.relative_to(source_root), np.ascontiguousarray(mc.channels, dtype=np.float32)))
    if names is None:
        raise ValueError(f"{source_root} 下没有可用的 MotionDecode CSV")
    return names, index, skipped


def _locate(arr: np.ndarray, index: list[tuple[Path, np.ndarray]]) -> tuple[Path | None, int | None]:
    """在 CSV 索引里找 arr 的来源：连续子序列且 float32 逐位相等才算命中。"""
    for path, csv32 in index:
        if len(csv32) < len(arr):
            continue
        head = csv32[: len(csv32) - len(arr) + 1, :3]
        for start in np.flatnonzero((head == arr[0, :3]).all(axis=1)):
            if np.array_equal(csv32[start:start + len(arr)], arr, equal_nan=True):
                return path, int(start)
    return None, None


def _episode_stats(arr: np.ndarray, names: tuple[str, ...], dof_idx: tuple[int, ...],
                   ks: tuple[float, ...], fps: float) -> dict:
    """单个片段在各 k 下的命中数与报警率（dof-only 与 all 两个口径）。"""
    channels = np.asarray(arr, dtype=np.float64)
    all_clip = MotionClip(fps=fps, channel_names=names, channels=channels)
    dof_clip = MotionClip(fps=fps, channel_names=tuple(names[i] for i in dof_idx),
                          channels=channels[:, dof_idx])
    rec = {"T": int(len(channels)), "tj_dof": int(channels.shape[0] * len(dof_idx)),
           "tj_all": int(channels.shape[0] * len(names))}
    for k in ks:
        tag = f"{k:g}"
        for scope, clip, cells in (("dof", dof_clip, rec["tj_dof"]), ("all", all_clip, rec["tj_all"])):
            flagged = sum(f["n_flagged"] for f in rule_mad_jump(clip, k=k))
            rec[f"flagged_{scope}_k{tag}"] = int(flagged)
            rec[f"rate_{scope}_k{tag}"] = round(flagged / cells * 1000.0, 2) if cells else None
    return rec


def _pool(records: list[dict], ks: tuple[float, ...]) -> dict:
    """按「Σ命中 / Σ(T×C)」池化，不平均逐集报警率。"""
    out = {"n_episodes": len(records)}
    for scope in ("dof", "all"):
        cells = sum(r[f"tj_{scope}"] for r in records)
        out[f"rate_{scope}"] = {
            f"{k:g}": (round(sum(r[f"flagged_{scope}_k{k:g}"] for r in records) / cells * 1000.0, 2)
                       if cells else None)
            for k in ks}
    return out


def _verdict(measured: float, reference: float, band: float) -> tuple[list[float], str]:
    lo, hi = reference * (1.0 - band), reference * (1.0 + band)
    if measured > hi:
        return [lo, hi], "out_above"
    if measured < lo:
        return [lo, hi], "out_below"
    return [lo, hi], "in_band"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="gait_unit 跨源对照：新数据集报警率 vs LAFAN1 校准带")
    ap.add_argument("--container", action="append", default=[], metavar="标签=目录",
                    help="LeRobot 容器（MotionDecode 36 通道），可重复")
    ap.add_argument("--csv-set", action="append", default=[], metavar="标签=目录",
                    help="直接按源 CSV 统计的数据集（递归扫描），可重复")
    ap.add_argument("--source-root", required=True, help="源 CSV 根目录，用于容器 episode 的来源匹配")
    ap.add_argument("--calibration", default="reports/gait/lafan1_calibration.json",
                    help="LAFAN1 校准表路径")
    ap.add_argument("--ks", default="6,8,10,12", help="逗号分隔的 k 列表")
    ap.add_argument("--band", type=float, default=0.5, help="校准值的上下浮动比例（默认 0.5）")
    ap.add_argument("--out", required=True, help="结果 JSON 输出路径")
    args = ap.parse_args(argv)

    def _split(items: list[str], what: str) -> list[tuple[str, Path]]:
        out = []
        for item in items:
            if "=" not in item:
                print(f"错误：--{what} 要写成 标签=路径，收到 {item!r}", file=sys.stderr)
                return []
            label, _, path = item.partition("=")
            out.append((label.strip(), Path(path.strip().strip('"'))))
        return out

    containers, csv_sets = _split(args.container, "container"), _split(args.csv_set, "csv-set")
    if not containers and not csv_sets:
        print("错误：至少给一个 --container 或 --csv-set", file=sys.stderr)
        return 2
    ks = tuple(float(x) for x in args.ks.split(",") if x.strip())

    source_root = Path(args.source_root)
    calib_path = Path(args.calibration)
    if not source_root.is_dir() or not calib_path.is_file():
        print(f"错误：{source_root} 或 {calib_path} 不存在", file=sys.stderr)
        return 2
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    # 校准表的 k 键是 str(float)（"6.0"），这里的 k 是 float，对齐一下
    reference = {c: {k: v[str(float(k))] for k in ks} for c, v in calib["categories"].items()}

    try:
        names, index, skipped = _load_csv_index(source_root)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    dof_idx = _check_layout(names)
    print(f"源 CSV 索引 {len(index)} 份（{len(dof_idx)} 个 dof 通道；列布局不同跳过 {skipped} 份）")

    result: dict = {}
    verdicts, unjudged, n_unmatched = [], [], 0
    datasets = [(label, path, "container") for label, path in containers]
    datasets += [(label, path, "csv_set") for label, path in csv_sets]
    for label, path, kind in datasets:
        if kind == "container":
            frames = [pd.read_parquet(p) for p in sorted(path.glob("data/*/*.parquet"))]
            if not frames:
                print(f"错误：{path} 下没有 parquet", file=sys.stderr)
                return 2
            info = path / "meta" / "info.json"
            fps = float(json.loads(info.read_text(encoding="utf-8")).get("fps", 120.0)) if info.is_file() else 120.0
            df = pd.concat(frames, ignore_index=True)
            pieces = [(int(ei), np.stack(ep["observation.state"].to_numpy()))
                      for ei, ep in df.groupby("episode_index", sort=True)]
        else:
            files = sorted(path.rglob("*.csv"))
            if not files:
                print(f"错误：{path} 下没有 CSV", file=sys.stderr)
                return 2
            pieces = []
            for f in files:
                mc = load_motiondecode_csv(f)
                if mc.channel_names == names:
                    pieces.append((len(pieces), mc.channels))
            if len(pieces) < len(files):
                print(f"提示：{path} 下有 {len(files) - len(pieces)} 份 CSV 的列布局与标准不同，未纳入统计")
            fps = 120.0

        episodes, groups = [], {}
        for ei, arr in pieces:
            rec = _episode_stats(arr, names, dof_idx, ks, fps)
            rec["episode"] = ei
            if kind == "container":
                src, start = _locate(np.ascontiguousarray(arr, dtype=np.float32), index)
                if src is None:
                    n_unmatched += 1
                    rec["source"], rec["source_start"] = None, None
                    group = None
                else:
                    rec["source"], rec["source_start"] = src.as_posix(), start
                    group = lafan1_category(src) or source_group(src)
            else:
                src = f.relative_to(path)
                group = lafan1_category(f) or source_group(f)
                rec["source"], rec["source_start"] = (path / src).as_posix(), 0
            rec["group"] = group
            episodes.append(rec)
            groups.setdefault(group, []).append(rec)

        group_rows = []
        for group, recs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            row = {"group": group, "lafan1_category": group if group in reference else None}
            row.update(_pool(recs, ks))
            group_rows.append(row)
            for k in ks:
                measured = row["rate_dof"][f"{k:g}"]
                if row["lafan1_category"] is None or measured is None:
                    continue
                band, verdict = _verdict(measured, reference[group][k], args.band)
                verdicts.append({"dataset": label, "category": group, "k": k, "measured": measured,
                                 "lafan1": reference[group][k], "band": band, "verdict": verdict})
            if row["lafan1_category"] is None:
                unjudged.append({"dataset": label, "group": group, "n_episodes": row["n_episodes"],
                                 "rate_dof": row["rate_dof"]})
        result[label] = {"kind": kind, "n_episodes": len(episodes), "episodes": episodes,
                         "groups": group_rows}
        print(f"{label}（{kind}）：{len(episodes)} 集")
        for row in group_rows:
            print(f"  {row['group']}: {row['rate_dof']}")

    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    result["_provenance"] = {
        "generated_at": date.today().isoformat(),
        "method": ("rule_mad_jump 本底报警率：dof-only(29) 为主口径、all(36) 为参考口径，"
                   f"对比 LAFAN1 校准表 ±{args.band:.0%} 带"),
        "source_mapping": "容器 episode 与源 CSV 逐行值匹配（float32 逐位相等的连续子序列）",
        "note": "报警率 = Σflagged/Σ(T×C)×1000，与 lafan1_calibration.json 同口径",
        "ks": list(ks), "band": args.band,
        "calibration": calib_path.as_posix(),
        "calibration_generated_at": calib.get("_provenance", {}).get("generated_at"),
        "git_base": head.stdout.strip() or None,
        "n_unmatched_episodes": n_unmatched,
    }
    result["verdicts_k_sweep"] = verdicts
    result["unjudged"] = unjudged
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}（未匹配来源的 episode {n_unmatched} 个）")
    return 1 if n_unmatched else 0


if __name__ == "__main__":
    raise SystemExit(main())
