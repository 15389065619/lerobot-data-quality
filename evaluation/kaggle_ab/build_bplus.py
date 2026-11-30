#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""构建 B+ 等量对照臂数据集（so101_clean_bplus）。

要回答的问题
    A 赢 B′，到底是「脏数据里有信号」还是「A 单纯数据多 46%」？
    现有三臂无法区分，因为数据量和数据内容同时变化：

        A   157 块 / 81,229 帧   106 好块 + 51 脏块
        B′  106 集 / 55,632 帧   只留好集
        B+  157 块 / 81,229 帧   106 好集 + 51 块**好集重复采样**

    B+ 与 A 块数、帧数完全一致，唯一差别是那 51 块的内容（好集副本 vs 脏块）。
    判读：B+ ≈ A → 数据量解释；B+ ≈ B′ → 内容解释（脏数据确有信号）。

实现要点（零视频拷贝，秒级完成）
    1. 视频整树硬链接：重复块直接复用源 episode 的 (chunk,file,from,to)，
       同一段画面被两个 episode_index 引用，视频字节零增长。
    2. data/*.parquet 原文件也硬链接，重复块另写 file-010 起的新分片，
       只新增约 25.6k 行。
    3. meta/stats.json 与 tasks.parquet 原样复制：归一化口径必须与 A/B′ 字节一致，
       否则 loss 不可比（这是 apply_stats_fixed.py 立下的约定）。
    4. 选块用固定种子搜索，使 51 块帧数之和精确等于 81,229 − 55,632 = 25,597。

用法
    python evaluation/kaggle_ab/build_bplus.py            # 构建 + 校验
    python evaluation/kaggle_ab/build_bplus.py --zip      # 额外打包上传件
    python evaluation/kaggle_ab/build_bplus.py --dry-run  # 只打印选块方案
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from common import EVAL_EPISODES_JSON, EVAL_WINDOWS_JSON, OUT, dump_json, ensure_repo_on_path  # noqa: E402

ensure_repo_on_path()

from export_clean_dataset import _verify_export  # noqa: E402

SRC = OUT / "so101_clean_v2"          # B′：106 集 / 55,632 帧
DS_A = OUT / "so101_minrepair"        # A：157 块 / 81,229 帧（对照目标）
DST = OUT / "so101_clean_bplus"
ZIP_DIR = OUT.parent / "kaggle_upload_bplus"
ZIP_NAME = "so101_ab_bplus.zip"

N_EXTRA_BLOCKS = 51
MAX_ROWS_PER_FILE = 12000             # 单分片行数上限（与 B′ 的 ~5.5k~12k 同量级）
SEARCH_SEED = 0


# --------------------------------------------------------------------------- 工具
def _link_file(src: Path, dst: Path) -> None:
    """硬链接优先（同盘零拷贝），失败退回复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_meta(src: Path, dst: Path) -> None:
    """meta 下的小文件一律复制：硬链接会让「就地修改产物」静默改掉源数据集。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def _read_meta(root: Path) -> tuple[pa.Table, list[dict]]:
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"[错误] {root} 下没有 meta/episodes/*.parquet")
    table = pa.concat_tables([pq.read_table(f) for f in files], promote_options="permissive")
    rows = sorted(table.to_pylist(), key=lambda r: int(r["episode_index"]))
    return table, rows


def _read_all_data(root: Path) -> pa.Table:
    """把全部分片读成一张表（5.5 万行 × 12 个 float，内存可忽略）。"""
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"[错误] {root} 下没有 data/*.parquet")
    return pa.concat_tables([pq.read_table(f) for f in files], promote_options="permissive")


def _episode_rows(table: pa.Table, ep: int) -> pa.Table:
    """取单集行并按 frame_index 升序，保证重复块内部顺序与源一致。"""
    sub = table.filter(pc.equal(table["episode_index"], ep))
    order = pc.sort_indices(sub, sort_keys=[("frame_index", "ascending")])
    return sub.take(order)


def _replace_column(table: pa.Table, name: str, values) -> pa.Table:
    idx = table.schema.get_field_index(name)
    if idx < 0:
        raise SystemExit(f"[错误] data parquet 缺少列 {name}")
    return table.set_column(idx, name, pa.array(values, type=table.schema.field(name).type))


# ----------------------------------------------------------------------- 选块方案
def choose_duplicates(lengths: dict[int, int], need_blocks: int, target_frames: int,
                      seed: int = SEARCH_SEED) -> tuple[list[int], int, int]:
    """从好集里可重复地抽 need_blocks 块，使帧数之和最接近 target_frames。

    返回 (选中的源 episode 列表, 实际帧数之和, 与目标的差值)。
    """
    eps = np.array(sorted(lengths), dtype=np.int64)
    lens = np.array([lengths[int(e)] for e in eps], dtype=np.int64)
    rng = np.random.default_rng(seed)

    best_idx = None
    best_diff = None
    batch = 100_000
    for _ in range(60):
        idx = rng.integers(0, len(eps), size=(batch, need_blocks))
        sums = lens[idx].sum(axis=1)
        diff = np.abs(sums - target_frames)
        j = int(diff.argmin())
        if best_diff is None or diff[j] < best_diff:
            best_diff = int(diff[j])
            best_idx = idx[j].copy()
        if best_diff == 0:
            break

    chosen = [int(eps[i]) for i in best_idx]
    total = int(sum(lengths[e] for e in chosen))
    return chosen, total, abs(total - target_frames)


# --------------------------------------------------------------------------- 构建
def build(force: bool = False, allow_diff: int = 0) -> dict:
    t0 = time.time()
    if not SRC.is_dir():
        raise SystemExit(f"[错误] 源数据集不存在: {SRC}")

    info = json.loads((SRC / "meta" / "info.json").read_text(encoding="utf-8"))
    src_meta_table, src_meta_rows = _read_meta(SRC)
    src_lengths = {int(r["episode_index"]): int(r["length"]) for r in src_meta_rows}
    src_frames = sum(src_lengths.values())
    src_blocks = len(src_lengths)
    print(f"源 B′: {src_blocks} 集 / {src_frames} 帧  ({SRC.name})")
    # 本脚本用 episode_index 直接定位源 meta 行，新编号也按 src_blocks + offset 推：
    # 编号必须稠密 0..N-1，否则会拿错行拼出错误视频窗口，宁可直接失败。
    if sorted(src_lengths) != list(range(src_blocks)):
        raise SystemExit("[错误] 源数据集 episode_index 非连续 0..N-1，需先规范化编号再构建 B+")

    # 目标取自 A 的真实 meta，不写死常量
    a_meta_table, a_meta_rows = _read_meta(DS_A) if DS_A.is_dir() else (None, None)
    if a_meta_rows:
        target_frames = sum(int(r["length"]) for r in a_meta_rows)
        target_blocks = len(a_meta_rows)
    else:
        target_frames, target_blocks = 81229, 157
        print("[警告] 未找到 A 组，使用 A 的已知口径 157 块 / 81,229 帧")
    print(f"目标 A: {target_blocks} 块 / {target_frames} 帧")

    need_blocks = target_blocks - src_blocks
    need_frames = target_frames - src_frames
    if need_blocks != N_EXTRA_BLOCKS:
        print(f"[警告] 需要补 {need_blocks} 块（预期 {N_EXTRA_BLOCKS}），按实际值继续")
    if need_blocks <= 0 or need_frames <= 0:
        raise SystemExit("[错误] 源数据已不小于 A，B+ 失去对照意义")

    chosen, chosen_frames, diff = choose_duplicates(src_lengths, need_blocks, need_frames)
    print(f"选块: {need_blocks} 块 / {chosen_frames} 帧 / 目标 {need_frames} 帧 / 差 {diff} 帧")
    if diff > allow_diff:
        raise SystemExit(
            f"[错误] 选块帧数差 {diff} > 允许值 {allow_diff}；"
            f"可加 --allow-diff-frames 放宽，但必须如实记录到 manifest"
        )
    # 重复块按源 episode 升序排列，输出顺序与选块随机顺序解耦，便于复现与阅读
    chosen = sorted(chosen)

    if DST.exists():
        if not force:
            raise SystemExit(f"[错误] {DST} 已存在；加 --force 覆盖")
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    # 1) meta 原样复制（tasks / stats / 其它留痕），episodes 与 info 稍后重写
    for item in (SRC / "meta").iterdir():
        if item.name in {"episodes", "info.json"}:
            continue
        _copy_meta(item, DST / "meta" / item.name)

    # 2) 视频整树硬链接（重复块复用同一窗口，视频字节零增长）
    n_videos = 0
    for f in sorted((SRC / "videos").rglob("*")):
        if f.is_file():
            _link_file(f, DST / f.relative_to(SRC))
            n_videos += 1
    print(f"视频硬链接: {n_videos} 个文件")

    # 3) 原 data 分片硬链接，重复块写新分片
    src_data_files = sorted((SRC / "data").rglob("*.parquet"))
    data_path_tmpl = info.get("data_path") or "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    for f in src_data_files:
        _link_file(f, DST / f.relative_to(SRC))
    next_file_index = len(src_data_files)          # 0..9 -> 从 010 开始

    all_data = _read_all_data(SRC)
    # 源集编号 → meta 行：显式建映射，不依赖列表下标与编号对齐
    src_row_by_ep = {int(r["episode_index"]): r for r in src_meta_rows}

    buffers: dict[int, list[pa.Table]] = {}
    rows_in_file = 0
    file_of_block: dict[int, int] = {}
    meta_rows: list[dict] = [copy.deepcopy(r) for r in src_meta_rows]
    running = src_frames

    for offset, src_ep in enumerate(chosen):
        new_ep = src_blocks + offset
        sub = _episode_rows(all_data, src_ep)
        n = sub.num_rows
        if n != src_lengths[src_ep]:
            raise SystemExit(f"[错误] ep{src_ep} 实际 {n} 行与 meta.length 不符")

        if rows_in_file and rows_in_file + n > MAX_ROWS_PER_FILE:
            next_file_index += 1
            rows_in_file = 0
        file_of_block[new_ep] = next_file_index
        rows_in_file += n

        block = _replace_column(sub, "episode_index", [new_ep] * n)
        block = _replace_column(block, "index", list(range(running, running + n)))
        buffers.setdefault(next_file_index, []).append(block)

        src_row = src_row_by_ep[src_ep]
        row = copy.deepcopy(src_row)
        old_from = int(row["dataset_from_index"])
        delta = running - old_from
        row["episode_index"] = new_ep
        row["data/chunk_index"] = 0
        row["data/file_index"] = next_file_index
        row["dataset_from_index"] = running
        row["dataset_to_index"] = running + n
        row["meta/episodes/chunk_index"] = 0
        row["meta/episodes/file_index"] = 0
        # index 统计整体平移；episode_index 统计改为新编号
        for key in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99"):
            col = f"stats/index/{key}"
            if col in row:
                row[col] = [float(row[col][0]) + delta]
        for key in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99"):
            col = f"stats/episode_index/{key}"
            if col in row:
                row[col] = [float(new_ep)]
        if "stats/episode_index/std" in row:
            row["stats/episode_index/std"] = [0.0]
        if "stats/episode_index/count" in row:
            row["stats/episode_index/count"] = [n]
        meta_rows.append(row)
        running += n

    for file_index, parts in sorted(buffers.items()):
        rel = data_path_tmpl.format(chunk_index=0, file_index=file_index)
        path = DST / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(parts), path)
    print(f"新增数据分片: {len(buffers)} 个（file-{min(buffers):03d}..file-{max(buffers):03d}）")

    # 4) 重写 meta/episodes
    meta_out = DST / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_rows.sort(key=lambda r: int(r["episode_index"]))
    pq.write_table(pa.Table.from_pylist(meta_rows, schema=src_meta_table.schema), meta_out)

    # 5) 重写 info.json
    new_info = dict(info)
    new_info["total_episodes"] = len(meta_rows)
    new_info["total_frames"] = running
    new_info["splits"] = {"train": f"0:{len(meta_rows)}"}
    (DST / "meta" / "info.json").write_text(
        json.dumps(new_info, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    print(f"写出: {len(meta_rows)} 块 / {running} 帧 / {elapsed:.1f}s")

    ok, verification = _verify_export(DST)
    print(f"结构校验: {'通过' if ok else '未通过'} -> {verification}")
    if not ok:
        for msg in verification.get("issues", [])[:10]:
            print(f"  [校验] {msg}")
        raise SystemExit("[错误] B+ 结构校验未通过")

    manifest = {
        "dataset": DST.name,
        "source": str(SRC),
        "purpose": "等量对照：把 data volume 与 data content 解耦",
        "arms": {"A": {"blocks": target_blocks, "frames": target_frames},
                 "B": {"blocks": src_blocks, "frames": src_frames},
                 "Bplus": {"blocks": len(meta_rows), "frames": running}},
        "duplicated_sources": chosen,
        "duplicate_frames": chosen_frames,
        "frame_diff_vs_A": running - target_frames,
        "search_seed": SEARCH_SEED,
        "verification": verification,
        "elapsed_sec": round(elapsed, 1),
        "notes": [
            "重复块复用源 episode 的视频窗口（同一 mp4、同一 from/to），视频字节零新增",
            "meta/stats.json 与源 B′ 字节一致，归一化口径与 A/B′ 相同，loss 可直接比",
            "重复块为可重复抽样的好集副本，权重 2x；A 的 51 块为脏数据，权重 1x",
        ],
    }
    dump_json(OUT / "build_manifest_bplus.json", manifest)
    print(f"manifest: {OUT / 'build_manifest_bplus.json'}")
    return manifest


# --------------------------------------------------------------------------- 打包
def pack_zip() -> Path:
    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    dst = ZIP_DIR / ZIP_NAME
    if dst.exists():
        dst.unlink()
    entries = sorted(p for p in DST.rglob("*") if p.is_file())
    entries += [EVAL_EPISODES_JSON, EVAL_WINDOWS_JSON]
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for path in entries:
            zf.write(path, path.relative_to(OUT).as_posix())
    meta = {
        "title": "SO101 Kaggle A/B B+ arm",
        "id": "happyday1223/so101-kaggle-ab-bplus",
        "licenses": [{"name": "CC0-1.0"}],
        "subtitle": "等量对照臂 B+：106 好集 + 51 块好集重复采样 = 157 块 / 81,229 帧",
        "description": (
            "用于分离「丢 29 集的代价」与「数据量差异」。B+ 的块数与帧数与 A 完全一致，"
            "但那 51 块是好集副本而非脏数据。\n\n"
            "```bash\nmkdir -p /kaggle/working/data\n"
            "unzip -q /kaggle/input/so101-kaggle-ab-bplus/so101_ab_bplus.zip "
            "-d /kaggle/working/data\n```\n"
        ),
        "keywords": ["robotics", "lerobot", "smolvla", "data quality"],
    }
    (ZIP_DIR / "dataset-metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"zip: {dst} ({dst.stat().st_size / 1024 ** 3:.3f} GB)")
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 B+ 等量对照臂数据集")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出目录")
    parser.add_argument("--zip", action="store_true", help="构建后打包成 Kaggle 上传件")
    parser.add_argument("--dry-run", action="store_true", help="只打印选块方案，不写盘")
    parser.add_argument("--allow-diff-frames", type=int, default=0,
                        help="允许选块帧数与目标 A 的最大偏差（默认 0，必须精确等量）")
    args = parser.parse_args()

    if args.dry_run:
        _, rows = _read_meta(SRC)
        lengths = {int(r["episode_index"]): int(r["length"]) for r in rows}
        _, a_rows = _read_meta(DS_A)
        target = sum(int(r["length"]) for r in a_rows) - sum(lengths.values())
        chosen, total, diff = choose_duplicates(lengths, len(a_rows) - len(rows), target)
        print(f"源 {len(rows)} 集 / {sum(lengths.values())} 帧")
        print(f"需补 {len(a_rows) - len(rows)} 块 / {target} 帧；选出 {total} 帧，差 {diff}")
        print(f"选块（源 episode）: {sorted(chosen)}")
        return 0

    build(force=args.force, allow_diff=args.allow_diff_frames)
    if args.zip:
        pack_zip()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
