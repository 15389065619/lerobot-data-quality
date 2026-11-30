#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Kaggle 单会话：构建 B+ → 训练 10000 步 → A/B′/B+ 三臂 320 窗口配对评测。

为什么要三臂同会话
    归档里只有 A@10k 与 B′@7k 的**均值**（逐窗口数组未拷回），无法和 B+ 做配对检验。
    本脚本把 A/B′ 的最终权重一起挂进来，在同一进程、同一窗口、同一噪声种子下重算
    三臂逐窗口 loss，配对差值因此可算 SE，结论不再依赖跨会话的均值比较。

输入（全部来自 Kaggle 已挂载数据集）
    /kaggle/input/so101-kaggle-ab-v2/so101_clean_v2      B′ 106 集 / 55,632 帧
    /kaggle/input/so101-kaggle-ab-v2/so101_eval_v2       eval′ 15 集 / 7,553 帧
    /kaggle/input/so101-kaggle-ab-v2/eval_windows.json   320 个冻结窗口
    /kaggle/input/so101-ab-ckpts/arm_A_s1_final          A@10000 权重
    /kaggle/input/so101-ab-ckpts/arm_B2_s1_final         B′@7000 权重

输出
    /kaggle/working/data/so101_clean_bplus               构建出的 B+（157 块 / 81,229 帧）
    /kaggle/working/arm_Bplus/checkpoints/last/...       训练产物
    /kaggle/working/eval_bplus_results.json              三臂逐窗口 loss + 配对统计
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:8.0f}s] {msg}", flush=True)


# --------------------------------------------------------------------- 依赖
def pip_install() -> None:
    if os.environ.get("BPLUS_SKIP_PIP"):
        log("跳过 pip 安装（BPLUS_SKIP_PIP=1）")
        return
    t = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "lerobot[dataset,smolvla]==0.7.0"], check=True)
    log(f"lerobot 安装完成 {time.time() - t:.0f}s")


pip_install()

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

INPUT = Path("/kaggle/input")


def _first(patterns: list[str]) -> Path | None:
    """按优先级在 /kaggle/input 里找第一个匹配项。

    Kaggle 的挂载前缀随上传方式变化（/kaggle/input/<slug>/ 与
    /kaggle/input/datasets/<user>/<slug>/ 都出现过），写死路径一定会在某一侧翻车，
    所以统一做一次探测，并在失败时打印目录结构。
    """
    for pat in patterns:
        hits = sorted(INPUT.glob(pat))
        if hits:
            return hits[0]
    return None


_src_info = _first(["*/so101_clean_v2/meta/info.json",
                    "*/*/so101_clean_v2/meta/info.json",
                    "**/so101_clean_v2/meta/info.json"])
_eval_info = _first(["*/so101_eval_v2/meta/info.json",
                     "*/*/so101_eval_v2/meta/info.json",
                     "**/so101_eval_v2/meta/info.json"])
_windows = _first(["*/eval_windows.json", "*/*/eval_windows.json", "**/eval_windows.json"])
_ckpt_a = _first(["*/arm_A_s1_final/config.json", "**/arm_A_s1_final/config.json"])

if _src_info is None or _eval_info is None or _windows is None or _ckpt_a is None:
    log("挂载目录结构:")
    for p in sorted(INPUT.iterdir()):
        log(f"  {p}/ -> {[q.name for q in sorted(p.iterdir())][:8]}")
    raise SystemExit(f"数据集定位失败: src={_src_info} eval={_eval_info} "
                     f"windows={_windows} ckpt={_ckpt_a}")

SRC = _src_info.parent.parent           # .../so101_clean_v2
EVAL_DS = _eval_info.parent.parent      # .../so101_eval_v2
WINDOWS_JSON = _windows
CKPTS = _ckpt_a.parent.parent           # .../<dataset>/ 内含 arm_A_s1_final
DST = Path("/kaggle/working/data/so101_clean_bplus")
WORK = Path("/kaggle/working")
log(f"定位: SRC={SRC}")
log(f"      EVAL_DS={EVAL_DS}")
log(f"      WINDOWS={WINDOWS_JSON}")
log(f"      CKPTS={CKPTS}")
ARM_BPLUS = WORK / "arm_Bplus"
OUT_JSON = WORK / "eval_bplus_results.json"

TARGET_BLOCKS = 157
TARGET_FRAMES = 81229
MAX_ROWS_PER_FILE = 12000
SEARCH_SEED = 0
STEPS = 10000
H = 50
FPS = 30.0


# =========================================================== 1. 构建 B+
def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _read_meta(root: Path) -> tuple[pa.Table, list[dict]]:
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    table = pa.concat_tables([pq.read_table(f) for f in files], promote_options="permissive")
    return table, sorted(table.to_pylist(), key=lambda r: int(r["episode_index"]))


def _replace(table: pa.Table, name: str, values) -> pa.Table:
    idx = table.schema.get_field_index(name)
    return table.set_column(idx, name, pa.array(values, type=table.schema.field(name).type))


def choose_duplicates(lengths: dict[int, int], need_blocks: int, target: int) -> list[int]:
    eps = np.array(sorted(lengths), dtype=np.int64)
    lens = np.array([lengths[int(e)] for e in eps], dtype=np.int64)
    rng = np.random.default_rng(SEARCH_SEED)
    best_idx, best_diff = None, None
    for _ in range(60):
        idx = rng.integers(0, len(eps), size=(100_000, need_blocks))
        diff = np.abs(lens[idx].sum(axis=1) - target)
        j = int(diff.argmin())
        if best_diff is None or diff[j] < best_diff:
            best_idx, best_diff = idx[j].copy(), int(diff[j])
        if best_diff == 0:
            break
    if best_diff != 0:
        raise SystemExit(f"选块帧数差 {best_diff}，无法精确等量")
    return sorted(int(eps[i]) for i in best_idx)


def build_bplus() -> dict:
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    info = json.loads((SRC / "meta" / "info.json").read_text(encoding="utf-8"))
    meta_table, src_rows = _read_meta(SRC)
    lengths = {int(r["episode_index"]): int(r["length"]) for r in src_rows}
    src_frames, src_blocks = sum(lengths.values()), len(lengths)
    log(f"源 B′ {src_blocks} 集 / {src_frames} 帧")

    need_blocks = TARGET_BLOCKS - src_blocks
    need_frames = TARGET_FRAMES - src_frames
    chosen = choose_duplicates(lengths, need_blocks, need_frames)
    log(f"选块 {len(chosen)} 块 / {sum(lengths[e] for e in chosen)} 帧（目标 {need_frames}）")

    for item in (SRC / "meta").iterdir():
        if item.name not in {"episodes", "info.json"}:
            _copy(item, DST / "meta" / item.name)
    for f in sorted((SRC / "videos").rglob("*")):
        if f.is_file():
            _copy(f, DST / f.relative_to(SRC))
    src_data = sorted((SRC / "data").rglob("*.parquet"))
    for f in src_data:
        _copy(f, DST / f.relative_to(SRC))
    log(f"视频/数据复制完成 {time.time() - T0:.0f}s")

    tmpl = info.get("data_path") or "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    all_data = pa.concat_tables([pq.read_table(f) for f in src_data], promote_options="permissive")
    next_file = len(src_data)
    rows_in_file = 0
    buffers: dict[int, list[pa.Table]] = {}
    meta_rows = [dict(r) for r in src_rows]
    running = src_frames

    for offset, src_ep in enumerate(chosen):
        new_ep = src_blocks + offset
        sub = all_data.filter(pc.equal(all_data["episode_index"], src_ep))
        sub = sub.take(pc.sort_indices(sub, sort_keys=[("frame_index", "ascending")]))
        n = sub.num_rows
        if n != lengths[src_ep]:
            raise SystemExit(f"ep{src_ep} 行数 {n} != meta.length {lengths[src_ep]}")
        if rows_in_file and rows_in_file + n > MAX_ROWS_PER_FILE:
            next_file += 1
            rows_in_file = 0
        rows_in_file += n
        block = _replace(sub, "episode_index", [new_ep] * n)
        block = _replace(block, "index", list(range(running, running + n)))
        buffers.setdefault(next_file, []).append(block)

        row = dict(src_rows[src_ep])
        delta = running - int(row["dataset_from_index"])
        row["episode_index"] = new_ep
        row["data/chunk_index"] = 0
        row["data/file_index"] = next_file
        row["dataset_from_index"] = running
        row["dataset_to_index"] = running + n
        row["meta/episodes/chunk_index"] = 0
        row["meta/episodes/file_index"] = 0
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
        path = DST / tmpl.format(chunk_index=0, file_index=file_index)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(parts), path)

    meta_rows.sort(key=lambda r: int(r["episode_index"]))
    meta_out = DST / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(meta_rows, schema=meta_table.schema), meta_out)

    new_info = dict(info)
    new_info["total_episodes"] = len(meta_rows)
    new_info["total_frames"] = running
    new_info["splits"] = {"train": f"0:{len(meta_rows)}"}
    (DST / "meta" / "info.json").write_text(
        json.dumps(new_info, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    log(f"B+ 写出 {len(meta_rows)} 块 / {running} 帧")
    return verify_bplus(running, len(meta_rows))


def verify_bplus(frames: int, blocks: int) -> dict:
    data_files = sorted((DST / "data").rglob("*.parquet"))
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in data_files)
    idx = np.concatenate([
        np.asarray(pq.read_table(f, columns=["index"]).column("index").to_pylist(), dtype=np.int64)
        for f in data_files])
    meta_table, meta_rows = _read_meta(DST)
    froms = [int(r["dataset_from_index"]) for r in meta_rows]
    tos = [int(r["dataset_to_index"]) for r in meta_rows]
    info = json.loads((DST / "meta" / "info.json").read_text(encoding="utf-8"))

    checks = {
        "blocks": len(meta_rows) == blocks == TARGET_BLOCKS,
        "data_rows": rows == frames == TARGET_FRAMES,
        "index_contiguous": bool(np.array_equal(idx, np.arange(rows))),
        "offsets_contiguous": froms == [0] + tos[:-1] and tos[-1] == frames,
        "info_consistent": int(info["total_episodes"]) == blocks and int(info["total_frames"]) == frames,
        "episode_ids": [int(r["episode_index"]) for r in meta_rows] == list(range(blocks)),
    }
    if not all(checks.values()):
        raise SystemExit(f"B+ 校验失败: {checks}")
    log(f"B+ 校验通过: {blocks} 块 / {rows} 帧")
    return {"blocks": blocks, "frames": rows, "checks": checks}


# =========================================================== 2. 训练
def train() -> None:
    if (ARM_BPLUS / "checkpoints" / "last" / "pretrained_model").is_dir():
        log("检测到已完成 ckpt，跳过训练")
        return
    cmd = [
        "lerobot-train",
        "--policy.type=smolvla",
        "--policy.push_to_hub=false",
        "--policy.load_vlm_weights=true",
        "--dataset.video_backend=pyav",
        "--batch_size=4",
        f"--steps={STEPS}",
        f"--save_freq={STEPS}",
        "--seed=0",
        "--num_workers=2",
        "--log_freq=50",
        "--accelerator.gradient_accumulation.steps=2",
        "--tolerance_s=0.01",
        "--policy.repo_id=happyday1223/smolvla-arm-bplus",
        "--dataset.repo_id=happyday1223/so101_clean_bplus",
        f"--dataset.root={DST}",
        f"--output_dir={ARM_BPLUS}",
    ]
    log("训练命令: " + " ".join(cmd))
    logf = WORK / "train_Bplus.log"
    with logf.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            fh.write(line)
            if any(k in line for k in ("step", "loss", "Error", "error", "Traceback")):
                sys.stdout.write(line)
        rc = proc.wait()
    log(f"训练退出码 {rc}，日志 {logf}")
    if rc != 0:
        raise SystemExit(f"训练失败 rc={rc}，末尾日志:\n" +
                         "\n".join(logf.read_text(errors="replace").splitlines()[-30:]))


# =========================================================== 3. 三臂配对评测
def evaluate() -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"评测设备 {device}")

    windows = json.loads(WINDOWS_JSON.read_text(encoding="utf-8"))["windows"]
    ds = LeRobotDataset(repo_id="happyday1223/so101_eval", root=str(EVAL_DS),
                        video_backend="pyav", tolerance_s=0.01,
                        delta_timestamps={"action": [i / FPS for i in range(H)]})
    epcol = [int(e) for e in ds.hf_dataset["episode_index"]]
    starts: dict[int, int] = {}
    for i, e in enumerate(epcol):
        starts.setdefault(e, i)
    gidx = [starts[w["episode_index"]] + w["start_frame"] for w in windows]
    log(f"窗口 {len(gidx)} 个；开始构建缓存")

    cache = []
    for k, gi in enumerate(gidx):
        cache.append(ds[gi])
        if (k + 1) % 40 == 0:
            log(f"缓存 {k + 1}/{len(gidx)}")

    def to_float(o) -> float:
        if isinstance(o, dict):
            for key in ("loss", "total_loss", "l"):
                if key in o:
                    return float(o[key])
            raise KeyError(list(o.keys()))
        if isinstance(o, (tuple, list)):
            return to_float(o[0])
        if torch.is_tensor(o):
            return float(o.reshape(-1)[0]) if o.numel() == 1 else float(o.float().mean())
        return float(o)

    arms = {
        "A": CKPTS / "arm_A_s1_final",
        "B2": CKPTS / "arm_B2_s1_final",
        "Bplus": ARM_BPLUS / "checkpoints" / "last" / "pretrained_model",
    }
    losses: dict[str, list[float]] = {}
    for name, ck in arms.items():
        if not Path(ck).is_dir():
            raise SystemExit(f"缺少权重: {ck}")
        t = time.time()
        pol = SmolVLAPolicy.from_pretrained(str(ck))
        pol.eval()
        pol.to(device)
        pre, _post = make_pre_post_processors(pol.config, str(ck))
        out = []
        with torch.no_grad():
            for bi, item in enumerate(cache):
                batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in item.items()}
                r = pre(batch)
                batch = r[0] if isinstance(r, (tuple, list)) else r
                batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                torch.manual_seed(bi)
                out.append(to_float(pol(batch)))
        losses[name] = out
        log(f"{name} 评测完成 {len(out)} 窗口 / {time.time() - t:.0f}s / mean {np.mean(out):.5f}")
        del pol
        torch.cuda.empty_cache()

    res = {"windows": windows, "horizon": H, "steps": STEPS, "losses": losses}
    summary = {}
    a = np.asarray(losses["A"])
    b2 = np.asarray(losses["B2"])
    bp = np.asarray(losses["Bplus"])
    for label, x, y in (("A-B2", a, b2), ("A-Bplus", a, bp), ("Bplus-B2", bp, b2)):
        d = x - y
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        summary[label] = {
            "mean_x": float(x.mean()), "mean_y": float(y.mean()),
            "diff": float(d.mean()), "se": se,
            "t": float(d.mean() / se) if se > 0 else None,
        }
    summary["Bplus_mean"] = float(bp.mean())
    summary["Bplus_se"] = float(bp.std(ddof=1) / np.sqrt(len(bp)))
    res["summary"] = summary
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")

    log("=== 三臂 320 窗口配对结果 ===")
    log(f"A      mean {a.mean():.5f}")
    log(f"B′     mean {b2.mean():.5f}")
    log(f"B+     mean {bp.mean():.5f}  (SE {summary['Bplus_se']:.5f})")
    for label in ("A-B2", "A-Bplus", "Bplus-B2"):
        s = summary[label]
        log(f"{label:<10} diff {s['diff']:+.5f}  SE {s['se']:.5f}  t {s['t']:+.2f}")
    log(f"结果已写 {OUT_JSON}")
    return res


# =========================================================== main
def main() -> int:
    log("=" * 70)
    log("B+ 等量对照实验：构建 → 训练 → 三臂配对评测")
    log("=" * 70)
    build = build_bplus()
    train()
    res = evaluate()
    (WORK / "bplus_run_summary.json").write_text(json.dumps({
        "build": build,
        "steps": STEPS,
        "summary": res["summary"],
        "elapsed_sec": round(time.time() - T0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"全部完成，总耗时 {(time.time() - T0) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
