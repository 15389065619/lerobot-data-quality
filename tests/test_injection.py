"""缺陷注入回归：9 类点云缺陷 → 处置档位 + 数据不变量。

上一轮那两个 bug（30% 重复点被连带误报时间跳变、整帧 0.5 m 刚体漂移被当成
可修复）都是靠手工注入发现的，修好之后没有防线。这里把注入固化成用例：
每个场景一个数据集，只注入一帧，断言「命中哪些规则」「落到哪一档」
「清洗后数据变成什么样」，防止规则之间再次互相污染。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.config import load_config
from pipeline.pointcloud import clean_pointclouds, decide, validate_pointcloud_dataset

N = 256          # 256×6 超过 loader 的「重型特征」阈值，点云阶段才会识别
DIM = 6
FEATURE = "observation.environment_state"
INJECTED = 6     # 注入帧的位置：前面 6 帧干净，用来提供「上一帧」上下文


def _cloud(seed: int) -> np.ndarray:
    """平面抖动点云（远看点云在 2.5×1-NN 下没有离群点）。"""
    rng = np.random.default_rng(seed)
    side = int(np.sqrt(N))
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    xyz = np.stack([xs.ravel(), ys.ravel(), np.zeros(N)], axis=1).astype(np.float32) * 0.05
    xyz += rng.normal(0, 0.004, size=xyz.shape).astype(np.float32)
    return np.concatenate([xyz, rng.uniform(0.2, 0.9, size=(N, 3)).astype(np.float32)], axis=1)


def _write_dataset(root: Path, frames: list[np.ndarray]) -> Path:
    """最小 LeRobot v3 数据集：单 episode、只含点云 + 索引列。"""
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    n = len(frames)
    field = pa.field(
        FEATURE, pa.list_(pa.list_(pa.float32())),
        metadata={
            b"ARROW:extension:name": b"datasets.features.features.Array2DExtensionType",
            b"ARROW:extension:metadata": json.dumps([[N, DIM], "float32"]).encode(),
        },
    )
    table = pa.table({
        FEATURE: pa.array([f.astype(np.float32).tolist() for f in frames], type=field.type),
        "timestamp": pa.array(np.arange(n, dtype=np.float32) / 30.0),
        "frame_index": pa.array(np.arange(n, dtype=np.int64)),
        "episode_index": pa.array(np.zeros(n, dtype=np.int64)),
        "index": pa.array(np.arange(n, dtype=np.int64)),
        "task_index": pa.array(np.zeros(n, dtype=np.int64)),
    })
    schema = table.schema.set(table.schema.get_field_index(FEATURE), field)
    pq.write_table(table.cast(schema), root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist([{
        "episode_index": 0, "length": n, "tasks": ["pick cube"],
        "dataset_from_index": 0, "dataset_to_index": n,
    }]), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"task_index": pa.array([0], type=pa.int64()),
                             "task": pa.array(["pick cube"])}), root / "meta" / "tasks.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "robot_type": "pc_test_robot",
        "total_episodes": 1, "total_frames": n, "total_tasks": 1,
        "chunks_size": 1000, "fps": 30, "splits": {"train": "0:1"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            FEATURE: {"dtype": "float32", "shape": [N, DIM]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }), encoding="utf-8")
    (root / "meta" / "stats.json").write_text(json.dumps({
        FEATURE: {"count": n, "mean": [0.0] * DIM, "std": [1.0] * DIM,
                  "min": [-1.0] * DIM, "max": [1.0] * DIM},
    }), encoding="utf-8")
    return root


def _build(tmp_path: Path, injected: np.ndarray) -> tuple[Path, list[np.ndarray]]:
    """6 干净帧 + 1 注入帧 + 6 干净帧：前后都有上下文，才能测到时序规则。"""
    frames = [_cloud(seed=i) for i in range(INJECTED)]
    frames.append(injected)
    frames += [_cloud(seed=100 + i) for i in range(6)]
    return _write_dataset(tmp_path / "ds", frames), frames


def _run(tmp_path: Path, injected: np.ndarray):
    root, frames = _build(tmp_path, injected)
    validation = validate_pointcloud_dataset(root, load_config())
    decisions = decide(validation)
    return root, frames, validation, decisions


def _cells(root: Path) -> np.ndarray:
    cells = pq.read_table(root / "data" / "chunk-000" / "file-000.parquet",
                          columns=[FEATURE]).column(FEATURE).to_pylist()
    return np.asarray([np.asarray(c, dtype=np.float32) for c in cells])


def _clean(root: Path, validation, decisions, tmp_path: Path):
    result = clean_pointclouds(root, validation, decisions, tmp_path / "out")
    assert result.success and result.verification.get("ok"), result.verification
    cells = _cells(Path(result.output_root))
    # 每个注入场景都要守住定长契约：行数不变、每帧 N 点、无非有限值
    assert cells.shape == (validation.total_frames, N, DIM), cells.shape
    assert np.isfinite(cells).all()
    return result, cells


# 9 类注入
def test_inject_duplicate_is_not_temporal(tmp_path: Path):
    """30% 重复点：只该判重复，且不能把下一帧（干净）带成时间跳变。"""
    injected = _cloud(7)
    injected[1::4] = injected[0::4]          # 25% 复制：密度变了，位置没变

    root, _frames, validation, decisions = _run(tmp_path, injected)
    reasons = set(validation.results[(0, INJECTED)].reasons)
    assert "pc_duplicate" in reasons
    assert "pc_temporal_jump" not in reasons, f"重复点被误判为位移: {reasons}"
    assert decisions[(0, INJECTED)].disposition == "repair"
    # bug1 回归点：重复帧不污染下一帧
    assert validation.results[(0, INJECTED + 1)].reasons == []


def test_inject_rigid_shift_goes_review(tmp_path: Path):
    """整帧平移 0.5 m（坐标系漂移）：必须 review，且数据一个点都不能改。"""
    injected = _cloud(7)
    injected[:, :3] += 0.5

    root, frames, validation, decisions = _run(tmp_path, injected)
    hit = set(validation.results[(0, INJECTED)].reasons)
    assert "pc_temporal_jump" in hit, f"刚体漂移没被时序规则抓住: {hit}"
    assert decisions[(0, INJECTED)].disposition == "review"
    # 两个边缘帧都要人审：漂移帧本身 + 回到原位的下一帧
    assert decisions[(0, INJECTED + 1)].disposition == "review"

    result, cells = _clean(root, validation, decisions, tmp_path)
    assert np.array_equal(cells[INJECTED], frames[INJECTED]), "review 帧被改写了"
    assert np.array_equal(cells[INJECTED + 1], frames[INJECTED + 1])
    assert result.added_points == 0 and result.removed_points == 0
    # 四档口径必须闭合：review 不能混进 kept
    assert len(result.reviewed_frames) == 2
    assert (result.kept_frames + len(result.reviewed_frames) + len(result.repaired_frames)
            + len(result.held_frames)) == validation.total_frames


def test_inject_nan_light_is_repaired(tmp_path: Path):
    """少量 NaN：过滤 + 补点，清洗后不允许再有非有限值。"""
    injected = _cloud(7)
    injected[0, :3] = np.nan
    injected[1, 0] = np.inf

    root, _frames, validation, decisions = _run(tmp_path, injected)
    assert "pc_non_finite" in validation.results[(0, INJECTED)].reasons
    assert decisions[(0, INJECTED)].disposition == "repair"
    _result, cells = _clean(root, validation, decisions, tmp_path)
    assert np.isfinite(cells).all()
    assert cells.shape[1:] == (N, DIM)


def test_inject_nan_heavy_is_dropped(tmp_path: Path):
    """大面积 NaN（60%）：坏点比例超上限 → drop，用同 episode 最近好帧占位。"""
    injected = _cloud(7)
    injected[: int(N * 0.6), :3] = np.nan

    root, frames, validation, decisions = _run(tmp_path, injected)
    assert decisions[(0, INJECTED)].disposition == "drop"
    _result, cells = _clean(root, validation, decisions, tmp_path)
    assert np.array_equal(cells[INJECTED], frames[INJECTED - 1]), "drop 帧没走 hold-last-good"


def test_inject_sparse_is_dropped(tmp_path: Path):
    """有效点不足 min_points：无法重建几何 → drop。"""
    root, frames, validation, decisions = _run(tmp_path, _cloud(7)[:8])
    assert "pc_empty_or_sparse" in validation.results[(0, INJECTED)].reasons
    assert decisions[(0, INJECTED)].disposition == "drop"
    _result, cells = _clean(root, validation, decisions, tmp_path)
    assert np.array_equal(cells[INJECTED], frames[INJECTED - 1])


def test_inject_degenerate_is_dropped(tmp_path: Path):
    """所有点重合：包围盒≈0，几何退化 → drop。"""
    root, _frames, validation, decisions = _run(tmp_path, np.repeat(_cloud(7)[:1], N, axis=0))
    assert "pc_degenerate" in validation.results[(0, INJECTED)].reasons
    assert decisions[(0, INJECTED)].disposition == "drop"


def test_inject_outliers_are_removed(tmp_path: Path):
    """远处离群点：repair，且清洗后不再有 8 m 附近的点。"""
    injected = _cloud(7)
    injected[:40, :3] = np.random.default_rng(140).normal(8.0, 0.5, size=(40, 3))

    root, _frames, validation, decisions = _run(tmp_path, injected)
    assert "pc_outliers" in validation.results[(0, INJECTED)].reasons
    assert decisions[(0, INJECTED)].disposition == "repair"
    _result, cells = _clean(root, validation, decisions, tmp_path)
    assert cells[INJECTED, :, :3].max() < 2.0, "离群点没被清掉"


def test_inject_partial_out_of_bounds_is_repaired(tmp_path: Path):
    """少量点越界（6%）：repair，且不应被时序规则连带（界内点定位置）。"""
    injected = _cloud(7)
    injected[:16, :3] += 10.0

    root, _frames, validation, decisions = _run(tmp_path, injected)
    reasons = set(validation.results[(0, INJECTED)].reasons)
    assert "pc_out_of_bounds" in reasons
    assert "pc_temporal_jump" not in reasons, f"少量越界被误判为漂移: {reasons}"
    assert decisions[(0, INJECTED)].disposition == "repair"
    _result, cells = _clean(root, validation, decisions, tmp_path)
    assert np.abs(cells[INJECTED, :, :3]).max() < 2.0


def test_inject_bad_color_is_repaired(tmp_path: Path):
    """颜色越界：repair 后颜色必须落回 [0, scale]。"""
    injected = _cloud(7)
    injected[:20, 3:6] = -5.0

    root, _frames, validation, decisions = _run(tmp_path, injected)
    assert "pc_color_invalid" in validation.results[(0, INJECTED)].reasons
    assert decisions[(0, INJECTED)].disposition == "repair"
    _result, cells = _clean(root, validation, decisions, tmp_path)
    colors = cells[INJECTED, :, 3:6]
    assert colors.min() >= 0.0 and colors.max() <= 1.0
