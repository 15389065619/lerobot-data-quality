"""3D 点云清洗规则单测。

覆盖两件事：
1. 八条规则各自能被触发，处置结果符合业务约定（repair / drop / review）；
2. 修复后仍然满足 LeRobot 的固定点数契约（N 点、D 维、行数不变、extension 元数据保留）。

合成数据而不是依赖真实数据集：单测要能在几秒内跑完，真实数据集验证放在
`data/gym_xarm_pointcloud` 的端到端跑批里。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.config import load_config
from pipeline.pointcloud import (
    PointCloudFormatError,
    clean_pointclouds,
    decide,
    detect_pointcloud_feature,
    validate_pointcloud_dataset,
)

POINTS = 256   # 256×6 超过 loader 的「重型特征」阈值（1000 元素），点云阶段才会识别
DIM = 6
FEATURE = "observation.environment_state"


# 造数
def _grid_cloud(seed: int = 0, *, n: int = POINTS, jitter: float = 0.004) -> np.ndarray:
    """8×8 平面上的均匀点云（带轻微抖动），远看点云在半径 2.5×1-NN 下没有离群点。"""
    rng = np.random.default_rng(seed)
    side = int(np.sqrt(n))
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    xyz = np.stack([xs.ravel(), ys.ravel(), np.zeros(n)], axis=1).astype(np.float32) * 0.05
    xyz += rng.normal(0, jitter, size=xyz.shape).astype(np.float32)
    colors = rng.uniform(0.2, 0.9, size=(n, 3)).astype(np.float32)
    return np.concatenate([xyz, colors], axis=1)


def _write_pc_dataset(root: Path, frames: list[np.ndarray], *, fps: int = 30) -> Path:
    """写一个最小 LeRobot v3 数据集，只含点云 + 索引列。"""
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)

    n_frames = len(frames)
    ep = np.zeros(n_frames, dtype=np.int64)
    fi = np.arange(n_frames, dtype=np.int64)
    # 与真实 LeRobot v3 数据集保持一致：内层是可变长 list，不是 fixed_size_list
    field = pa.field(
        FEATURE,
        pa.list_(pa.list_(pa.float32())),
        metadata={
            b"ARROW:extension:name": b"datasets.features.features.Array2DExtensionType",
            b"ARROW:extension:metadata": json.dumps([[POINTS, DIM], "float32"]).encode(),
        },
    )
    table = pa.table({
        FEATURE: pa.array([f.astype(np.float32).tolist() for f in frames], type=field.type),
        "timestamp": pa.array(np.arange(n_frames, dtype=np.float32) / fps),
        "frame_index": pa.array(fi),
        "episode_index": pa.array(ep),
        "index": pa.array(fi),
        "task_index": pa.array(np.zeros(n_frames, dtype=np.int64)),
    })
    schema = table.schema.set(table.schema.get_field_index(FEATURE), field)
    pq.write_table(table.cast(schema), root / "data" / "chunk-000" / "file-000.parquet")

    pq.write_table(pa.Table.from_pylist([{
        "episode_index": 0, "length": n_frames, "tasks": ["pick cube"],
        "dataset_from_index": 0, "dataset_to_index": n_frames,
    }]), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"task_index": pa.array([0], type=pa.int64()),
                             "task": pa.array(["pick cube"])}), root / "meta" / "tasks.parquet")

    info = {
        "codebase_version": "v3.0",
        "robot_type": "pc_test_robot",
        "total_episodes": 1,
        "total_frames": n_frames,
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": "0:1"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            FEATURE: {"dtype": "float32", "shape": [POINTS, DIM]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (root / "meta" / "stats.json").write_text(json.dumps({
        FEATURE: {"count": n_frames, "mean": [0.0] * DIM, "std": [1.0] * DIM,
                  "min": [-1.0] * DIM, "max": [1.0] * DIM}
    }), encoding="utf-8")
    return root


def _mixed_frames() -> list[np.ndarray]:
    """每类坏帧各一帧，其余为正常帧（正常帧要多，否则坏帧会污染自适应阈值）。"""
    good = [_grid_cloud(seed=i) for i in range(6)]
    more_good = [_grid_cloud(seed=100 + i) for i in range(20)]
    nan = _grid_cloud(seed=10)
    nan[0, :3] = np.nan                          # 1 个 NaN（0.4%），触发 NaN 规则
    sparse = _grid_cloud(seed=11)[:8]            # 8 < min_points(16)
    degenerate = np.repeat(_grid_cloud(seed=12)[:1], POINTS, axis=0)
    duplicate = _grid_cloud(seed=13)
    duplicate[1::4] = duplicate[0::4]            # 25% 复制点：超过重复阈值，但仍在可修复比例内
    outlier = _grid_cloud(seed=14)
    outlier[:40, :3] = np.random.default_rng(140).normal(8.0, 0.5, size=(40, 3))
    oob = _grid_cloud(seed=15)
    oob[:16, :3] += 10.0                         # 远超出自动包围盒（16/256 = 6.25%）
    color = _grid_cloud(seed=16)
    color[:20, 3:6] = -5.0                       # 负颜色 → 越界
    jump = _grid_cloud(seed=17)
    jump[:, :3] += 2.0                           # 质心整体平移 → 时序跳变
    return good + more_good + [nan, sparse, degenerate, duplicate, outlier, oob, color, jump]


@pytest.fixture
def mixed_dataset(tmp_path: Path) -> Path:
    return _write_pc_dataset(tmp_path / "pc_mixed", _mixed_frames())


@pytest.fixture
def dirty_dataset(tmp_path: Path) -> Path:
    """只含可修复的脏帧，用于端到端清洗验证。"""
    frames = [_grid_cloud(seed=i) for i in range(8)]
    nan = _grid_cloud(seed=20)
    nan[0, 0] = np.inf
    outlier = _grid_cloud(seed=21)
    outlier[0, :3] = [9.0, 9.0, 9.0]
    frames[2] = nan
    frames[5] = outlier
    return _write_pc_dataset(tmp_path / "pc_dirty", frames)


# 用例
def test_detect_feature():
    info_features = {FEATURE: {"dtype": "float32", "shape": [POINTS, DIM]},
                     "observation.state": {"dtype": "float32", "shape": [3]}}
    assert detect_pointcloud_feature(info_features) == FEATURE
    assert detect_pointcloud_feature({"observation.state": {"shape": [3]}}) is None


def test_no_pointcloud_feature_raises(tmp_path: Path):
    root = tmp_path / "plain"
    _write_pc_dataset(root, [_grid_cloud(0)])
    with pytest.raises(PointCloudFormatError):
        validate_pointcloud_dataset(root, load_config(), feature_key="not.exists")


def test_all_rules_hit(mixed_dataset: Path):
    cfg = load_config()
    validation = validate_pointcloud_dataset(mixed_dataset, cfg)
    freq = {k: v for k, v in validation.reason_frequency().items() if v}
    for code in ("pc_non_finite", "pc_empty_or_sparse", "pc_degenerate", "pc_duplicate",
                 "pc_outliers", "pc_out_of_bounds", "pc_color_invalid", "pc_temporal_jump"):
        assert freq.get(code, 0) >= 1, f"{code} 未被触发: {freq}"


def test_clean_frames_pass(mixed_dataset: Path):
    validation = validate_pointcloud_dataset(mixed_dataset, load_config())
    # 前 6 帧是干净点云，不应有任何规则命中
    for fi in range(6):
        assert validation.results[(0, fi)].reasons == []


def test_dispositions(mixed_dataset: Path):
    validation = validate_pointcloud_dataset(mixed_dataset, load_config())
    decisions = decide(validation)
    by_frame = {k[1]: d for k, d in decisions.items()}
    # 26 正常帧后依次是 8 类坏帧
    base = 26
    assert by_frame[base].disposition == "repair"       # NaN 可过滤补点
    assert by_frame[base + 1].disposition == "drop"     # 有效点过少
    assert by_frame[base + 2].disposition == "drop"     # 几何退化
    assert by_frame[base + 3].disposition == "repair"   # 重复点
    assert by_frame[base + 4].disposition == "repair"   # 离群点
    assert by_frame[base + 5].disposition == "repair"   # 越界
    assert by_frame[base + 6].disposition == "repair"   # 颜色越界
    assert by_frame[base + 7].disposition == "review"   # 时序跳变：不改数据，等人审


def _dup_frame(seed: int) -> np.ndarray:
    """30% 的点被复制到同一个位置（真实采集里常见的部分重复），重复率超阈值但可修复。"""
    pts = _grid_cloud(seed)
    rng = np.random.default_rng(seed + 500)
    victims = rng.choice(POINTS, size=int(POINTS * 0.30), replace=False)
    pts[victims] = pts[0]
    return pts


def test_duplicate_frame_is_not_temporal_jump(tmp_path: Path):
    """重复点改变的是点密度，不是位置：不能被判成相邻帧位移。"""
    frames = [_grid_cloud(seed=i) for i in range(6)]
    frames[3] = _dup_frame(50)
    root = _write_pc_dataset(tmp_path / "pc_dup", frames)
    validation = validate_pointcloud_dataset(root, load_config())
    reasons = validation.results[(0, 3)].reasons
    assert "pc_duplicate" in reasons
    assert "pc_temporal_jump" not in reasons, reasons
    # 只应走 repair，不能被「位移」升级成 review
    assert decide(validation)[(0, 3)].disposition == "repair"


def test_duplicate_frame_does_not_leak_into_next_frame(tmp_path: Path):
    """重复帧不能用被拖走的位置去污染下一帧的跳变判定（原实现按全点中位数质心）。"""
    frames = [_grid_cloud(seed=i) for i in range(8)]
    frames[4] = _dup_frame(60)
    root = _write_pc_dataset(tmp_path / "pc_dup_next", frames)
    validation = validate_pointcloud_dataset(root, load_config())
    assert "pc_duplicate" in validation.results[(0, 4)].reasons
    assert validation.results[(0, 3)].reasons == []
    assert validation.results[(0, 5)].reasons == []


def test_rigid_shift_is_temporal_jump_review(tmp_path: Path):
    """整帧刚体平移（坐标系漂移）：越界只是症状，必须由时间跳变规则升级为 review。"""
    frames = [_grid_cloud(seed=i) for i in range(10)]
    shifted = _grid_cloud(seed=70)
    shifted[:, :3] += 0.5                        # 全帧平移 0.5m，约一半点越出工作空间
    frames[5] = shifted
    cfg = load_config(overrides={"pointcloud": {"workspace": {
        "mode": "fixed", "lower": [-0.1, -0.1, -0.1], "upper": [0.85, 0.85, 0.1]}}})
    root = _write_pc_dataset(tmp_path / "pc_shift", frames)
    validation = validate_pointcloud_dataset(root, cfg)
    reasons = validation.results[(0, 5)].reasons
    assert "pc_out_of_bounds" in reasons, reasons
    assert "pc_temporal_jump" in reasons, reasons
    # 越界可修、刚体漂移不可自动修：review 优先于 repair
    assert decide(validation)[(0, 5)].disposition == "review"


def test_repairable_defects_stay_repair(tmp_path: Path):
    """NaN/颜色/离群仍按原样判 repair，不被时间跳变规则连带升级。"""
    frames = [_grid_cloud(seed=i) for i in range(9)]
    nan = _grid_cloud(seed=80)
    nan[0, :3] = np.nan
    color = _grid_cloud(seed=81)
    color[:20, 3:6] = -5.0
    outlier = _grid_cloud(seed=82)
    outlier[:30, :3] = np.random.default_rng(820).normal(8.0, 0.5, size=(30, 3))
    frames[3], frames[5], frames[7] = nan, color, outlier
    root = _write_pc_dataset(tmp_path / "pc_repairable", frames)
    validation = validate_pointcloud_dataset(root, load_config())
    decisions = decide(validation)
    for fi, code in ((3, "pc_non_finite"), (5, "pc_color_invalid"), (7, "pc_outliers")):
        reasons = validation.results[(0, fi)].reasons
        assert code in reasons, (fi, reasons)
        assert "pc_temporal_jump" not in reasons, (fi, reasons)
        assert decisions[(0, fi)].disposition == "repair", (fi, decisions[(0, fi)])


def test_neighbor_counts_matches_pairwise():
    """体素哈希的邻居计数必须与全配对逐点相同（含重复点与极端半径）。"""
    from pipeline.pointcloud.rules import neighbor_counts

    rng = np.random.default_rng(7)
    for n in (1, 2, 37, 256, 512):
        coords = rng.normal(0, 0.3, size=(n, 3))
        if n >= 8:                     # 掺入重复点：体素里同点互相当邻居
            coords[1:4] = coords[0]
        for radius in (0.01, 0.05, 0.2, 1.0):
            d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
            expect = (d2 <= radius ** 2).sum(axis=1) - 1
            got = neighbor_counts(coords, radius)
            assert np.array_equal(got, expect), (n, radius)


def _split_shards(root: Path) -> None:
    """把单文件数据集切成两个分片，用于覆盖「按分片并发清洗」的路径。"""
    src = root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(src)
    half = table.num_rows // 2
    pq.write_table(table.slice(0, half), src)
    pq.write_table(table.slice(half), root / "data" / "chunk-000" / "file-001.parquet")


def test_clean_workers_match_serial(tmp_path: Path):
    """按分片并发清洗必须与串行逐位一致：hold-last-good 只依赖同文件内状态。"""
    frames = [_grid_cloud(seed=i) for i in range(6)]
    frames[2] = _dup_frame(70)                 # repair 分支
    frames[4] = _grid_cloud(seed=71)[:8]       # drop 分支 -> 同文件最近好帧占位
    root = _write_pc_dataset(tmp_path / "pc_shards", frames)
    _split_shards(root)
    validation = validate_pointcloud_dataset(root, load_config())
    decisions = decide(validation)
    assert any(d.disposition == "repair" for d in decisions.values())
    assert any(d.disposition == "drop" for d in decisions.values())

    serial = clean_pointclouds(root, validation, decisions, tmp_path / "out1")
    parallel = clean_pointclouds(root, validation, decisions, tmp_path / "out2", workers=2)
    assert (serial.removed_points, serial.added_points) == (parallel.removed_points, parallel.added_points)
    assert sorted(serial.warnings) == sorted(parallel.warnings)
    assert parallel.verification.get("ok"), parallel.verification
    # 单 episode 被切成两个分片：hold-last-good 在边界重置，必须显式告警而不是静默
    assert any("跨 parquet 分片" in w for w in serial.warnings), serial.warnings

    def _cells(out_root: str) -> list[np.ndarray]:
        out = Path(out_root) / "data" / "chunk-000"
        return [np.asarray(cell, dtype=np.float32)
                for f in sorted(out.glob("*.parquet"))
                for cell in pq.read_table(f, columns=[FEATURE]).column(FEATURE).to_pylist()]

    left, right = _cells(serial.output_root), _cells(parallel.output_root)
    assert len(left) == len(right) == validation.total_frames
    assert all(np.array_equal(a, b) for a, b in zip(left, right))


def test_clean_in_place(dirty_dataset: Path, tmp_path: Path):
    cfg = load_config()
    validation = validate_pointcloud_dataset(dirty_dataset, cfg)
    decisions = decide(validation)
    assert validation.invalid_frames, "注入的脏帧应被检出"

    out_dir = tmp_path / "out"
    result = clean_pointclouds(dirty_dataset, validation, decisions, out_dir,
                               target_root=dirty_dataset)
    assert result.success
    assert result.verification.get("ok"), result.verification
    assert result.removed_points > 0 and result.added_points > 0

    # 行数与固定点数契约必须保持
    pf = pq.ParquetFile(dirty_dataset / "data" / "chunk-000" / "file-000.parquet")
    assert pf.metadata.num_rows == validation.total_frames
    field = pf.schema_arrow.field(pf.schema_arrow.get_field_index(FEATURE))
    assert field.metadata.get(b"ARROW:extension:name")
    # 注意：Table.to_pylist() 返回行字典，必须取列再转 list
    cells = pq.read_table(dirty_dataset / "data" / "chunk-000" / "file-000.parquet",
                          columns=[FEATURE]).column(FEATURE).to_pylist()
    assert all(len(cell) == POINTS for cell in cells)

    # 修复后的点云不应再有 NaN/Inf，也不应留下明显离群点
    arr = np.asarray([np.asarray(cell, dtype=np.float32) for cell in cells])
    assert np.isfinite(arr).all()
    repaired = np.asarray(cells[2], dtype=np.float32)
    assert len(repaired) == POINTS
    assert not np.allclose(repaired[:, :3], [9.0, 9.0, 9.0])


def test_standalone_output_copies_data(dirty_dataset: Path, tmp_path: Path):
    cfg = load_config()
    validation = validate_pointcloud_dataset(dirty_dataset, cfg)
    decisions = decide(validation)
    result = clean_pointclouds(dirty_dataset, validation, decisions, tmp_path / "out")
    out_root = Path(result.output_root)
    assert (out_root / "meta" / "info.json").is_file()
    assert list((out_root / "data").rglob("*.parquet")), "独立输出必须包含 data 分片"
    assert (out_root / "meta" / "pointcloud_cleaning_notes.json").is_file()


def test_noop_standalone_copies_data(tmp_path: Path):
    root = _write_pc_dataset(tmp_path / "pc_clean", [_grid_cloud(seed=i) for i in range(5)])
    validation = validate_pointcloud_dataset(root, load_config())
    decisions = decide(validation)
    assert all(d.disposition == "keep" for d in decisions.values())
    result = clean_pointclouds(root, validation, decisions, tmp_path / "out")
    out_root = Path(result.output_root)
    assert result.method == "standalone"
    assert list((out_root / "data").rglob("*.parquet"))


@pytest.mark.parametrize("workers", [1, 2])
def test_missing_index_column_is_skipped_not_corrupted(tmp_path: Path, workers: int) -> None:
    """缺 episode_index/frame_index 列属于不可扫描，不应被打成「文件损坏」。"""
    frames = [_grid_cloud(seed=i) for i in range(4)]
    root = _write_pc_dataset(tmp_path / f"ds{workers}", frames)
    data_file = root / "data" / "chunk-000" / "file-000.parquet"
    pq.write_table(pq.read_table(data_file).drop(["frame_index"]), data_file)

    validation = validate_pointcloud_dataset(root, load_config(), workers=workers)
    assert validation.corrupted_files == []
    assert validation.total_frames == 0


def test_standalone_copies_parquet_without_pointcloud_column(dirty_dataset: Path, tmp_path: Path):
    """standalone 输出里，缺点云列的分片不能被静默丢掉（不重写但必须原样复制）。"""
    extra_rows = 4
    extra = dirty_dataset / "data" / "chunk-000" / "file-001.parquet"
    pq.write_table(
        pa.table({
            "timestamp": pa.array(np.arange(extra_rows, dtype=np.float32) / 30),
            "frame_index": pa.array(np.arange(extra_rows, dtype=np.int64)),
            "episode_index": pa.array(np.ones(extra_rows, dtype=np.int64)),
            "index": pa.array(np.arange(extra_rows, dtype=np.int64) + 100),
            "task_index": pa.array(np.zeros(extra_rows, dtype=np.int64)),
        }),
        extra,
    )

    validation = validate_pointcloud_dataset(dirty_dataset, load_config())
    decisions = decide(validation)
    assert any(d.disposition in {"repair", "drop"} for d in decisions.values())

    result = clean_pointclouds(dirty_dataset, validation, decisions, tmp_path / "out")
    out_root = Path(result.output_root)
    copied = out_root / "data" / "chunk-000" / "file-001.parquet"

    assert copied.is_file(), "缺点云列的分片在 standalone 输出里丢失"
    assert pq.ParquetFile(copied).metadata.num_rows == extra_rows
    assert result.verification.get("ok"), result.verification



def test_repair_all_points_filtered_falls_back_to_hold(tmp_path: Path):
    """整帧点全被过滤（如 100% 越界）时不能写出 0 点空 cell：
    修复必须保持 N 点不变的定长契约，修不出点就退回 hold-last-good/原值。"""
    from pipeline.pointcloud.types import PointCloudDecision

    frames = [_grid_cloud(seed=i) for i in range(8)]
    oob = _grid_cloud(seed=30)
    oob[:, 2] += 1000.0  # z 整体抬出固定工作空间：bounds 过滤后一无所剩
    frames.append(oob)
    root = _write_pc_dataset(tmp_path / "pc_oob", frames)
    # 固定工作空间，避免自动包围盒被离群帧带偏（0.5/99.5 分位数不抗 1/9 的整帧偏移）
    cfg = load_config(overrides={"pointcloud": {"workspace": {
        "mode": "fixed", "lower": [-0.1, -0.1, -0.1], "upper": [0.5, 0.5, 0.1]}}})
    validation = validate_pointcloud_dataset(root, cfg)
    # 直接构造 repair 决策，聚焦 cleaner 的 0 点回退路径
    decisions = {(0, 8): PointCloudDecision(
        (0, 8), "repair", "error", ["pc_out_of_bounds"], repair_actions=["bounds"])}
    result = clean_pointclouds(root, validation, decisions, tmp_path / "out", target_root=root)
    assert result.success
    assert any("修复后 0 点" in w for w in result.warnings)
    cells = pq.read_table(root / "data" / "chunk-000" / "file-000.parquet",
                          columns=[FEATURE]).column(FEATURE).to_pylist()
    assert all(len(cell) == POINTS for cell in cells)


def test_empty_cell_does_not_poison_hold_last_good(tmp_path: Path):
    """空 cell（缺测/解析失败）落在无决策帧上时，不能被 np.isfinite 的空真
    当成「最近好帧」——否则同 episode 后面的 drop 帧会占位成 0 点空 cell。"""
    frames = [_grid_cloud(seed=i) for i in range(3)]
    empty = np.zeros((0, DIM), dtype=np.float32)
    sparse = _grid_cloud(seed=40)[:8]  # 8 < min_points(16) → drop
    frames += [empty, _grid_cloud(seed=41), sparse]
    root = _write_pc_dataset(tmp_path / "pc_empty", frames)
    validation = validate_pointcloud_dataset(root, load_config())
    decisions = decide(validation)
    # 模拟 scan 与 clean 的文件集不一致 / 人工 override keep：空帧不在决策里
    assert (0, 3) in decisions
    decisions.pop((0, 3))
    assert decisions[(0, 5)].disposition == "drop"

    result = clean_pointclouds(root, validation, decisions, tmp_path / "out", target_root=root)
    assert result.success
    cells = pq.read_table(root / "data" / "chunk-000" / "file-000.parquet",
                          columns=[FEATURE]).column(FEATURE).to_pylist()
    # drop 帧（#5）必须拿到真实好帧占位，而不是被空 cell 污染成 0 点
    assert len(cells[5]) == POINTS
    assert any("使用同 episode 最近好帧占位" in w and "帧 5" in w for w in result.warnings)
