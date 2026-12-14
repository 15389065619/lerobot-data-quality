"""缺失视频特征的 schema 修复回归测试。

背景：源数据集可能在 info.json 里声明 3 路相机、实际只交付 1 路（如
kuavo4_hotel_services）。清洗产物若原样保留声明，官方 DatasetReader 会在
找缺失 mp4 时直接报错。`prune_absent_video_features` 负责把整路缺失的
video 特征从 info / meta / stats 中移除，并留下可复盘的告警。
"""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq

from conftest import build_dataset, smooth_episode
from pipeline.cleaner import clean_dataset
from pipeline.cleaner.meta import prune_absent_video_features
from pipeline.loader import load_dataset

MISSING_CAM = "observation.images.cam_missing"
PRESENT_CAM = "observation.images.cam_present"
PRESENT_CAM_V2 = "observation.images.cam_present_v2"


def _meta_table(cams: list[str]) -> pa.Table:
    data: dict[str, list] = {"episode_index": [0], "length": [12]}
    for cam in cams:
        data[f"videos/{cam}/chunk_index"] = [0]
        data[f"videos/{cam}/file_index"] = [0]
        data[f"videos/{cam}/from_timestamp"] = [0.0]
        data[f"videos/{cam}/to_timestamp"] = [0.4]
    return pa.table(data)


def test_prune_absent_video_features_unit(tmp_path):
    root = tmp_path / "ds"
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    # v3.0 布局
    (root / "videos" / PRESENT_CAM / "chunk-000").mkdir(parents=True)
    (root / "videos" / PRESENT_CAM / "chunk-000" / "file-000.mp4").write_bytes(b"fake")
    # v2.x 布局（episode 文件放在 videos/chunk-000/<cam>/ 下）
    (root / "videos" / "chunk-000" / PRESENT_CAM_V2).mkdir(parents=True)
    (root / "videos" / "chunk-000" / PRESENT_CAM_V2 / "episode_000000.mp4").write_bytes(b"fake")
    info = {
        "codebase_version": "v3.0",
        "total_episodes": 1,
        "total_frames": 12,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [6], "names": None},
            PRESENT_CAM: {"dtype": "video", "shape": [4, 4, 3], "names": None},
            PRESENT_CAM_V2: {"dtype": "video", "shape": [4, 4, 3], "names": None},
            MISSING_CAM: {"dtype": "video", "shape": [4, 4, 3], "names": None},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(_meta_table([PRESENT_CAM, MISSING_CAM]),
                   root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "stats.json").write_text(
        json.dumps({"observation.state": {"count": 12}, MISSING_CAM: {"count": 12}}),
        encoding="utf-8",
    )

    removed = prune_absent_video_features(root)

    assert removed == [MISSING_CAM]
    out = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    assert MISSING_CAM not in out["features"]
    assert PRESENT_CAM in out["features"]
    assert PRESENT_CAM_V2 in out["features"], "v2 布局下存在的相机不应被误删"
    table = pq.read_table(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert f"videos/{MISSING_CAM}/chunk_index" not in table.column_names
    assert f"videos/{PRESENT_CAM}/chunk_index" in table.column_names
    stats = json.loads((root / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert MISSING_CAM not in stats
    assert "observation.state" in stats


def _inject_missing_video_feature(root) -> None:
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["features"][MISSING_CAM] = {"dtype": "video", "shape": [4, 4, 3], "names": None}
    path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")


def _make_dataset_with_missing_cam(tmp_path):
    root = build_dataset(tmp_path / "ds", {
        0: smooth_episode(12, offset=0.0, seed=1),
        1: smooth_episode(12, offset=0.3, seed=2),
    })
    _inject_missing_video_feature(root)
    return root


def test_copy_path_prunes_missing_video_feature(tmp_path):
    root = _make_dataset_with_missing_cam(tmp_path)
    result = clean_dataset(load_dataset(root), [], tmp_path / "out", prefer_cli=False)
    out = tmp_path / "out" / "cleaned_dataset"

    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert MISSING_CAM not in info["features"]
    assert any(MISSING_CAM in w and "没有任何 mp4" in w for w in result.warnings)
    notes = json.loads((out / "meta" / "quality_cleaning_notes.json").read_text(encoding="utf-8"))
    assert any(MISSING_CAM in w for w in notes["warnings"])


def test_manual_path_prunes_and_passes_verify(tmp_path):
    root = _make_dataset_with_missing_cam(tmp_path)
    view = load_dataset(root, max_episodes=1)  # 子集视图强制走逐集重建
    result = clean_dataset(view, [], tmp_path / "out", prefer_cli=False)
    out = tmp_path / "out" / "cleaned_dataset"

    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert MISSING_CAM not in info["features"]
    table = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert not any(c.startswith(f"videos/{MISSING_CAM}/") for c in table.column_names)
    assert result.verification.get("ok") is True, result.verification
    assert result.kept_episodes == 1
