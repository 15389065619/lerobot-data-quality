"""子集视图清洗的回归测试（--max_episodes + cleaner）。

背景：`copy_untouched` / `reindex_untouched` 会整份复制源目录，但 info/stats
按视图子集重写。全量跑永远碰不到；一旦用 `--max_episodes` 调试，就会产出
「info 说 N 集、parquet/meta 里是全量」的自相矛盾数据集。
"""

from __future__ import annotations

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import build_dataset, smooth_episode
from pipeline.cleaner import clean_dataset
from pipeline.cleaner.manual import copy_untouched, reindex_untouched
from pipeline.cleaner.util import is_subset_view
from pipeline.loader import load_dataset

EPISODE_FRAMES = 12


def _make_dataset(tmp_path, n_episodes: int = 3):
    return build_dataset(tmp_path / "ds", {
        ep: smooth_episode(EPISODE_FRAMES, offset=0.3 * ep, seed=ep)
        for ep in range(n_episodes)
    })


def test_subset_view_cleaning_writes_only_subset(tmp_path):
    root = _make_dataset(tmp_path, n_episodes=3)
    view = load_dataset(root, max_episodes=1)
    assert len(view.episode_indices) == 1

    result = clean_dataset(view, [], tmp_path / "out", prefer_cli=False)
    out = tmp_path / "out" / "cleaned_dataset"

    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert result.success is True
    assert result.kept_episodes == 1
    assert info["total_episodes"] == 1
    assert info["total_frames"] == EPISODE_FRAMES

    data_rows = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet").num_rows
    assert data_rows == EPISODE_FRAMES, "data 里混入了子集之外的 episode"

    meta = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert meta.num_rows == 1, "meta/episodes 混入了子集之外的 episode"

    stats = json.loads((out / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert stats["action"]["count"] == EPISODE_FRAMES, "stats 与子集帧数不一致"


def test_copy_untouched_rejects_subset_view(tmp_path):
    root = _make_dataset(tmp_path, n_episodes=2)
    view = load_dataset(root, max_episodes=1)
    with pytest.raises(ValueError, match="子集视图"):
        copy_untouched(view, tmp_path / "copy", overwrite=True)


def test_reindex_untouched_rejects_subset_view(tmp_path):
    root = _make_dataset(tmp_path, n_episodes=2)
    view = load_dataset(root, max_episodes=1)
    with pytest.raises(ValueError, match="子集视图"):
        reindex_untouched(view, tmp_path / "copy", overwrite=True)


def _lie_about_total_episodes(root, declared: int) -> None:
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["total_episodes"] = declared
    path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")


def test_lying_total_episodes_does_not_force_rebuild(tmp_path):
    """info.total_episodes 失真但数据完整时，必须仍走整份复制。

    total_episodes 是本项目 schema 审计第 4 条明确认定为「经常失真」的字段，
    拿它判断子集/全量会把 eval_training（声明 0/实际 60）、gym_xarm_pc
    （50/5）这类真实数据集误判成子集，白跑一次逐集重建；有视频时整批重编码。
    """
    root = _make_dataset(tmp_path, n_episodes=2)
    _lie_about_total_episodes(root, declared=5)

    view = load_dataset(root)
    assert len(view.episode_indices) == 2
    assert is_subset_view(view) is False

    result = clean_dataset(view, [], tmp_path / "out", prefer_cli=False)
    assert result.method == "noop-copy"
    info = json.loads(
        (tmp_path / "out" / "cleaned_dataset" / "meta" / "info.json").read_text(encoding="utf-8")
    )
    assert info["total_episodes"] == 2


def test_max_episodes_beyond_total_is_not_subset(tmp_path):
    """--max_episodes 大于实际集数时数据是完整的，不能算部分视图。"""
    root = _make_dataset(tmp_path, n_episodes=2)

    view = load_dataset(root, max_episodes=10)
    assert view.truncated_to is None
    assert is_subset_view(view) is False

    result = clean_dataset(view, [], tmp_path / "out", prefer_cli=False)
    assert result.method == "noop-copy"


def test_meta_rows_beyond_data_episodes_is_subset(tmp_path):
    """meta/episodes 里存在磁盘数据没有的 episode 时才是真子集。

    此时整份复制会产出「info 按视图重写成 2、meta 仍是 4 行」的矛盾数据集，
    必须走逐集重建（真实例子：humanoid_everyday_h1 声明 4885 / 实际 1418）。
    """
    root = _make_dataset(tmp_path, n_episodes=2)
    meta_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(meta_path).to_pandas()
    extra = pd.concat([table.iloc[[0], :].copy(), table.iloc[[1], :].copy()], ignore_index=True)
    extra["episode_index"] = [2, 3]
    extra["length"] = [EPISODE_FRAMES, EPISODE_FRAMES]
    pq.write_table(
        pa.Table.from_pandas(pd.concat([table, extra], ignore_index=True), preserve_index=False),
        meta_path,
    )
    _lie_about_total_episodes(root, declared=4)

    view = load_dataset(root)
    assert len(view.episode_indices) == 2
    assert is_subset_view(view) is True
