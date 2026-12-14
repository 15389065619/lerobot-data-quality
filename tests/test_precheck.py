"""训练前预检的测试：干净数据放行、脏数据阻断、strict 抛异常、JSON 落盘。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import build_dataset, smooth_episode
from pipeline.precheck import DirtyDatasetError, precheck, main


def _dirty_episode(n: int = 40) -> dict[str, np.ndarray]:
    traj = smooth_episode(n)
    traj["state"] = traj["state"].copy()
    traj["state"][n // 2] = np.nan  # 中段掉线 → 无法裁剪修复 → drop
    return traj


def test_clean_dataset_passes(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "ds", {0: smooth_episode(40), 1: smooth_episode(40, offset=1)})
    result = precheck(root)
    assert result.ok
    assert result.drop == 0
    assert sum((result.keep, result.repair, result.review, result.drop)) == result.total_episodes
    assert "通过" in result.message


def test_dirty_dataset_is_blocked(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "ds", {0: smooth_episode(40), 1: _dirty_episode()})
    result = precheck(root)
    assert not result.ok
    assert result.drop >= 1
    assert result.blocking and result.blocking[0]["episode_index"] == 1
    assert "未通过" in result.message
    # --on-review keep 是默认值，默认路径下不应作为「放宽」建议
    assert "--on-review keep" not in result.message


def _break_global_index(root: Path) -> None:
    """把全局 index 改成每集从 0 重新计数，制造 schema 契约 error。"""
    path = root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path).to_pandas()
    ids: list[int] = []
    for ep in sorted(table["episode_index"].unique()):
        ids.extend(range(int((table["episode_index"] == ep).sum())))
    table["index"] = np.array(ids, dtype="int64")
    pq.write_table(pa.Table.from_pandas(table, preserve_index=False), path)


def test_schema_error_blocks_even_without_dirty_episode(tmp_path: Path) -> None:
    """episode 级都干净，但全局 index 断链时预检也必须阻断。

    旧实现只看 episode disposition，这类数据会被 strict 预检放行；官方
    loader 读进去是静默错位的。
    """
    root = build_dataset(
        tmp_path / "ds", {0: smooth_episode(40), 1: smooth_episode(40, offset=1)}
    )
    _break_global_index(root)

    result = precheck(root)
    assert not result.ok
    assert any(
        item["episode_index"] is None and item["codes"] == ["schema_contract"]
        for item in result.blocking
    )
    assert "数据集级阻断" in result.message
    with pytest.raises(DirtyDatasetError):
        precheck(root, strict=True)


def test_strict_raises(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "ds", {0: _dirty_episode()})
    with pytest.raises(DirtyDatasetError):
        precheck(root, strict=True)


def test_write_json_and_cli_exit_code(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "ds", {0: _dirty_episode()})
    out = tmp_path / "precheck.json"
    code = main(["--dataset_path", str(root), "--strict", "--json", str(out)])
    assert code == 2
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["disposition"]["drop"] >= 1
