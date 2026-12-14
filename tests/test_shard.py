"""分片算子边界的单测：backend 可换、结论一致、毒数据不拖垮。

只测边界本身（不碰点云业务）：processor 用「取一列当行级结论」的最小实现，
注意力放在「串行 backend 与进程池 backend 是否同语义」上。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.shard import ShardProcessor, run_shards


class _RowIds(ShardProcessor):
    """最小算子：读一列，把该列的值当作行级结论交出去。"""

    def __init__(self, column: str = "value") -> None:
        self.column = column

    def columns(self, path: Path | str, names: list[str]) -> list[str] | None:
        return [self.column] if self.column in names else None

    def process(self, table) -> list[int]:
        return table.column(self.column).to_pylist()


def _write(path: Path, rows: int, *, row_group_size: int | None = None, start: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"value": pa.array(np.arange(start, start + rows, dtype=np.int64))})
    if row_group_size:
        pq.write_table(table, path, row_group_size=row_group_size)
    else:
        pq.write_table(table, path)
    return path


def _collect(files: list[Path], processor: ShardProcessor, **kwargs):
    """按文件归并分片结果：rows / 收尾标记 / 损坏记录三路分开。"""
    rows: dict[str, list[int]] = {}
    closed: list[str] = []
    errors: list[dict] = []
    for out in run_shards(files, processor, **kwargs):
        if out.error:
            errors.append(out.error)
        elif out.closed:
            closed.append(out.file)
        else:
            rows.setdefault(out.file, []).extend(out.rows)
    return rows, closed, errors


def test_processor_satisfies_protocol():
    assert isinstance(_RowIds(), ShardProcessor)


def test_serial_and_pool_agree(tmp_path: Path):
    a = _write(tmp_path / "a.parquet", 10, row_group_size=3)
    b = _write(tmp_path / "b.parquet", 7, start=100)
    serial_rows, serial_closed, serial_errors = _collect([a, b], _RowIds())
    pool_rows, pool_closed, pool_errors = _collect([a, b], _RowIds(), workers=2)

    # 分片完成顺序不同，但按文件归并后逐行一致
    for rows in (serial_rows, pool_rows):
        for values in rows.values():
            values.sort()
    assert serial_rows == pool_rows
    assert sorted(serial_closed) == sorted(pool_closed) == [str(a), str(b)]
    assert serial_errors == pool_errors == []


def test_broken_file_is_reported_not_raised(tmp_path: Path):
    good = _write(tmp_path / "good.parquet", 5)
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"not a parquet file")

    for workers in (1, 2):
        rows, closed, errors = _collect([bad, good], _RowIds(), workers=workers)
        assert len(errors) == 1 and errors[0]["file"] == str(bad)
        assert rows[str(good)] == [0, 1, 2, 3, 4]
        # 损坏文件没有收尾标记：调用方据此不缓存半份结论
        assert closed == [str(good)]


def test_missing_column_skips_file(tmp_path: Path):
    path = _write(tmp_path / "x.parquet", 4)
    for workers in (1, 2):
        assert _collect([path], _RowIds("absent"), workers=workers) == ({}, [], [])


def test_early_break_leaves_no_closed_marker(tmp_path: Path):
    """提前截断（--pointcloud_max_frames）时不能补收尾标记，否则半份结论会被缓存。"""
    path = _write(tmp_path / "y.parquet", 20, row_group_size=2)
    seen = closed = 0
    for out in run_shards([path], _RowIds(), workers=1, batch_size=2):
        if out.closed:
            closed += 1
            continue
        seen += len(out.rows)
        if seen >= 4:
            break
    assert seen == 4 and closed == 0
