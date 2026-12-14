"""只读 catalog 的单测：产物 → SQL 视图，能跨运行过滤与聚合。

duckdb 是可选依赖，未安装时整组跳过（主链路不依赖它）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

duckdb = pytest.importorskip("duckdb")

from pipeline.catalog import connect, register  # noqa: E402


def _write_run(root: Path, run: str, *, flagged: list[tuple[int, int, str]]) -> None:
    """造一份运行产物：复核队列 + 报告 + 血缘 ledger。"""
    out = root / run
    out.mkdir(parents=True, exist_ok=True)
    lines = ["episode_index,frame_index,severity,reasons,suggested_disposition,"
             "suggested_action,metrics,reviewer_disposition,reviewer_note"]
    for ep, fi, disp in flagged:
        lines.append(f"{ep},{fi},error,pc_temporal_jump,review,回放,{{}},\"{disp}\",人工")
    (out / "review_queue.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "quality_report.json").write_text(json.dumps({
        "summary": {"total_episodes": 2, "valid": 1}, "run": run,
    }), encoding="utf-8")
    (out / "ingest_ledger.jsonl").write_text(
        json.dumps({"batch": run, "status": "ok", "episodes": 2}) + "\n", encoding="utf-8")


@pytest.fixture
def outputs(tmp_path: Path) -> Path:
    _write_run(tmp_path / "outputs", "run_a", flagged=[(0, 5, "drop"), (1, 7, "")])
    _write_run(tmp_path / "outputs", "run_b", flagged=[(0, 5, "keep")])
    return tmp_path / "outputs"


def test_views_registered(outputs: Path):
    conn = connect(outputs)
    names = {row[0] for row in conn.execute(
        "select view_name from duckdb_views() where not internal").fetchall()}
    assert {"reviews", "reports", "ledger"} <= names
    assert conn.execute("select count(*) from reviews").fetchone()[0] == 3
    assert conn.execute("select count(*) from ledger").fetchone()[0] == 2


def test_query_marks_human_overrides(outputs: Path):
    """典型用法：找出复核帧里「人工改过处置」的那些，并带上运行名。"""
    conn = connect(outputs)
    rows = conn.execute(
        "select filename, reviewer_disposition from reviews "
        "where coalesce(reviewer_disposition, '') <> '' order by 2"
    ).fetchall()
    assert len(rows) == 2
    # 路径分隔符跨平台不固定，只断言运行目录名出现在 filename 里
    assert "run_a" in rows[0][0] and rows[0][1] == "drop"
    assert "run_b" in rows[1][0] and rows[1][1] == "keep"


def test_dataset_frames_view(tmp_path: Path, outputs: Path):
    """frames 视图惰性扫 parquet：只选需要的列，能直接和元数据 join。"""
    ds = tmp_path / "ds"
    (ds / "data").mkdir(parents=True)
    pq.write_table(pa.table({
        "episode_index": np.array([0, 0, 1], dtype=np.int64),
        "frame_index": np.array([5, 6, 7], dtype=np.int64),
        "timestamp": np.array([0.1, 0.2, 0.3], dtype=np.float32),
    }), ds / "data" / "file-000.parquet")

    conn = connect(outputs, dataset=ds)
    rows = conn.execute(
        "select f.episode_index, f.frame_index, r.reviewer_disposition "
        "from frames f left join reviews r using (episode_index, frame_index) "
        "where f.episode_index = 0 "
        "and (r.filename is null or r.filename like '%run_a%') "
        "order by f.frame_index"
    ).fetchall()
    assert rows == [(0, 5, "drop"), (0, 6, None)]


def test_register_is_idempotent(outputs: Path):
    conn = connect(outputs)
    assert register(conn, outputs) == ["reviews", "reports", "ledger"]
    assert conn.execute("select count(*) from reviews").fetchone()[0] == 3
