# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""只读 catalog：把运行产物注册成 SQL 视图（DuckDB）。

本项目的元数据本来就是「一堆文件」：每份 review_queue.csv、每份
quality_report.json、ingest_ledger.jsonl，加上数据集自己的 parquet 分片。
DuckDB 可以直接原地读这些格式，不需要 ETL、不需要起服务，于是「跨运行、
跨数据集」的检索就是一条 SQL：

    lerobot-data-quality-catalog --outputs outputs --dataset data/gym_xarm_pointcloud \\
        --sql "select filename, count(*) from reviews
               where coalesce(reviewer_disposition, '') <> '' group by 1"

视图（有文件才建，全部是 DuckDB view：不复制、不修改产物）：

    reviews <- **/review_queue*.csv（自动识别列名，多运行并集）
    reports <- **/quality_report*.json
    ledger  <- **/*ledger*.jsonl
    frames  <- <dataset>/**/*.parquet（惰性扫描，用到哪列选哪列）

duckdb 是可选依赖（pip install lerobot-data-quality[catalog]），不装不影响主链路。
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)

# 视图名 -> (文件模式, DuckDB 读取函数)
ARTIFACTS: dict[str, tuple[str, str]] = {
    "reviews": ("**/review_queue*.csv", "read_csv"),
    "reports": ("**/quality_report*.json", "read_json"),
    "ledger": ("**/*ledger*.jsonl", "read_json"),
}


def _import_duckdb() -> Any:
    try:
        import duckdb
    except ImportError:  # pragma: no cover - 可选依赖缺失时的可读提示
        raise SystemExit(
            "需要 duckdb（可选依赖）：pip install 'lerobot-data-quality[catalog]'"
        ) from None
    return duckdb


def connect(
    outputs: str | Path | Iterable[str | Path],
    *,
    dataset: str | Path | None = None,
    database: str | Path | None = None,
) -> Any:
    """建立（默认内存）连接并按产物注册只读视图，返回连接对象。"""
    duckdb = _import_duckdb()
    conn = duckdb.connect(str(database) if database else ":memory:")
    register(conn, outputs, dataset=dataset)
    return conn


def register(
    conn: Any,
    outputs: str | Path | Iterable[str | Path],
    *,
    dataset: str | Path | None = None,
) -> list[str]:
    """按实际存在的文件建视图，返回建成功的视图名（按注册顺序）。"""
    roots = [Path(p).expanduser() for p in _as_list(outputs)]
    created: list[str] = []
    for view, (pattern, reader) in ARTIFACTS.items():
        files = sorted(
            str(path) for root in roots if root.is_dir() for path in root.glob(pattern)
        )
        if not files:
            continue
        conn.execute(
            f"create or replace view {view} as select * from {reader}"
            f"({_sql_paths(files)}, auto_detect=true, union_by_name=true, filename=true)"
        )
        created.append(view)
        LOG.info("catalog 视图 %s：%d 个文件", view, len(files))

    if dataset is not None:
        root = Path(dataset).expanduser()
        if any(root.glob("**/*.parquet")):
            conn.execute(
                "create or replace view frames as select * from read_parquet"
                f"({_sql_paths([str(root / '**' / '*.parquet')])}, union_by_name=true, filename=true)"
            )
            created.append("frames")
    return created


def _sql_paths(paths: list[str]) -> str:
    """把文件列表渲染成 SQL 字面量（CREATE VIEW 不支持 prepared 参数）。"""
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def run(conn: Any, sql: str) -> Any:
    """执行一条 SQL 并返回 DuckDB 关系（调用方决定 show / df / fetch）。"""
    return conn.sql(sql)


def _as_list(value: str | Path | Iterable[str | Path]) -> list[str | Path]:
    if isinstance(value, (str, Path)):
        return [value]
    return list(value)


def _describe(conn: Any, views: list[str]) -> str:
    lines = []
    for view in views:
        rows = conn.execute(f"select count(*) from {view}").fetchone()[0]
        lines.append(f"  {view:<8} {rows:>8} 行")
    return "\n".join(lines) or "  （没有找到可注册的产物：确认 --outputs 指向运行输出目录）"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lerobot-data-quality-catalog",
        description="把运行产物注册成 SQL 视图（只读），用于跨运行/跨数据集检索",
    )
    parser.add_argument("--outputs", nargs="+", default=["outputs"],
                        help="运行输出目录（可多个，递归查找 review_queue / quality_report / ledger）")
    parser.add_argument("--dataset", help="数据集根目录：额外注册 frames 视图（惰性扫描 parquet）")
    parser.add_argument("--db", help="持久化到 duckdb 文件（默认内存库，退出即弃）")
    parser.add_argument("--sql", help="执行一条 SQL 并打印结果")
    parser.add_argument("--list", action="store_true", help="只列出视图与行数")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出 DEBUG 日志")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    conn = connect(args.outputs, dataset=args.dataset, database=args.db)
    views = [name for name in (*ARTIFACTS, "frames") if _has_view(conn, name)]
    print("可用视图：")
    print(_describe(conn, views))
    if args.sql:
        print()
        conn.sql(args.sql).show()
    return 0


def _has_view(conn: Any, name: str) -> bool:
    row = conn.execute(
        "select count(*) from duckdb_views() where view_name = ? and not internal", [name]
    ).fetchone()
    return bool(row and row[0])


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    sys.exit(main())
