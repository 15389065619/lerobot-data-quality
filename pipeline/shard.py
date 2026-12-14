# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""分片算子的统一边界：读分片 → 逐行变换 → 交出结论。

点云扫描原本串行与并发各写一份「遍历分片 / 逐帧求值 / 收集损坏」，口径容易漂移。
这里把「分片怎么切」与「分片怎么算」拆开：

- 业务侧只实现 ``ShardProcessor``：一批行进去，一批结论出来；
- 执行侧由 ``run_shards`` 选 backend——串行按 batch 流式读（内存有界），
  并发按 row group 派给进程池（``pipeline.parallel.run_pool``）。

两条硬约束（与 pipeline.parallel 一致）：processor 必须可 pickle，``process()`` 不得
写盘、不得改共享状态；跨分片的规则（如点云时间跳变）由调用方在归并后统一执行。
这层也是分布式 backend 的接入点：换 Ray Data map_batches 或跨机进程池时只另写一个
driver，业务算子不动。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pyarrow as pa
import pyarrow.parquet as pq

#: 分片标识：(文件路径, 分片序号)；序号 -1 表示「该文件的收尾标记」
ShardKey = tuple[str, int]


@runtime_checkable
class ShardProcessor(Protocol):
    """分片算子：一个分片进，一批行级结论出。

    实现方只需保证纯函数语义——只读入参、只经返回值交出结论。
    """

    def columns(self, path: Path | str, names: list[str]) -> list[str] | None:
        """该分片要读的列；返回 None 表示跳过（缺列属于「不可扫描」，不算损坏）。"""

    def process(self, table: pa.Table | pa.RecordBatch) -> list[Any]:
        """分片内的一批行 → 一批结论（逐帧/逐行），不得写盘。"""


@dataclass
class ShardOutcome:
    """一个分片的处理结果；``error`` 与 ``rows`` 互斥，``closed`` 为文件收尾标记。"""
    file: str
    unit: int = -1
    rows: list[Any] = field(default_factory=list)
    error: dict[str, Any] | None = None
    closed: bool = False


def run_shards(
    files: Iterable[Path],
    processor: ShardProcessor,
    *,
    workers: int = 1,
    batch_size: int = 256,
    desc: str = "分片处理",
    unit: str = "分片",
) -> Iterator[ShardOutcome]:
    """按 backend 执行分片算子，逐分片产出结果（完成顺序，调用方负责归并）。

    workers>1 走进程池、按 row group 切片；否则在主进程按 batch 流式读。
    两种情况都会在文件正常跑完时补一个 ``closed=True`` 的收尾标记，
    调用方据此决定是否落缓存——被提前中断的文件不会收到收尾标记。
    """
    if int(workers) > 1:
        yield from _run_pool(files, processor, workers=int(workers), desc=desc, unit=unit)
    else:
        yield from _run_streaming(files, processor, batch_size=batch_size)


# 串行 backend
def _run_streaming(
    files: Iterable[Path], processor: ShardProcessor, *, batch_size: int
) -> Iterator[ShardOutcome]:
    for path in files:
        key = str(path)
        completed = False
        try:
            pf = pq.ParquetFile(path)
            cols = processor.columns(path, pf.schema_arrow.names)
            if cols is None:
                continue
            for i, batch in enumerate(pf.iter_batches(batch_size=max(1, batch_size), columns=cols)):
                yield ShardOutcome(key, i, processor.process(batch))
            completed = True
        except Exception as exc:  # noqa: BLE001 - 毒数据防冲击：单文件失败不中断整批
            yield ShardOutcome(key, -1, [], {"file": key, "error": str(exc)})
        if completed:
            yield ShardOutcome(key, closed=True)


# 并发 backend
_SHARD_PROCESSOR: ShardProcessor | None = None


def _init_shard_worker(processor: ShardProcessor) -> None:
    """子进程 initializer：算子实例每个进程只注入一次，不随任务重复 pickle。"""
    global _SHARD_PROCESSOR
    _SHARD_PROCESSOR = processor


def _run_row_group(job: ShardKey) -> ShardOutcome:
    """worker：读一个 row group 并交给算子；读取失败作为 corrupted 交回主进程。"""
    path, rg = job
    processor = _SHARD_PROCESSOR
    if processor is None:
        raise RuntimeError("分片 worker 未初始化（initializer 未执行）")
    try:
        pf = pq.ParquetFile(path)
        cols = processor.columns(path, pf.schema_arrow.names)
        if cols is None:
            return ShardOutcome(path, rg, [])
        table = pf.read_row_group(rg, columns=cols)
    except Exception as exc:  # noqa: BLE001 - 与串行一致：损坏分片只记录不上抛
        return ShardOutcome(path, rg, [], {"file": path, "row_group": rg, "error": str(exc)})
    return ShardOutcome(path, rg, processor.process(table))


def _run_pool(
    files: Iterable[Path], processor: ShardProcessor, *, workers: int, desc: str, unit: str
) -> Iterator[ShardOutcome]:
    from .parallel import run_pool

    jobs: list[ShardKey] = []
    broken: set[str] = set()
    touched: list[str] = []
    for path in files:
        key = str(path)
        try:
            pf = pq.ParquetFile(path)
        except Exception as exc:  # noqa: BLE001
            broken.add(key)
            yield ShardOutcome(key, -1, [], {"file": key, "error": str(exc)})
            continue
        if processor.columns(path, pf.schema_arrow.names) is None:
            continue
        touched.append(key)
        for rg in range(pf.metadata.num_row_groups):
            jobs.append((key, rg))

    for outcome in run_pool(
        jobs, _run_row_group, processor, workers,
        desc=desc, unit=unit, initializer=_init_shard_worker,
    ):
        if outcome.error:
            broken.add(outcome.file)
        yield outcome

    # 收尾标记放在最后：并发下分片完成顺序不定，但「文件是否全程无损坏」
    # 只有等所有分片回来才确定，调用方据此决定能不能落缓存
    for key in touched:
        if key not in broken:
            yield ShardOutcome(key, closed=True)
