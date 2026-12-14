#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""批量数据接入（回流入口）：把「一批新采集数据」接进同一条质检流水线。

定位
    这是编排层，不是质检层。validator / policy / cleaner 的判定逻辑一行不改，
    每批只是调用一次 `python -m main`（子进程隔离），然后把结论记进 ledger。

设计约束
    - 一个批次 = 收件箱下的一个子目录 = 一份完整的 LeRobot 数据集；
    - 默认只出报告和复核队列（--skip-clean），清洗由人工或下游按需触发；
    - accepted 只写清单指针，不物理拷贝/合并数据（跨集索引重映射风险太高）；
    - 幂等键是批次内容指纹，重复投递不会重复质检；
    - 一批失败不阻断后续批，退出码 6 表示本轮有失败批。

批级状态机
    discovered -> accepted      无 drop / review 级 episode（可能含 repair）
               -> needs_review  有 drop 或 review 级，交人工裁决
               -> rejected      目录结构不合法（缺 meta/、格式错误）
               -> failed        流水线异常 / 超时，可用 --retry-failed 重试

飞轮元数据（可选，缺失即「未知」，不影响任何现有判定）
    批次根目录可放 flywheel.json：{"round": "r1", "policy_version": "v3",
    "collection_mode": "intervention", "intervention_of": "r0/ep42"}；
    命令行 --round / --policy-version / --collection-mode / --intervention-of
    是本轮所有批的默认值，批次内文件优先。这些字段只进 ledger、报告与卡片，
    不参与分类、幂等和退出码。每轮结束写 <work>/flywheel_report.json，
    记录本轮构成（来源/模式/被纠正清单）与相对上一轮的增量。

用法
    python -m pipeline.ingest --inbox ./inbox --work ./ingest_work
    python -m pipeline.ingest --inbox ./inbox --work ./ingest_work --status
    python -m pipeline.ingest --inbox ./inbox --work ./ingest_work --dry-run
    python -m pipeline.ingest --inbox ./inbox --work ./ingest_work --retry-failed
    python -m pipeline.ingest --inbox ./inbox --work ./ingest_work \\
        --round r1 --policy-version v3 --collection-mode teleop

目录契约
    inbox/<批次>/{meta,data,videos}   # 只读，不被本工具修改
    inbox/<批次>/flywheel.json        # 可选：批级飞轮元数据（不在 meta/ 内，不影响指纹）
    ingest_work/<批次>__<指纹8位>/     # 每批独立的 output_dir（报告/复核队列/日志）
    ingest_work/queue/{accepted,needs_review,rejected,failed}/<指纹>.json
    ingest_work/ingest_ledger.jsonl    # append-only，每批每次处理一行
    ingest_work/flywheel/<轮次>.json  # 每轮一份快照
    ingest_work/flywheel_report.json  # 最近一轮（同时写一份到上一条路径）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .policy import REVIEW_QUEUE_FILENAME

LOG = logging.getLogger("pipeline.ingest")

#: ledger 行格式版本；将来字段变动时用于兼容旧记录
LEDGER_SCHEMA_VERSION = 1
#: 仓库根目录：子进程用 `python -m main` 启动，保证与手动执行完全同一条链路
REPO_ROOT = Path(__file__).resolve().parent.parent
#: 批级状态（也是 queue/ 下的子目录名）
STATUSES = ("accepted", "needs_review", "rejected", "failed")
#: 这些状态已有定论，默认不再重跑（--force / --retry-failed 可覆盖）
FINAL_STATUSES = ("accepted", "needs_review", "rejected")
#: 批级飞轮元数据文件名（放在批次根目录，不参与内容指纹）
FLYWHEEL_FILENAME = "flywheel.json"
#: 允许的采集模式；其它值原样透传，不阻断处理
COLLECTION_MODES = ("teleop", "autonomous", "intervention")
#: 飞轮元数据字段（顺序即报告/卡片中的展示顺序）
FLYWHEEL_FIELDS = ("round", "policy_version", "collection_mode", "intervention_of")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _sha1_file(path: Path) -> str:
    """分块读文件算 sha1，避免把大 parquet 一次性读进内存。"""
    digest = hashlib.sha1()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """先写临时文件再替换：中途崩溃不会留下半截 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- 飞轮元数据


def _clean_flywheel(raw: dict[str, Any]) -> dict[str, str]:
    """只保留已知字段的非空字符串值；未知字段忽略，缺失即未知。"""
    meta: dict[str, str] = {}
    for key in FLYWHEEL_FIELDS:
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            meta[key] = value.strip()
    return meta


def resolve_flywheel_meta(
    batch_dir: str | Path, defaults: dict[str, Any] | None = None
) -> dict[str, str]:
    """合并「命令行默认值」与「批次根目录 flywheel.json」，批次内文件优先。

    文件不存在返回命令行默认值（可能为空）；文件损坏只告警、退回默认值，
    不让元数据问题阻断数据接入。
    """
    meta = _clean_flywheel(defaults or {})
    path = Path(batch_dir) / FLYWHEEL_FILENAME
    if not path.is_file():
        return meta
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOG.warning("批次 %s 的 %s 无法解析，已忽略：%s", Path(batch_dir).name,
                    FLYWHEEL_FILENAME, exc)
        return meta
    if not isinstance(raw, dict):
        LOG.warning("批次 %s 的 %s 不是 JSON 对象，已忽略", Path(batch_dir).name,
                    FLYWHEEL_FILENAME)
        return meta
    meta.update(_clean_flywheel(raw))
    mode = meta.get("collection_mode")
    if mode and mode not in COLLECTION_MODES:
        LOG.warning("批次 %s 的 collection_mode=%r 不在 %s 内，按原值记录",
                    Path(batch_dir).name, mode, "/".join(COLLECTION_MODES))
    return meta


# --------------------------------------------------------------------------- 批指纹


def batch_fingerprint(batch_dir: str | Path) -> str:
    """计算批次内容指纹，作为幂等键。

    为什么不用整目录哈希
        视频动辄几百 MB，逐字节哈希成本太高；而 mtime 在复制/解压后会变，
        用它做去重会导致「同一批重新投递」被当成新批。

    现在的口径
        - meta/ 下所有文件：内容 sha1（体积小，且元数据最能代表一句「这是哪份数据」）；
        - data/*.parquet：相对路径 + 字节数（不读内容）；
        - videos/*.mp4：相对路径 + 字节数。

    已知边界
        原地把 parquet 改写成同样大小的文件，指纹发现不了。这种精度对「批次级
        去重」够用；帧级完整性本来就该由 validator 判定，不该由指纹承担。
    """
    root = Path(batch_dir).resolve()
    meta_dir = root / "meta"
    if not meta_dir.is_dir():
        raise ValueError(f"缺少 meta/ 目录: {root}")

    entries: list[str] = []
    for path in sorted(meta_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            entries.append(f"meta:{rel}:{_sha1_file(path)}")

    data_dir = root / "data"
    if data_dir.is_dir():
        for path in sorted(data_dir.rglob("*.parquet")):
            rel = path.relative_to(root).as_posix()
            entries.append(f"data:{rel}:{path.stat().st_size}")

    video_dir = root / "videos"
    if video_dir.is_dir():
        for path in sorted(video_dir.rglob("*.mp4")):
            rel = path.relative_to(root).as_posix()
            entries.append(f"video:{rel}:{path.stat().st_size}")

    if not any(entry.startswith("data:") for entry in entries):
        # 空批不直接判死：可能只有 meta，交给下游流水线给出更准确的错误
        LOG.warning("批次 %s 没有 data/*.parquet，指纹只含元数据", root.name)

    return _sha1_text("\n".join(entries))


# --------------------------------------------------------------------------- 分类


def classify_summary(summary: dict[str, Any]) -> tuple[str, str]:
    """按质量报告的 summary 给批次定性。

    规则很简单，刻意不做「drop 占比阈值」这类可调参数：
    - 有 drop 级 → 整批交人工，不自动放行（回流阶段不允许静默丢数据）；
    - 只有 review 级 → 同样交人工；
    - 只有 repair 级 → 自动放行，但备注「入队后需跑清洗」。
    """
    disposition = summary.get("disposition") or {}
    drop = int(disposition.get("drop", 0) or 0)
    review = int(disposition.get("review", 0) or 0)
    repair = int(disposition.get("repair", 0) or 0)
    total = int(summary.get("total_episodes", 0) or 0)

    if total == 0:
        return "rejected", "空批次（0 个 episode）"
    if drop > 0:
        return "needs_review", f"{drop} 个 drop 级 episode，需人工决定整批去留"
    if review > 0:
        return "needs_review", f"{review} 个 review 级 episode 待复核"
    if repair > 0:
        return "accepted", f"{repair} 个可修复 episode，入队后需跑清洗再训练"
    return "accepted", "无 drop / review 级 episode"


# --------------------------------------------------------------------------- ledger


@dataclass
class LedgerRecord:
    """ledger 的一行：一次「批处理」的完整结论。"""

    fingerprint: str
    batch: str
    status: str
    dataset_path: str
    reason: str = ""
    output_dir: str | None = None
    report: str | None = None
    review_queue: str | None = None
    log: str | None = None
    episodes: int | None = None
    frames: int | None = None
    disposition: dict[str, int] = field(default_factory=dict)
    #: 飞轮元数据（round / policy_version / collection_mode / intervention_of），
    #: 可为空 dict；旧记录没有该字段时按空处理
    flywheel: dict[str, str] = field(default_factory=dict)
    exit_code: int | None = None
    elapsed_sec: float | None = None
    updated_at: str = field(default_factory=_now)
    schema_version: int = LEDGER_SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "batch": self.batch,
            "status": self.status,
            "dataset_path": self.dataset_path,
            "reason": self.reason,
            "output_dir": self.output_dir,
            "report": self.report,
            "review_queue": self.review_queue,
            "log": self.log,
            "episodes": self.episodes,
            "frames": self.frames,
            "disposition": self.disposition,
            "flywheel": self.flywheel,
            "exit_code": self.exit_code,
            "elapsed_sec": self.elapsed_sec,
            "updated_at": self.updated_at,
        }


class IngestLedger:
    """append-only 的 JSONL ledger：只追加、不改写，便于审计和事后复盘。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.records: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        for lineno, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                # 单行损坏不应让整个 ledger 不可用；后续仍可追加新记录
                LOG.warning("ledger 第 %d 行无法解析，已跳过: %s", lineno, self.path)
                continue
            if isinstance(item, dict) and item.get("fingerprint"):
                self.records.append(item)

    def append(self, record: LedgerRecord | dict[str, Any]) -> dict[str, Any]:
        payload = record.as_dict() if isinstance(record, LedgerRecord) else dict(record)
        payload["schema_version"] = LEDGER_SCHEMA_VERSION
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            fh.flush()
            # 掉电时最多丢最后一行，不会出现半行 JSON 被下次 load 当成损坏
            os.fsync(fh.fileno())
        self.records.append(payload)
        return payload

    def latest(self) -> dict[str, dict[str, Any]]:
        """每个指纹的最后一条记录（append-only 下最后写入者胜出）。"""
        out: dict[str, dict[str, Any]] = {}
        for record in self.records:
            out[str(record["fingerprint"])] = record
        return out

    def summary(self) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
        latest = self.latest()
        counts = {status: 0 for status in STATUSES}
        for record in latest.values():
            status = str(record.get("status"))
            counts[status] = counts.get(status, 0) + 1
        return counts, latest


# --------------------------------------------------------------------------- 队列指针


def write_pointer(queue_root: Path, record: dict[str, Any]) -> Path:
    """在 queue/<status>/<指纹>.json 写一份指针，并清掉该批在其它状态下的旧指针。

    只写指针不搬数据：报告和清洗产物都还在 per-batch output_dir 里。
    """
    fingerprint = str(record["fingerprint"])
    status = str(record["status"])
    for other in STATUSES:
        if other != status:
            (queue_root / other / f"{fingerprint}.json").unlink(missing_ok=True)
    dest = queue_root / status / f"{fingerprint}.json"
    _write_json_atomic(dest, record)
    return dest


# --------------------------------------------------------------------------- 单批执行


@dataclass
class PipelineRun:
    """子进程执行结果（不直接暴露 CompletedProcess，测试可替换）。"""

    returncode: int
    log_path: Path
    timed_out: bool = False


def run_pipeline(
    batch_dir: str | Path,
    output_dir: str | Path,
    *,
    config: str | Path | None = None,
    on_review: str = "keep",
    workers: int = 1,
    with_plots: bool = False,
    timeout: float | None = None,
) -> PipelineRun:
    """对单个批次跑一次完整质检流水线（子进程，崩溃不传染下一批）。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "main",
        "--dataset_path", str(batch_dir),
        "--output_dir", str(output_dir),
        # 回流阶段默认不清洗：先出报告和复核队列，清洗由人工或下游按需触发
        "--skip-clean",
    ]
    if not with_plots:
        cmd.append("--skip-plots")
    if config:
        cmd.extend(["--config", str(config)])
    if on_review != "keep":
        cmd.extend(["--on-review", on_review])
    if workers and workers > 1:
        cmd.extend(["--workers", str(workers)])

    env = dict(os.environ)
    # 子进程输出重定向到文件；Windows 控制台默认 cp936，显式要求 UTF-8
    env["PYTHONIOENCODING"] = "utf-8"
    # 未安装成本包时（直接跑源码），保证子进程能 import main 与 pipeline
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    log_path = output_dir / "ingest_pipeline.log"
    timed_out = False
    with log_path.open("w", encoding="utf-8") as fh:
        try:
            proc = subprocess.run(
                cmd, cwd=str(REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT,
                env=env, timeout=timeout,
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            code = -1
    return PipelineRun(returncode=code, log_path=log_path, timed_out=timed_out)


def _read_quality_report(output_dir: Path) -> dict[str, Any] | None:
    """读整份报告：summary 在 summary 里，总帧数在 dataset 段（不在 summary 里）。"""
    report_path = output_dir / "quality_report.json"
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def ingest_one(
    batch_dir: str | Path,
    *,
    fingerprint: str,
    work_root: Path,
    queue_root: Path,
    ledger: IngestLedger,
    config: str | Path | None = None,
    on_review: str = "keep",
    workers: int = 1,
    with_plots: bool = False,
    force: bool = False,
    timeout: float | None = None,
    runner: Callable[..., PipelineRun] | None = None,
    flywheel: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """处理单个批次：跑流水线 → 定性 → 写 ledger 与队列指针。

    runner 参数只为测试注入；生产路径就是 run_pipeline。
    flywheel 为空 dict 表示该批没有轮次元数据（旧批次 / 未提供）。
    """
    batch = Path(batch_dir)
    flywheel_meta = _clean_flywheel(flywheel or {})
    batch_id = f"{batch.name}__{fingerprint[:8]}"
    output_dir = work_root / batch_id
    if force and output_dir.exists():
        # 强制重跑时先清掉旧产物，避免残留的复核队列/报告混进新结论
        shutil.rmtree(output_dir)

    runner = runner or run_pipeline
    started = time.time()
    try:
        run = runner(
            batch, output_dir,
            config=config, on_review=on_review, workers=workers,
            with_plots=with_plots, timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001 - 编排层异常不能中断整个收件箱
        record = LedgerRecord(
            fingerprint=fingerprint, batch=batch.name, status="failed",
            dataset_path=str(batch.resolve()), output_dir=str(output_dir),
            reason=f"编排异常: {type(exc).__name__}: {exc}", flywheel=flywheel_meta,
        )
        ledger.append(record)
        write_pointer(queue_root, record.as_dict())
        LOG.error("批次 %s 编排失败: %s", batch.name, exc)
        return record.as_dict()

    if flywheel_meta:
        # 落一份到本批 output_dir：卡片按同目录就近读取，也便于人工审计
        _write_json_atomic(output_dir / FLYWHEEL_FILENAME, flywheel_meta)

    elapsed = round(time.time() - started, 2)
    report = _read_quality_report(output_dir)
    summary = (report or {}).get("summary")
    if not isinstance(summary, dict):
        summary = None

    if run.returncode in (0, 6) and summary is not None:
        status, reason = classify_summary(summary)
        if run.returncode == 6:
            reason += "（链路降级：部分阶段失败，详见日志）"
        disposition = {
            str(k): int(v) for k, v in (summary.get("disposition") or {}).items()
        }
        # 总帧数在报告的 dataset 段，summary 里只有 drop/trim/remaining 的分解
        frames = int(((report or {}).get("dataset") or {}).get("total_frames", 0) or 0)
        review_path = output_dir / REVIEW_QUEUE_FILENAME
        record = LedgerRecord(
            fingerprint=fingerprint,
            batch=batch.name,
            status=status,
            dataset_path=str(batch.resolve()),
            reason=reason,
            output_dir=str(output_dir),
            report=str(output_dir / "quality_report.json"),
            review_queue=str(review_path) if review_path.is_file() else None,
            log=str(run.log_path),
            episodes=int(summary.get("total_episodes", 0) or 0),
            frames=frames,
            disposition=disposition,
            flywheel=flywheel_meta,
            exit_code=run.returncode,
            elapsed_sec=elapsed,
        )
    elif run.returncode == 2:
        record = LedgerRecord(
            fingerprint=fingerprint, batch=batch.name, status="rejected",
            dataset_path=str(batch.resolve()), reason="输入不合法（格式/配置/路径），见日志",
            output_dir=str(output_dir), log=str(run.log_path), flywheel=flywheel_meta,
            exit_code=run.returncode, elapsed_sec=elapsed,
        )
    elif run.timed_out:
        record = LedgerRecord(
            fingerprint=fingerprint, batch=batch.name, status="failed",
            dataset_path=str(batch.resolve()), reason=f"流水线超时（>{timeout}s）",
            output_dir=str(output_dir), log=str(run.log_path), flywheel=flywheel_meta,
            exit_code=run.returncode, elapsed_sec=elapsed,
        )
    elif run.returncode in (0, 6) and summary is None:
        record = LedgerRecord(
            fingerprint=fingerprint, batch=batch.name, status="failed",
            dataset_path=str(batch.resolve()),
            reason="流水线退出成功但缺少 quality_report.json",
            output_dir=str(output_dir), log=str(run.log_path), flywheel=flywheel_meta,
            exit_code=run.returncode, elapsed_sec=elapsed,
        )
    else:
        record = LedgerRecord(
            fingerprint=fingerprint, batch=batch.name, status="failed",
            dataset_path=str(batch.resolve()),
            reason=f"流水线失败，退出码 {run.returncode}",
            output_dir=str(output_dir), log=str(run.log_path), flywheel=flywheel_meta,
            exit_code=run.returncode, elapsed_sec=elapsed,
        )

    ledger.append(record)
    write_pointer(queue_root, record.as_dict())
    return record.as_dict()


# --------------------------------------------------------------------------- 飞轮报告


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _mode_of(record: dict[str, Any]) -> str:
    return str((record.get("flywheel") or {}).get("collection_mode") or "unknown")


def _compact_round(report: dict[str, Any]) -> dict[str, Any]:
    """只保留跨轮对比需要的聚合量。"""
    return {
        "round": report.get("round"),
        "generated_at": report.get("generated_at"),
        "batches": _as_int(report.get("batches")),
        "episodes": _as_int(report.get("episodes")),
        "frames": _as_int(report.get("frames")),
        "status": dict(report.get("status") or {}),
        "disposition": dict(report.get("disposition") or {}),
    }


def _delta(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, int]:
    out = {
        key: _as_int(current.get(key)) - _as_int(previous.get(key))
        for key in ("batches", "episodes", "frames")
    }
    for section in ("status", "disposition"):
        for key in set(current.get(section) or {}) | set(previous.get(section) or {}):
            out[key] = _as_int((current.get(section) or {}).get(key)) - _as_int(
                (previous.get(section) or {}).get(key)
            )
    return out


def build_flywheel_report(
    records: list[dict[str, Any]],
    *,
    round_id: str | None = None,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """汇总本轮处理的批：构成、被纠正清单、与上一轮的增量。

    records 就是本轮写进 ledger 的行；缺 flywheel 字段的旧批计入 ``unknown`` 模式，
    不做任何推断，也不参与「被纠正」列表。
    """
    status_counts = {status: 0 for status in STATUSES}
    disposition = {"keep": 0, "repair": 0, "review": 0, "drop": 0}
    episodes = frames = 0
    by_mode: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    interventions: list[dict[str, Any]] = []

    for record in records:
        status = str(record.get("status") or "failed")
        status_counts[status] = status_counts.get(status, 0) + 1
        record_episodes = _as_int(record.get("episodes"))
        record_frames = _as_int(record.get("frames"))
        episodes += record_episodes
        frames += record_frames

        record_disposition = record.get("disposition") or {}
        for key in disposition:
            disposition[key] += _as_int(record_disposition.get(key))

        mode = _mode_of(record)
        bucket = by_mode.setdefault(
            mode, {"batches": 0, "episodes": 0, "frames": 0,
                   "disposition": {key: 0 for key in disposition}}
        )
        bucket["batches"] += 1
        bucket["episodes"] += record_episodes
        bucket["frames"] += record_frames
        for key in disposition:
            bucket["disposition"][key] += _as_int(record_disposition.get(key))

        meta = record.get("flywheel") or {}
        sources.append({
            "batch": record.get("batch"),
            "status": status,
            "mode": mode,
            "round": meta.get("round"),
            "policy_version": meta.get("policy_version"),
            "episodes": record_episodes,
        })
        if meta.get("collection_mode") == "intervention" or meta.get("intervention_of"):
            interventions.append({
                "batch": record.get("batch"),
                "intervention_of": meta.get("intervention_of"),
                "policy_version": meta.get("policy_version"),
                "status": status,
            })

    rounds = sorted({str((r.get("flywheel") or {}).get("round")) for r in records}
                    - {"None"})
    policy_versions = sorted({str((r.get("flywheel") or {}).get("policy_version"))
                              for r in records} - {"None"})
    current = {
        "round": round_id or (rounds[0] if len(rounds) == 1 else None),
        "policy_versions": policy_versions,
        "batches": len(records),
        "episodes": episodes,
        "frames": frames,
        "status": status_counts,
        "disposition": disposition,
        "by_mode": by_mode,
        "sources": sources,
        "interventions": interventions,
        "previous": _compact_round(previous) if previous else None,
        "delta": None,
        "generated_at": _now(),
    }
    if previous:
        current["delta"] = _delta(current, current["previous"])
    return current


def load_previous_report(work_root: str | Path) -> dict[str, Any] | None:
    """读上一次运行留下的 flywheel_report.json；没有或损坏时返回 None。"""
    path = Path(work_root) / "flywheel_report.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _single_round(records: list[dict[str, Any]]) -> str | None:
    """本次运行的批恰好都属于同一轮时返回该轮次，否则 None（不猜）。"""
    rounds = {
        str((record.get("flywheel") or {}).get("round"))
        for record in records
    } - {"None"}
    return rounds.pop() if len(rounds) == 1 else None


def round_records(ledger: IngestLedger, round_id: str) -> list[dict[str, Any]]:
    """从 ledger 取某一轮的全部批次（同一批名以最后写入者为准）。

    快照描述的是「整轮」而不是「本次运行」：cron 用 --retry-failed 补跑、
    或分几次 --limit 接入时，本次运行只含少量批，直接拿本次记录写快照会把
    同轮先前成功的批挤掉。按批名去重，避免内容变更后重新投递（新指纹）的
    同一批被重复计数。
    """
    per_batch: dict[str, dict[str, Any]] = {}
    for record in ledger.latest().values():
        if str((record.get("flywheel") or {}).get("round") or "") != round_id:
            continue
        name = str(record.get("batch") or "")
        current = per_batch.get(name)
        if current is None or str(record.get("updated_at") or "") >= str(
            current.get("updated_at") or ""
        ):
            per_batch[name] = record
    return [per_batch[name] for name in sorted(per_batch)]


def load_previous_round_report(
    work_root: str | Path, *, exclude_round: str | None = None
) -> dict[str, Any] | None:
    """取「上一个不同轮次」的快照作为对比基准。

    同一轮重跑时不能拿自己当 previous，否则 delta 恒为 0，还会掩盖真实变化。
    exclude_round 为空（本轮没有轮次标识）时退回读最新的 flywheel_report.json。
    """
    work = Path(work_root)
    if exclude_round is None:
        return load_previous_report(work)
    rounds_dir = work / "flywheel"
    candidates: list[dict[str, Any]] = []
    if rounds_dir.is_dir():
        for path in rounds_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("round") != exclude_round:
                candidates.append(data)
    if not candidates:
        return None
    candidates.sort(key=lambda item: str(item.get("generated_at") or ""))
    return candidates[-1]


def write_flywheel_report(work_root: str | Path, report: dict[str, Any]) -> Path:
    """写本轮快照 + 最新指针；轮次名会做文件名安全化。"""
    work = Path(work_root)
    rounds_dir = work / "flywheel"
    rounds_dir.mkdir(parents=True, exist_ok=True)
    label = str(report.get("round") or report.get("generated_at") or "latest")
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in label)
    path = rounds_dir / f"{safe}.json"
    _write_json_atomic(path, report)
    _write_json_atomic(work / "flywheel_report.json", report)
    return path


# --------------------------------------------------------------------------- CLI


def discover_batches(inbox: Path) -> list[Path]:
    """收件箱下每个非隐藏子目录算一个批次，按名字排序保证执行顺序稳定。"""
    if not inbox.is_dir():
        raise NotADirectoryError(f"收件箱不存在: {inbox}")
    return sorted(
        (path for path in inbox.iterdir() if path.is_dir() and not path.name.startswith(".")),
        key=lambda path: path.name,
    )


def _setup_logging(verbose: bool) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="[%(asctime)s] %(levelname)-7s %(name)-14s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def _print_status(ledger: IngestLedger) -> int:
    counts, latest = ledger.summary()
    print(f"ledger: {ledger.path}  （{len(ledger.records)} 条记录 / {len(latest)} 个批）")
    for status in STATUSES:
        print(f"  {status:<12} {counts.get(status, 0)}")
    pending = [rec for rec in latest.values() if rec.get("status") == "needs_review"]
    if pending:
        print("待复核批次：")
        for rec in sorted(pending, key=lambda item: str(item.get("batch"))):
            print(f"  - {rec.get('batch')}  -> {rec.get('report') or '（无报告）'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lerobot-data-quality-ingest",
        description="批量接入：收件箱每批跑一次质检，按 accepted/needs_review/rejected/failed 入队",
    )
    ap.add_argument("--inbox", required=True,
                    help="收件箱根目录：每个子目录 = 一份完整 LeRobot 数据集 = 一个批次")
    ap.add_argument("--work", default="ingest_work",
                    help="每批独立 output_dir 的根目录（不能位于 inbox 内）")
    ap.add_argument("--ledger", default=None, help="ledger 路径（默认 <work>/ingest_ledger.jsonl）")
    ap.add_argument("--queue", default=None, help="队列指针根目录（默认 <work>/queue）")
    ap.add_argument("--config", default=None, help="质检策略配置（透传给 main.py）")
    ap.add_argument("--on-review", choices=("keep", "drop"), default="keep",
                    help="未复核 warning 的处置（透传给 main.py）")
    ap.add_argument("--workers", type=int, default=1, help="每批内部的并发进程数")
    ap.add_argument("--with-plots", action="store_true", help="生成可视化（默认跳过，回流阶段不需要）")
    ap.add_argument("--limit", type=int, default=None, help="本轮最多处理多少个新批")
    ap.add_argument("--timeout", type=float, default=None, help="单批流水线超时秒数")
    ap.add_argument("--force", action="store_true", help="无视 ledger 已定论的状态，全部重跑")
    ap.add_argument("--retry-failed", action="store_true", help="重跑上次失败的批")
    ap.add_argument("--round", default=None,
                    help="本轮轮次标识（如 r1），作为各批默认值写入 ledger 与飞轮报告")
    ap.add_argument("--policy-version", default=None,
                    help="本轮数据对应的训练策略版本（如 v3），批内 flywheel.json 可覆盖")
    ap.add_argument("--collection-mode", choices=COLLECTION_MODES, default=None,
                    help="采集模式：teleop / autonomous / intervention")
    ap.add_argument("--intervention-of", default=None,
                    help="干预数据所纠正的对象（如 r0/ep42）")
    ap.add_argument("--dry-run", action="store_true", help="只发现和展示计划，不跑流水线、不写 ledger")
    ap.add_argument("--status", action="store_true", help="只打印 ledger 汇总，不处理任何批")
    ap.add_argument("--verbose", "-v", action="store_true", help="输出 DEBUG 日志")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)

    inbox = Path(args.inbox).expanduser()
    if not inbox.is_dir():
        print(f"收件箱不存在或不是目录: {inbox}", file=sys.stderr)
        return 2

    work = Path(args.work).expanduser()
    inbox_resolved = inbox.resolve()

    ledger_path = Path(args.ledger).expanduser() if args.ledger else work / "ingest_ledger.jsonl"
    queue_root = Path(args.queue).expanduser() if args.queue else work / "queue"
    # 产物路径落在 inbox 内，会被下一轮当成新批次；ledger 与 queue 同样要拦
    for label, path in (("--work", work), ("--ledger", ledger_path), ("--queue", queue_root)):
        resolved = path.resolve()
        if resolved == inbox_resolved or inbox_resolved in resolved.parents:
            print(f"{label} 不能等于或位于 inbox 内部（否则产物会被当成新批次）",
                  file=sys.stderr)
            return 2

    ledger = IngestLedger(ledger_path)

    if args.status:
        return _print_status(ledger)

    try:
        batches = discover_batches(inbox)
    except OSError as exc:
        print(f"扫描收件箱失败: {exc}", file=sys.stderr)
        return 2

    if not batches:
        print(f"收件箱为空: {inbox}")
        return 0

    latest = ledger.latest()
    processed = skipped = failed = 0
    # 命令行只提供本轮默认值，批次根目录的 flywheel.json 优先
    flywheel_defaults = {
        "round": args.round,
        "policy_version": args.policy_version,
        "collection_mode": args.collection_mode,
        "intervention_of": args.intervention_of,
    }
    run_records: list[dict[str, Any]] = []

    for batch in batches:
        if args.limit is not None and processed >= args.limit:
            break

        batch_error: Exception | None = None
        try:
            fingerprint = batch_fingerprint(batch)
        except (OSError, ValueError) as exc:
            # 指纹算不出来通常意味着目录结构不合法（最常见是缺 meta/）。
            # 用目录名兜底生成一个稳定 key，保证这条记录可审计、不会每轮重复写。
            fingerprint = "invalid-" + _sha1_text(batch.name)[:12]
            batch_error = exc

        previous = latest.get(fingerprint)
        if not args.force and previous:
            status = str(previous.get("status"))
            if status in FINAL_STATUSES:
                print(f"  [skip] {batch.name}: 已处理为 {status}（--force 可重跑）")
                skipped += 1
                continue
            if status == "failed" and not args.retry_failed:
                print(f"  [skip] {batch.name}: 上次失败，--retry-failed 可重试")
                skipped += 1
                continue

        if args.dry_run:
            if batch_error is not None:
                print(f"  [would-reject] {batch.name}: {batch_error}")
            else:
                action = "reprocess" if previous else "process"
                previous_label = f"（上次 {previous.get('status')}）" if previous else ""
                print(f"  [would-{action}] {batch.name} {fingerprint[:8]}{previous_label}")
            continue

        flywheel_meta = resolve_flywheel_meta(batch, flywheel_defaults)

        if batch_error is not None:
            record = LedgerRecord(
                fingerprint=fingerprint, batch=batch.name, status="rejected",
                dataset_path=str(batch.resolve()), reason=f"批结构不合法: {batch_error}",
                flywheel=flywheel_meta,
            )
            ledger.append(record)
            write_pointer(queue_root, record.as_dict())
            latest[fingerprint] = record.as_dict()
            run_records.append(record.as_dict())
            processed += 1
            print(f"  [rejected] {batch.name}: {batch_error}")
            continue

        record = ingest_one(
            batch,
            fingerprint=fingerprint,
            work_root=work,
            queue_root=queue_root,
            ledger=ledger,
            config=args.config,
            on_review=args.on_review,
            workers=args.workers,
            with_plots=args.with_plots,
            force=args.force,
            timeout=args.timeout,
            flywheel=flywheel_meta,
        )
        processed += 1
        latest[fingerprint] = record
        run_records.append(record)
        if record["status"] == "failed":
            failed += 1
        print(f"  [{record['status']}] {batch.name}: {record['reason']}")

    counts, _ = ledger.summary()

    print()
    print(f"本轮处理 {processed} 个批，跳过 {skipped} 个（快照: {ledger_path}）")
    print("累计状态：" + "  ".join(f"{status}={counts.get(status, 0)}" for status in STATUSES))
    if run_records:
        # 本轮可能分多次接入（--retry-failed / --limit / 同轮补投），快照按
        # ledger 里的「整轮」聚合，而不是只看本次运行的记录。
        resolved_round = args.round or _single_round(run_records)
        report_records = run_records
        if resolved_round:
            same_round = round_records(ledger, resolved_round)
            if same_round:
                report_records = same_round
        report = build_flywheel_report(
            report_records, round_id=resolved_round,
            previous=load_previous_round_report(work, exclude_round=resolved_round),
        )
        report_path = write_flywheel_report(work, report)
        print(f"飞轮报告: {report_path}（{report['batches']} 批 / {report['episodes']} ep"
              f" / 干预 {len(report['interventions'])} 条）")
    if counts.get("needs_review"):
        print(f"待复核指针: {queue_root / 'needs_review'}")
    if failed:
        # 与 main.py 的 degraded 语义一致：有批失败时不能当作本轮整体成功
        print(f"本轮有 {failed} 个批失败，退出码 6（--retry-failed 可重试）")
        return 6
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
