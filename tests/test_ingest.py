"""批量回流接入（pipeline.ingest）的单测。

策略：流水线本身用注入的 fake runner 代替，只验证编排层——
指纹、分类、ledger、幂等、坏批隔离、retry / force 语义。
真实子进程链路由手工 smoke（README 的回流接入一节）覆盖。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pipeline import ingest as ingest_mod
from pipeline.ingest import (
    IngestLedger,
    PipelineRun,
    batch_fingerprint,
    classify_summary,
    discover_batches,
    ingest_one,
    main,
)

from conftest import build_dataset, smooth_episode


def _make_batch(root: Path, seed: int = 0, episodes: int = 2) -> Path:
    """造一个最小合法批次（无视频，够 load_dataset 用）。"""
    return build_dataset(
        root,
        {ep: smooth_episode(40, offset=ep * 0.3, seed=seed + ep) for ep in range(episodes)},
    )


def _summary(*, total: int = 2, drop: int = 0, review: int = 0, repair: int = 0) -> dict:
    keep = total - drop - review - repair
    return {
        "total_episodes": total,
        "total_frames": total * 40,
        "disposition": {"keep": keep, "repair": repair, "review": review, "drop": drop},
    }


def _fake_runner(exit_code: int = 0, summary: dict | None = None):
    """返回 (runner, calls)；runner 不跑真流水线，只落一份最小报告。"""
    calls: list[dict] = []

    def runner(batch_dir, output_dir, **kwargs):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        calls.append({"batch": Path(batch_dir), "output": output_dir, **kwargs})
        if summary is not None:
            # 真实报告把总帧数放在 dataset 段，summary 里只有处置计数
            (output_dir / "quality_report.json").write_text(
                json.dumps({"dataset": {"total_frames": summary.get("total_frames", 0)},
                            "summary": summary}),
                encoding="utf-8",
            )
            (output_dir / "review_queue.csv").write_text(
                "episode_index,reviewer_disposition\n", encoding="utf-8"
            )
        log = output_dir / "ingest_pipeline.log"
        log.write_text("fake pipeline log", encoding="utf-8")
        return PipelineRun(returncode=exit_code, log_path=log)

    return runner, calls


# --------------------------------------------------------------------------- 指纹


def test_fingerprint_is_stable_and_ignores_mtime(tmp_path):
    batch = _make_batch(tmp_path / "b1")
    fp1 = batch_fingerprint(batch)
    assert batch_fingerprint(batch) == fp1

    # 只改 mtime（模拟复制/解压）不应改变指纹，否则重复投递会被当成新批
    for path in batch.rglob("*"):
        if path.is_file():
            path.touch()
    assert batch_fingerprint(batch) == fp1


def test_fingerprint_changes_when_meta_or_data_size_changes(tmp_path):
    batch = _make_batch(tmp_path / "b1")
    fp1 = batch_fingerprint(batch)

    info = batch / "meta" / "info.json"
    payload = json.loads(info.read_text(encoding="utf-8"))
    payload["fps"] = 60
    info.write_text(json.dumps(payload), encoding="utf-8")
    assert batch_fingerprint(batch) != fp1

    # 元数据改了但没改回来时，再动 parquet 大小也应再次变化
    fp2 = batch_fingerprint(batch)
    parquet = batch / "data" / "chunk-000" / "file-000.parquet"
    with parquet.open("ab") as fh:
        fh.write(b"\x00")
    assert batch_fingerprint(batch) != fp2


def test_fingerprint_requires_meta_dir(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        batch_fingerprint(empty)


# --------------------------------------------------------------------------- 分类


@pytest.mark.parametrize(
    ("summary", "status"),
    [
        (_summary(drop=0, review=0, repair=0), "accepted"),
        (_summary(drop=0, review=0, repair=1), "accepted"),
        (_summary(drop=0, review=1), "needs_review"),
        (_summary(drop=1), "needs_review"),
        ({"total_episodes": 0, "total_frames": 0, "disposition": {}}, "rejected"),
    ],
)
def test_classify_summary(summary, status):
    assert classify_summary(summary)[0] == status


# --------------------------------------------------------------------------- ledger


def test_ledger_append_is_append_only_and_last_wins(tmp_path):
    ledger = IngestLedger(tmp_path / "ledger.jsonl")
    ledger.append(ingest_mod.LedgerRecord(
        fingerprint="fp1", batch="b1", status="failed", dataset_path="/x", reason="boom"
    ))
    ledger.append(ingest_mod.LedgerRecord(
        fingerprint="fp1", batch="b1", status="accepted", dataset_path="/x", reason="ok"
    ))

    assert len(ledger.records) == 2
    counts, latest = ledger.summary()
    assert counts["accepted"] == 1 and counts["failed"] == 0
    assert latest["fp1"]["status"] == "accepted"

    # 重新加载：append-only 的行仍然可读
    reloaded = IngestLedger(tmp_path / "ledger.jsonl")
    assert len(reloaded.records) == 2


def test_ledger_skips_corrupt_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"fingerprint": "a", "status": "accepted"}\nnot-json\n', encoding="utf-8")
    ledger = IngestLedger(path)
    assert len(ledger.records) == 1


# --------------------------------------------------------------------------- 单批


def test_ingest_one_accepted_writes_ledger_and_pointer(tmp_path):
    batch = _make_batch(tmp_path / "inbox" / "b1")
    fp = batch_fingerprint(batch)
    ledger = IngestLedger(tmp_path / "work" / "ledger.jsonl")
    runner, _ = _fake_runner(0, _summary())

    record = ingest_one(
        batch, fingerprint=fp, work_root=tmp_path / "work",
        queue_root=tmp_path / "work" / "queue", ledger=ledger, runner=runner,
    )

    assert record["status"] == "accepted"
    assert record["frames"] == 80  # 总帧数取自报告的 dataset 段
    assert Path(record["report"]).is_file()
    assert Path(record["review_queue"]).is_file()
    assert ledger.latest()[fp]["status"] == "accepted"
    assert (tmp_path / "work" / "queue" / "accepted" / f"{fp}.json").is_file()


def test_ingest_one_drop_goes_to_needs_review(tmp_path):
    batch = _make_batch(tmp_path / "inbox" / "b1")
    fp = batch_fingerprint(batch)
    ledger = IngestLedger(tmp_path / "work" / "ledger.jsonl")
    runner, _ = _fake_runner(0, _summary(drop=1))

    record = ingest_one(
        batch, fingerprint=fp, work_root=tmp_path / "work",
        queue_root=tmp_path / "work" / "queue", ledger=ledger, runner=runner,
    )
    assert record["status"] == "needs_review"
    assert (tmp_path / "work" / "queue" / "needs_review" / f"{fp}.json").is_file()


def test_ingest_one_exit_2_is_rejected(tmp_path):
    batch = _make_batch(tmp_path / "inbox" / "b1")
    fp = batch_fingerprint(batch)
    ledger = IngestLedger(tmp_path / "work" / "ledger.jsonl")
    runner, _ = _fake_runner(2, None)

    record = ingest_one(
        batch, fingerprint=fp, work_root=tmp_path / "work",
        queue_root=tmp_path / "work" / "queue", ledger=ledger, runner=runner,
    )
    assert record["status"] == "rejected"


def test_ingest_one_writes_pointer_into_new_status_only(tmp_path):
    batch = _make_batch(tmp_path / "inbox" / "b1")
    fp = batch_fingerprint(batch)
    queue = tmp_path / "work" / "queue"
    ledger = IngestLedger(tmp_path / "work" / "ledger.jsonl")

    ingest_one(
        batch, fingerprint=fp, work_root=tmp_path / "work", queue_root=queue,
        ledger=ledger, runner=_fake_runner(3, None)[0],
    )
    assert (queue / "failed" / f"{fp}.json").is_file()

    ingest_one(
        batch, fingerprint=fp, work_root=tmp_path / "work", queue_root=queue,
        ledger=ledger, runner=_fake_runner(0, _summary())[0], force=True,
    )
    assert (queue / "accepted" / f"{fp}.json").is_file()
    assert not (queue / "failed" / f"{fp}.json").exists()


# --------------------------------------------------------------------------- 主流程


def test_discover_ignores_hidden_and_files(tmp_path):
    inbox = tmp_path / "inbox"
    (inbox / "b2").mkdir(parents=True)
    (inbox / "b1").mkdir()
    (inbox / ".cache").mkdir()
    (inbox / "note.txt").write_text("x", encoding="utf-8")
    assert [p.name for p in discover_batches(inbox)] == ["b1", "b2"]


def test_main_is_idempotent_for_duplicate_batches(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    b1 = _make_batch(inbox / "b1")
    shutil.copytree(b1, inbox / "b2")  # 同一内容的重复投递

    runner, calls = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)

    assert main(["--inbox", str(inbox), "--work", str(tmp_path / "work")]) == 0
    assert len(calls) == 1  # 第二批因指纹相同被跳过

    ledger = IngestLedger(tmp_path / "work" / "ingest_ledger.jsonl")
    assert len(ledger.records) == 1
    assert ledger.summary()[0]["accepted"] == 1


def test_main_bad_batch_does_not_block_following_batch(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    (inbox / "a_bad").mkdir(parents=True)  # 缺 meta/
    _make_batch(inbox / "b_good")

    runner, _ = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)

    assert main(["--inbox", str(inbox), "--work", str(tmp_path / "work")]) == 0
    counts, latest = IngestLedger(tmp_path / "work" / "ingest_ledger.jsonl").summary()
    assert counts["rejected"] == 1
    assert counts["accepted"] == 1


def test_main_bad_batch_recorded_only_once(tmp_path):
    inbox = tmp_path / "inbox"
    (inbox / "bad").mkdir(parents=True)  # 缺 meta/
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    # 结构性坏批的指纹用目录名兜底，第二轮应命中 rejected 终态而跳过
    assert len(IngestLedger(work / "ingest_ledger.jsonl").records) == 1


def test_main_failed_batch_requires_retry_flag(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    state = {"code": 3, "summary": None}

    def runner(batch_dir, output_dir, **kwargs):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if state["summary"] is not None:
            (output_dir / "quality_report.json").write_text(
                json.dumps({"summary": state["summary"]}), encoding="utf-8"
            )
        log = output_dir / "ingest_pipeline.log"
        log.write_text("fake", encoding="utf-8")
        return PipelineRun(returncode=state["code"], log_path=log)

    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"

    # 第一次：失败，退出码 6
    assert main(["--inbox", str(inbox), "--work", str(work)]) == 6
    ledger = IngestLedger(work / "ingest_ledger.jsonl")
    assert ledger.summary()[0]["failed"] == 1

    # 第二次：不带 --retry-failed，直接跳过（不新增记录）
    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    assert len(ledger.records) == 1

    # 第三次：--retry-failed 且这次成功 → accepted
    state["code"], state["summary"] = 0, _summary()
    assert main(["--inbox", str(inbox), "--work", str(work), "--retry-failed"]) == 0
    assert IngestLedger(work / "ingest_ledger.jsonl").summary()[0]["accepted"] == 1


def test_main_force_reprocesses_accepted_batch(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    runner, calls = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    assert len(calls) == 1  # 默认幂等

    assert main(["--inbox", str(inbox), "--work", str(work), "--force"]) == 0
    assert len(calls) == 2
    assert len(IngestLedger(work / "ingest_ledger.jsonl").records) == 2


def test_main_dry_run_writes_nothing(tmp_path):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work), "--dry-run"]) == 0
    assert not (work / "ingest_ledger.jsonl").exists()
    assert not (work / "queue").exists()


def test_main_limit_stops_after_n_batches(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1", seed=1)
    _make_batch(inbox / "b2", seed=2)
    runner, calls = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)

    assert main(["--inbox", str(inbox), "--work", str(tmp_path / "work"), "--limit", "1"]) == 0
    assert len(calls) == 1


def test_main_rejects_output_paths_inside_inbox(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir(parents=True)
    work = tmp_path / "work"
    assert main(["--inbox", str(inbox), "--work", str(inbox / "work")]) == 2
    assert main(["--inbox", str(inbox), "--work", str(work),
                 "--queue", str(inbox / "queue")]) == 2
    assert main(["--inbox", str(inbox), "--work", str(work),
                 "--ledger", str(inbox / "ledger.jsonl")]) == 2


def test_status_prints_without_processing(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    runner, _ = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"
    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0

    assert main(["--inbox", str(inbox), "--work", str(work), "--status"]) == 0
