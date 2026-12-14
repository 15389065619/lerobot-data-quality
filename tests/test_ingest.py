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


def _make_batch(root: Path, seed: int = 0, episodes: int = 2, frames: int = 40) -> Path:
    """造一个最小合法批次（无视频，够 load_dataset 用）。"""
    return build_dataset(
        root,
        {ep: smooth_episode(frames, offset=ep * 0.3, seed=seed + ep) for ep in range(episodes)},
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


# --------------------------------------------------------------------------- 飞轮元数据


def _write_flywheel(batch: Path, **meta) -> None:
    (batch / "flywheel.json").write_text(json.dumps(meta), encoding="utf-8")


def test_flywheel_file_overrides_cli_defaults(tmp_path):
    batch = _make_batch(tmp_path / "inbox" / "b1")
    _write_flywheel(batch, round="r1", collection_mode="intervention",
                    intervention_of="r0/ep7")

    meta = ingest_mod.resolve_flywheel_meta(batch, {"round": "r0", "policy_version": "v2"})
    assert meta == {
        "round": "r1", "policy_version": "v2",
        "collection_mode": "intervention", "intervention_of": "r0/ep7",
    }
    # 坏文件不阻断：退回默认值
    (batch / "flywheel.json").write_text("not-json", encoding="utf-8")
    assert ingest_mod.resolve_flywheel_meta(batch, {"round": "r0"}) == {"round": "r0"}


def test_ingest_one_records_flywheel_and_sidecar(tmp_path):
    batch = _make_batch(tmp_path / "inbox" / "b1")
    fp = batch_fingerprint(batch)
    ledger = IngestLedger(tmp_path / "work" / "ledger.jsonl")
    runner, _ = _fake_runner(0, _summary())

    record = ingest_one(
        batch, fingerprint=fp, work_root=tmp_path / "work",
        queue_root=tmp_path / "work" / "queue", ledger=ledger, runner=runner,
        flywheel={"round": "r1", "policy_version": "v3", "collection_mode": "teleop"},
    )

    assert record["flywheel"]["round"] == "r1"
    assert record["flywheel"]["policy_version"] == "v3"
    # ledger 行与 per-batch output_dir 都留痕，卡片可就近读取
    assert ledger.latest()[fp]["flywheel"]["collection_mode"] == "teleop"
    flywheel_json = json.loads(
        (tmp_path / "work" / f"b1__{fp[:8]}" / "flywheel.json").read_text(encoding="utf-8")
    )
    assert flywheel_json["round"] == "r1"


def test_main_flywheel_report_and_round_delta(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    b1 = _make_batch(inbox / "b1", seed=1)
    # 指纹对 parquet 只算字节数，长度不同才能保证是两批而不是重复投递
    b2 = _make_batch(inbox / "b2", seed=2, frames=45)
    _write_flywheel(b1, round="r1", policy_version="v3", collection_mode="teleop")
    _write_flywheel(b2, round="r1", policy_version="v3",
                    collection_mode="intervention", intervention_of="r0/ep7")
    runner, _ = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    report = json.loads((work / "flywheel_report.json").read_text(encoding="utf-8"))
    assert report["round"] == "r1"
    assert report["batches"] == 2 and report["episodes"] == 4
    assert report["status"]["accepted"] == 2
    assert set(report["by_mode"]) == {"teleop", "intervention"}
    assert [item["intervention_of"] for item in report["interventions"]] == ["r0/ep7"]
    assert report["previous"] is None and report["delta"] is None
    assert (work / "flywheel" / "r1.json").is_file()

    # 第二轮：新增一批 → delta 相对上一轮
    b3 = _make_batch(inbox / "b3", seed=3, frames=50)
    _write_flywheel(b3, round="r2", policy_version="v4", collection_mode="autonomous")
    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    report2 = json.loads((work / "flywheel_report.json").read_text(encoding="utf-8"))
    assert report2["round"] == "r2"
    assert report2["previous"]["round"] == "r1"
    assert report2["delta"]["batches"] == -1  # 本轮 1 批 vs 上一轮 2 批
    assert report2["delta"]["accepted"] == -1


def test_main_old_batch_without_flywheel_is_unknown(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    runner, _ = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work)]) == 0
    ledger = IngestLedger(work / "ingest_ledger.jsonl")
    assert ledger.latest()[next(iter(ledger.latest()))]["flywheel"] == {}
    report = json.loads((work / "flywheel_report.json").read_text(encoding="utf-8"))
    assert set(report["by_mode"]) == {"unknown"}
    assert report["interventions"] == []
    assert report["round"] is None


def test_main_second_run_does_not_rewrite_flywheel_report(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    runner, _ = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work), "--round", "r1"]) == 0
    before = (work / "flywheel_report.json").read_text(encoding="utf-8")

    # 幂等：没有新批时不重跑、不产生新报告（round 也不会被覆写成 r2）
    assert main(["--inbox", str(inbox), "--work", str(work), "--round", "r2"]) == 0
    assert (work / "flywheel_report.json").read_text(encoding="utf-8") == before
    assert len(IngestLedger(work / "ingest_ledger.jsonl").records) == 1


def test_main_cli_flywheel_defaults_apply_to_batches(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    runner, _ = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work), "--round", "r5",
                 "--policy-version", "v8", "--collection-mode", "autonomous"]) == 0
    record = next(iter(IngestLedger(work / "ingest_ledger.jsonl").latest().values()))
    assert record["flywheel"] == {
        "round": "r5", "policy_version": "v8", "collection_mode": "autonomous",
    }
    assert (work / "flywheel" / "r5.json").is_file()


def test_main_dry_run_writes_no_flywheel_report(tmp_path):
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1")
    work = tmp_path / "work"
    assert main(["--inbox", str(inbox), "--work", str(work), "--dry-run"]) == 0
    assert not (work / "flywheel_report.json").exists()
    assert not (work / "flywheel").exists()


def test_retry_failed_keeps_round_snapshot_complete(tmp_path, monkeypatch):
    """--retry-failed 补跑同一轮时，快照必须仍是整轮，而不是只剩补跑的批。

    FLYWHEEL.md 的 cron 示例就是「固定 --round + --retry-failed」。旧实现只拿
    本次运行的记录生成报告并覆盖 <round>.json，同轮先前成功的批会从快照里
    消失，delta 也退化成部分集合之间的比较。
    """
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "good", seed=1)
    _make_batch(inbox / "flaky", seed=2, frames=45)
    normal, _ = _fake_runner(0, _summary())
    state = {"failed_once": False}

    def flaky_runner(batch_dir, output_dir, **kwargs):
        if Path(batch_dir).name == "flaky" and not state["failed_once"]:
            state["failed_once"] = True
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            log = out / "ingest_pipeline.log"
            log.write_text("boom", encoding="utf-8")
            return PipelineRun(returncode=1, log_path=log)
        return normal(batch_dir, output_dir, **kwargs)

    monkeypatch.setattr(ingest_mod, "run_pipeline", flaky_runner)
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work), "--round", "r1"]) == 6
    first = json.loads((work / "flywheel" / "r1.json").read_text(encoding="utf-8"))
    assert first["batches"] == 2 and first["status"]["failed"] == 1

    assert main(["--inbox", str(inbox), "--work", str(work), "--round", "r1",
                 "--retry-failed"]) == 0
    snap = json.loads((work / "flywheel" / "r1.json").read_text(encoding="utf-8"))
    assert snap["batches"] == 2, snap["sources"]
    assert {item["batch"] for item in snap["sources"]} == {"good", "flaky"}
    assert snap["status"]["accepted"] == 2
    assert snap["status"]["failed"] == 0


def test_same_round_second_batch_merges_and_delta_skips_same_round(tmp_path, monkeypatch):
    """同一轮分两次接入时快照应合并；delta 只对「上一个不同轮次」。

    重跑同一轮拿自己当 previous，会把 delta 变成恒等于 0 的噪声。
    """
    inbox = tmp_path / "inbox"
    _make_batch(inbox / "b1", seed=1)
    runner, _ = _fake_runner(0, _summary())
    monkeypatch.setattr(ingest_mod, "run_pipeline", runner)
    work = tmp_path / "work"

    assert main(["--inbox", str(inbox), "--work", str(work), "--round", "r1"]) == 0
    _make_batch(inbox / "b2", seed=2, frames=45)
    assert main(["--inbox", str(inbox), "--work", str(work), "--round", "r1"]) == 0

    snap = json.loads((work / "flywheel" / "r1.json").read_text(encoding="utf-8"))
    assert snap["batches"] == 2
    assert {item["batch"] for item in snap["sources"]} == {"b1", "b2"}
    assert snap["previous"] is None and snap["delta"] is None
