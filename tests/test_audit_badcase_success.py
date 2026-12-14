"""Bad Case × 成功标签审计工具的单测（只测纯函数，不跑质检流水线）。"""

from __future__ import annotations

import json

import pandas as pd

from tools.audit_badcase_success import (
    audit_table,
    build_audit,
    episode_labels,
    main,
    pick_label_column,
    render_markdown,
)


def test_pick_label_column_prefers_success_then_reward():
    assert pick_label_column({"features": {"next.success": {}, "next.reward": {}}}) \
        == "next.success"
    assert pick_label_column({"features": {"next.reward": {}}}) == "next.reward"
    assert pick_label_column({}) is None
    assert pick_label_column({"features": {"next.reward": {}}}, "next.done") == "next.done"


def test_episode_labels_bool_uses_any_frame():
    frame = pd.DataFrame({
        "episode_index": [0, 0, 1, 1],
        "next.success": [False, True, False, False],
    })
    labels = episode_labels(frame, "next.success")
    assert labels[0]["success"] is True
    assert labels[1]["success"] is False
    assert labels[0]["frames"] == 2


def test_episode_labels_reward_uses_last_frame():
    frame = pd.DataFrame({
        "episode_index": [0, 0, 1, 1],
        "next.reward": [0.0, 1.0, 0.5, 0.0],
    })
    labels = episode_labels(frame, "next.reward")
    assert labels[0]["success"] is True
    assert labels[1]["success"] is False


def test_audit_table_separates_unknown_and_counts_false_negative():
    dispositions = {0: "keep", 1: "keep", 2: "drop", 3: "review"}
    labels = {
        0: {"success": True, "last": True, "frames": 10},
        1: {"success": False, "last": 0.0, "frames": 10},
        2: {"success": True, "last": 1.0, "frames": 10},   # 被剔除但成功：潜在误删
    }
    audit = audit_table(dispositions, labels)
    assert audit["total_episodes"] == 4
    assert audit["labelled_episodes"] == 3
    assert audit["unknown_episodes"] == [3]
    assert audit["rows"]["keep"]["success_rate"] == 0.5
    assert audit["rows"]["drop"]["success"] == 1
    assert audit["rows"]["review"]["labelled"] == 0
    assert audit["rows"]["review"]["success_rate"] is None


def test_render_markdown_flags_degenerate_label():
    audit = {
        "dataset": "data/public/pusht",
        "label_column": "next.success",
        "label_rule": "bool 列：episode 内任意一帧为 True 记成功",
        "label_degenerate": True,
        "labels": {"episodes": 206, "positive_episodes": 0, "positive_rate": 0.0},
        "audit": None,
        "report_summary": {"keep": 203, "review": 3, "drop": 0},
    }
    md = render_markdown([audit])
    assert "标签退化，无法计算成功率" in md
    assert "keep 203" in md


def _write_mismatched_pair(tmp_path, disposition_ids=(420010, 420020)):
    """数据集用 0 起编号，处置结果用另一套编号——--dataset/--output_dir 不配套。"""
    dataset = tmp_path / "ds"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "data" / "chunk-000").mkdir(parents=True)
    (dataset / "meta" / "info.json").write_text(
        json.dumps({"features": {"next.success": {"dtype": "bool", "shape": [1]}}}),
        encoding="utf-8",
    )
    pd.DataFrame({"episode_index": [0, 1], "next.success": [True, False]}).to_parquet(
        dataset / "data" / "chunk-000" / "file-000.parquet"
    )
    output = tmp_path / "out"
    (output / "intermediate").mkdir(parents=True)
    dispositions = {
        str(ep): {"episode_index": ep, "disposition": "keep", "reasons": []}
        for ep in disposition_ids
    }
    (output / "intermediate" / "03_dispositions.json").write_text(
        json.dumps(dispositions), encoding="utf-8"
    )
    (output / "quality_report.json").write_text(
        json.dumps({"summary": {"disposition": {"keep": len(disposition_ids)}}}),
        encoding="utf-8",
    )
    return dataset, output


def test_disjoint_ids_report_align_error_instead_of_crashing(tmp_path):
    """编号完全不交集时不能算成功率（分母 0），要显式报未对齐而不是崩。"""
    dataset, output = _write_mismatched_pair(tmp_path)

    result = build_audit(dataset, output)

    assert result["audit"] is None
    assert "无交集" in result["align_error"]
    md = render_markdown([result])
    assert "编号未对齐" in md and "无交集" in md


def test_cli_returns_nonzero_when_ids_disjoint(tmp_path):
    dataset, output = _write_mismatched_pair(tmp_path)
    out = tmp_path / "audit.md"

    code = main(["--dataset", str(dataset), "--output_dir", str(output), "--out", str(out)])

    assert code == 2
    assert "编号未对齐" in out.read_text(encoding="utf-8")
