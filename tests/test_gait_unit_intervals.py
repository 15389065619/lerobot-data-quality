"""区间聚合（intervals）验收：口径归一 / 合并 / 汇总 / 两条报告链路接线。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from verticals.gait_unit.bvh_report import run_bvh_report
from verticals.gait_unit.intervals import (
    extract_intervals,
    merge_intervals,
    rule_intervals,
    summarize_rule_intervals,
)
from verticals.gait_unit.report import run_gait_report

BVH_TEMPLATE = """HIERARCHY
ROOT Hips
{{
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT LeftFoot
{{
OFFSET 10 0 0
CHANNELS 3 Zrotation Xrotation Yrotation
End Site
{{
OFFSET 5 0 0
}}
}}
JOINT RightFoot
{{
OFFSET -10 0 0
CHANNELS 3 Zrotation Xrotation Yrotation
End Site
{{
OFFSET -5 0 0
}}
}}
}}
MOTION
Frames: 3
Frame Time: 0.016667
{row}
{row}
{row}
"""

CLEAN_ROW = "0 0 0 0 0 0 0 0 0 0 0 0"
BENT_ROW = "0 0 0 0 0 0 180 0 0 0 0 0"


def test_extract_supports_all_evidence_shapes():
    assert extract_intervals({"runs": [(1, 3), (5, 6)]}) == [(1, 3), (5, 6)]
    assert extract_intervals({"frames": (2, 4)}) == [(2, 4)]
    assert extract_intervals({"frames": [1, 2, 5]}) == [(1, 2), (2, 3), (5, 6)]
    assert extract_intervals({"frame": 7}) == [(7, 8)]
    assert extract_intervals({"rule": "spatial", "skipped": True}) == []
    assert extract_intervals({"rule": "constant_channel"}) == []


def test_merge_contiguous_overlap_and_tolerance():
    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]
    assert merge_intervals([(1, 3), (4, 5)]) == [(1, 3), (4, 5)]
    assert merge_intervals([(1, 3), (4, 5)], gap_tolerance=1) == [(1, 5)]
    assert merge_intervals([(5, 7), (1, 3), (6, 9)]) == [(1, 3), (5, 9)]


def test_merge_min_length_drops_isolated_frames():
    assert merge_intervals([(1, 2), (10, 13)], min_length=2) == [(10, 13)]
    assert merge_intervals([(1, 2), (2, 4)], min_length=2) == [(1, 4)]
    # 隔一帧（第 2 帧未覆盖）默认不合并，放宽容差后才连成一段
    assert merge_intervals([(1, 2), (3, 4)], min_length=2) == []
    assert merge_intervals([(1, 2), (3, 4)], gap_tolerance=1,
                           min_length=2) == [(1, 4)]


def test_rule_intervals_unions_channels():
    findings = [{"runs": [(0, 2), (5, 7)]}, {"runs": [(6, 8)]}]
    assert rule_intervals(findings) == [(0, 2), (5, 8)]


def test_summarize_reports_count_coverage_and_intervals():
    findings = {"r": [{"runs": [(0, 2), (5, 7)]}, {"runs": [(6, 8)]}],
                "empty": []}
    out = summarize_rule_intervals(findings, n_frames=10)
    assert out["r"] == {
        "n_intervals": 2,
        "total_frames": 5,
        "coverage": 0.5,
        "intervals": [[0, 2], [5, 8]],
    }
    assert "empty" not in out


def test_summarize_flags_truncated_runs_honestly():
    truncated = summarize_rule_intervals(
        {"marker_dropout": [{"runs": [(0, 2)], "n_nan": 10}]}, n_frames=100)
    assert truncated["marker_dropout"]["truncated"] is True

    complete = summarize_rule_intervals(
        {"marker_dropout": [{"runs": [(0, 2)], "n_nan": 2}]}, n_frames=100)
    assert "truncated" not in complete["marker_dropout"]


def test_bvh_report_emits_rule_intervals(tmp_path: Path):
    (tmp_path / "bent.bvh").write_text(
        BVH_TEMPLATE.format(row=BENT_ROW), encoding="utf-8")
    report = run_bvh_report(tmp_path, tmp_path / "out.json")
    episode = report["episodes"][0]
    assert episode["rule_intervals"]["joint_rotation_limit"]["intervals"] == [[0, 3]]
    assert report["summary_intervals_by_rule"]["joint_rotation_limit"] == 1


def test_skip_spatial_keeps_scale_dependent_rules_out(tmp_path: Path):
    """单位未标定时必须能整段跳过空间规则，否则速度阈值按错误单位算。"""
    (tmp_path / "bent.bvh").write_text(
        BVH_TEMPLATE.format(row=BENT_ROW), encoding="utf-8")
    report = run_bvh_report(tmp_path, tmp_path / "out.json", skip_spatial=True)
    episode = report["episodes"][0]
    assert "foot_skating" not in episode["findings"]
    assert "flight_phase" not in episode["findings"]
    assert any("skip-spatial" in note for note in episode["notes"])


def test_point_report_emits_marker_dropout_intervals(tmp_path: Path):
    src = tmp_path / "points"
    src.mkdir()
    lines = ["timestamp,marker_id,x,y,z"]
    for frame in range(100):
        for marker in range(2):
            if marker == 0 and 10 <= frame < 20:      # marker 0 连续丢 10 帧
                continue
            lines.append(f"{frame / 120.0:.6f},{marker},"
                         f"{0.1 * marker + frame * 0.001:.6f},0.900,0.000")
    (src / "drop.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = tmp_path / "report.json"
    run_gait_report(src, out, urdf=None, limits_path=None)
    report = json.loads(out.read_text(encoding="utf-8"))
    episode = report["episodes"][0]
    dropout = episode["rule_intervals"]["marker_dropout"]
    assert dropout["intervals"] == [[10, 20]]
    assert dropout["total_frames"] == 10
    assert np.isclose(dropout["coverage"], 0.1)
    assert report["summary_intervals_by_rule"]["marker_dropout"] == 1