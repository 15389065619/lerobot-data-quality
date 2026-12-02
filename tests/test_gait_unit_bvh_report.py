"""BVH 批量质检入口（bvh_report）的端到端测试。"""

from __future__ import annotations

import json

from verticals.gait_unit.bvh_report import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main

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
{left_row}
{left_row}
{left_row}
"""

CLEAN_ROW = "0 0 0 0 0 0 0 0 0 0 0 0"
BENT_ROW = "0 0 0 0 0 0 180 0 0 0 0 0"   # 左足 Zrotation 180°，超过 170° 粗探针


def _write_bvh(path, row):
    path.write_text(BVH_TEMPLATE.format(left_row=row), encoding="utf-8")


def test_clean_bvh_passes_and_detects_feet(tmp_path):
    _write_bvh(tmp_path / "clean.bvh", CLEAN_ROW)
    out = tmp_path / "report.json"

    assert main(["--source", str(tmp_path), "--out", str(out)]) == EXIT_OK
    report = json.loads(out.read_text(encoding="utf-8"))
    episode = report["episodes"][0]
    assert episode["feet"] == ["LeftFoot", "RightFoot"]
    assert episode["n_frames"] == 3
    assert report["summary_findings_by_rule"] == {}


def test_rotation_limit_fails_gate(tmp_path):
    _write_bvh(tmp_path / "bent.bvh", BENT_ROW)
    out = tmp_path / "report.json"

    assert main(["--source", str(tmp_path), "--out", str(out)]) == EXIT_FINDINGS
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary_findings_by_rule"]["joint_rotation_limit"] >= 1


def test_allow_findings_returns_zero(tmp_path):
    _write_bvh(tmp_path / "bent.bvh", BENT_ROW)
    out = tmp_path / "report.json"

    assert main(["--source", str(tmp_path), "--out", str(out),
                 "--allow-findings"]) == EXIT_OK


def test_bad_file_is_recorded_not_fatal(tmp_path):
    (tmp_path / "bad.bvh").write_text("not a bvh", encoding="utf-8")
    out = tmp_path / "report.json"

    assert main(["--source", str(tmp_path), "--out", str(out)]) == EXIT_FINDINGS
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n_errors"] == 1
    assert "error" in report["episodes"][0]


def test_missing_source_is_usage_error(tmp_path):
    assert main(["--source", str(tmp_path / "nope"),
                 "--out", str(tmp_path / "r.json")]) == EXIT_USAGE
