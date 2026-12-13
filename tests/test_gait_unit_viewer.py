"""viewer 验收：输入分类 / 区间展开 / episode 匹配 / 无 rerun 降级 / 假 SDK 全链路。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from verticals.gait_unit import viewer

BVH_TEXT = """HIERARCHY
ROOT Hips
{
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT LeftFoot
{
OFFSET 10 0 0
CHANNELS 3 Zrotation Xrotation Yrotation
End Site
{
OFFSET 5 0 0
}
}
JOINT RightFoot
{
OFFSET -10 0 0
CHANNELS 3 Zrotation Xrotation Yrotation
End Site
{
OFFSET -5 0 0
}
}
}
MOTION
Frames: 4
Frame Time: 0.016667
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 30 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0
"""


def _write_bvh(path: Path) -> Path:
    path.write_text(BVH_TEXT, encoding="utf-8")
    return path


def _write_points(path: Path) -> Path:
    lines = ["timestamp,marker_id,x,y,z"]
    for frame in range(6):
        for marker in range(2):
            lines.append(f"{frame / 120.0:.6f},{marker},0.1,0.2,0.3")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_classify_clip_by_content(tmp_path: Path):
    assert viewer.classify_clip(_write_bvh(tmp_path / "a.bvh")) == "bvh"
    assert viewer.classify_clip(_write_points(tmp_path / "a.csv")) == "points"
    motion = tmp_path / "m.csv"
    motion.write_text("timestamp,root_pos_x(m),root_pos_y(m)\n", encoding="utf-8")
    assert viewer.classify_clip(motion) == "motiondecode"
    unknown = tmp_path / "u.csv"
    unknown.write_text("foo,bar\n1,2\n", encoding="utf-8")
    assert viewer.classify_clip(unknown) == "unknown"


def test_scalar_track_expands_and_clamps():
    track = viewer.scalar_track([[1, 3], [8, 99]], n_frames=10)
    assert track.tolist() == [0, 1, 1, 0, 0, 0, 0, 0, 1, 1]


def test_select_episode_prefers_matching_filename():
    report = {"episodes": [
        {"file": "/x/other.bvh", "rule_intervals": {"r": {}}},
        {"file": "/x/target.bvh", "rule_intervals": {"r": {"intervals": [[0, 2]]}}},
    ]}
    episode = viewer.select_episode(report, "/y/target.bvh")
    assert episode["file"].endswith("target.bvh")


def test_select_episode_falls_back_to_first_with_intervals():
    report = {"episodes": [{"file": "a"}, {"file": "b", "rule_intervals": {"r": {}}}]}
    assert viewer.select_episode(report, "missing.bvh")["file"] == "b"


def test_load_clip_for_viewer_bvh_and_points(tmp_path: Path):
    clip, kind = viewer.load_clip_for_viewer(_write_bvh(tmp_path / "a.bvh"))
    assert kind == "bvh" and clip.n_frames == 4

    points, kind = viewer.load_clip_for_viewer(_write_points(tmp_path / "a.csv"))
    assert kind == "points" and points.n_joints == 2


def test_main_returns_hint_when_rerun_missing(monkeypatch, tmp_path: Path):
    def _boom():
        raise ImportError("未安装 rerun")

    monkeypatch.setattr(viewer, "_load_rerun", _boom)
    assert viewer.main(["--clip", str(_write_bvh(tmp_path / "a.bvh"))]) == \
        viewer.EXIT_NO_RERUN


class _StubRerun:
    """最小 rerun 替身：只记录 log 的实体路径，验证接线顺序。"""

    def __init__(self):
        self.entities: list[str] = []
        self.saved: str | None = None

    def init(self, *args, **kwargs):
        return None

    def save(self, path):
        self.saved = str(path)

    def set_time(self, *args, **kwargs):
        return None

    def log(self, entity, payload, **kwargs):
        self.entities.append(entity)

    def __getattr__(self, name):
        if name == "blueprint":
            raise AttributeError("stub 不提供蓝图")
        return lambda *args, **kwargs: None


def test_main_logs_skeleton_and_rule_tracks(monkeypatch, tmp_path: Path):
    stub = _StubRerun()
    monkeypatch.setattr(viewer, "_load_rerun", lambda: stub)

    clip = _write_bvh(tmp_path / "a.bvh")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"episodes": [{
        "file": str(clip),
        "rule_intervals": {"joint_rotation_limit": {"intervals": [[1, 2]]}},
    }]}), encoding="utf-8")
    out = tmp_path / "out.rrd"

    code = viewer.main(["--clip", str(clip), "--report", str(report),
                        "--save", str(out)])
    assert code == viewer.EXIT_OK
    assert stub.saved == str(out)
    assert "world/bones" in stub.entities
    assert "rules/joint_rotation_limit" in stub.entities
    assert np.count_nonzero(
        [e == "rules/joint_rotation_limit" for e in stub.entities]) == 4