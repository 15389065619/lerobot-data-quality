"""接触定义改造验收：竖直速度门 / 去抖 / 档位合并 / 对照汇总。"""

from __future__ import annotations

import numpy as np

from verticals.gait_unit.contact_benchmark import compare_clip, summarize
from verticals.gait_unit.ir import GaitClip
from verticals.gait_unit.profiles import profile_params
from verticals.gait_unit.qc_rules.spatial_rules import (
    compute_foot_contact,
    rule_foot_skating,
)

FPS = 30.0
FEET = ("left_ankle_roll_joint", "right_ankle_roll_joint")


def _clip(z_left: np.ndarray, x_left: np.ndarray) -> GaitClip:
    total = len(z_left)
    pos = np.zeros((total, 2, 3))
    pos[:, 0, 2] = z_left
    pos[:, 0, 0] = x_left
    return GaitClip(
        fps=FPS,
        timestamps=np.arange(total) / FPS,
        joint_names=FEET,
        positions=pos,
        parents=(-1, 0),
        rotations=None,
        source={"source": "synthetic", "up_axis": "z"},
    )


def _slide_clip(frames: int = 40, step_x: float = 0.02) -> GaitClip:
    """贴地横滑：水平 0.6 m/s，竖直完全静止。"""
    x = np.arange(frames) * step_x
    return _clip(np.zeros(frames), x)


def _jitter_clip(frames: int = 42) -> GaitClip:
    """落地抖动：高度始终 ≤ 4cm，但竖直速度约 0.6 m/s（摆动期贴地掠过）。"""
    t = np.arange(frames)
    z = 0.02 + 0.02 * np.sin(2 * np.pi * t / 6.0)
    return _clip(z, np.arange(frames) * 0.02)


def test_vertical_gate_rejects_bouncing_low_foot():
    clip = _jitter_clip()
    legacy = compute_foot_contact(clip, h_max=0.05)
    gated = compute_foot_contact(clip, h_max=0.05, vertical_speed_max=0.15)
    assert legacy["contact"]["left_ankle_roll_joint"][5]
    assert not gated["contact"]["left_ankle_roll_joint"][5]


def test_gate_keeps_true_slide_and_flags_it():
    clip = _slide_clip()
    findings = rule_foot_skating(clip, h_max=0.05, speed_max=0.4,
                                 contact_vertical_speed_max=0.15,
                                 min_contact_frames=5)
    left = [f for f in findings if f["foot"] == "left_ankle_roll_joint"]
    assert left and left[0]["max_speed"] > 0.4
    assert left[0]["contact_vertical_speed_max"] == 0.15


def test_short_contact_run_is_debounced():
    frames = 40
    z = np.zeros(frames)
    z[3:] = 0.4                      # 只接触 3 帧
    clip = _clip(z, np.arange(frames) * 0.02)
    findings = rule_foot_skating(clip, h_max=0.05, speed_max=0.4,
                                 contact_vertical_speed_max=0.15,
                                 min_contact_frames=5)
    assert not findings


def test_walk_profile_tightens_height_and_keeps_common_params():
    walk = profile_params("walk")
    assert walk["contact_h_max"] == 0.02
    assert walk["mad_jump_k"] == 6.0        # 类别档继承 default 的公共参数
    default = profile_params("default")
    assert default["contact_vertical_speed_max"] == 0.15
    assert default["skating_speed_max"] == 0.4


def test_compare_clip_shows_gate_effect():
    params = profile_params("default")
    strict = compare_clip(_jitter_clip(), FEET, params)
    assert strict["legacy"]["segments"] >= 1
    assert strict["strict"]["segments"] == 0
    assert strict["strict_contact"] < strict["legacy_contact"]


def test_compare_clip_keeps_true_slide():
    params = profile_params("default")
    result = compare_clip(_slide_clip(), FEET, params)
    assert result["legacy"]["segments"] >= 1
    assert result["strict"]["segments"] >= 1


def test_summarize_accumulates_runs():
    findings = [{"runs": [(0, 2), (5, 7)], "n_frames": 4},
                {"runs": [(9, 10)], "n_frames": 1}]
    assert summarize(findings) == {"segments": 3, "frames": 5}