"""骨架级四规则验收：时间戳缺口/盖章重复/旋转超限/骨长漂移——注入地面真值断言。"""

from __future__ import annotations

import math

import numpy as np

from verticals.gait_unit.defects import (
    inject_drift,
    inject_duplicate_stamp,
    inject_frame_drop,
    inject_joint_limit,
    make_clean_clip,
)
from verticals.gait_unit.ir import quat_from_axis_angle
from verticals.gait_unit.qc_rules.skeleton_rules import (
    rule_bone_length_drift,
    rule_joint_rotation_limit,
    rule_timestamp_duplicates,
    rule_timestamp_gaps,
)


def test_timestamp_gaps_finds_dropped_frames():
    clip = make_clean_clip(seconds=10.0)
    injected, manifest = inject_frame_drop(clip, start=100, n=5)
    findings = rule_timestamp_gaps(injected, k=3.0)
    assert len(findings) == 1
    f = findings[0]
    s, e = f["frames"]
    assert s <= 100 < e, f"缺口帧区间应覆盖注入位置: {f}"
    assert f["n_missing_approx"] == 5


def test_timestamp_duplicates_finds_coarse_stamps():
    clip = make_clean_clip(seconds=10.0)
    injected, manifest = inject_duplicate_stamp(clip, start=100, n=60)
    findings = rule_timestamp_duplicates(injected)
    assert len(findings) == 1
    s, e = findings[0]["frames"]
    assert s <= 100 < e
    assert findings[0]["n_duplicate_frames"] >= 30


def test_joint_rotation_limit_finds_injected_overrotation():
    clip = make_clean_clip(seconds=10.0)
    # 附加 160°：基线 ~17° + 160° = 177°（q≡-q 归一后仍 >170°）。
    # 不用 200°：17°+200°=217° 与 143° 是同一个旋转，按 |w| 归一后
    # 属"未超限"，那正是本次修复要消除的误报（见下方双覆盖测试）。
    injected, manifest = inject_joint_limit(clip, joint="ShankL",
                                            axis="X", extra_deg=160.0)
    findings = rule_joint_rotation_limit(injected, max_deg=170.0)
    shank = [f for f in findings if f["joint"] == "ShankL"]
    assert shank, "基线 ~17° + 附加 160° = 177°，应超 170° 阈"
    assert shank[0]["max_observed_deg"] > 170.0
    # 干净 clip 无超限
    assert rule_joint_rotation_limit(clip, max_deg=170.0) == []


def test_joint_rotation_limit_ignores_quaternion_double_cover():
    """q 与 -q 是同一旋转：217°（w<0）归一后是 143°，不应判超限。"""
    clip = make_clean_clip(seconds=5.0)
    injected, _ = inject_joint_limit(clip, joint="ShankL",
                                     axis="X", extra_deg=200.0)
    findings = rule_joint_rotation_limit(injected, max_deg=170.0)
    assert not [f for f in findings if f["joint"] == "ShankL"], \
        "217° 与 143° 表示同一旋转，按 2·acos(|w|) 归一后不应超限"


def test_joint_rotation_limit_exempts_root():
    """根关节的局部旋转是全身朝向（转身合法），默认豁免。"""
    clip = make_clean_clip(seconds=3.0)
    rotated = clip.copy()
    rotated.rotations[:, 0] = quat_from_axis_angle((0, 0, 1), math.radians(179))
    assert rule_joint_rotation_limit(rotated, max_deg=170.0) == []
    flagged = rule_joint_rotation_limit(rotated, max_deg=170.0, exempt_root=False)
    assert any(f["joint"] == "Hips" for f in flagged), \
        "关掉豁免后应能复现根关节误报（证明豁免确实生效）"


def test_joint_rotation_limit_normalizes_soma_rest_pose():
    """SOMA absolute_pose：通道里含静止姿态，减掉 rest 后不应超限。"""
    clip = make_clean_clip(seconds=3.0)
    j = clip.joint_names.index("ShankL")
    q_rest = quat_from_axis_angle((0, 1, 0), math.radians(175))
    moved = clip.copy()
    moved.rotations[:, j] = q_rest
    assert rule_joint_rotation_limit(moved, max_deg=170.0), \
        "不减 rest 时 175° 应被报超限"
    rest = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (clip.n_joints, 1))
    rest[j] = q_rest
    assert rule_joint_rotation_limit(moved, max_deg=170.0, rest_rotations=rest) == [], \
        "减掉 rest 后相对偏转为 0，不应报超限"


def test_bone_length_drift_finds_subtree_drift():
    clip = make_clean_clip(seconds=10.0)
    # 左腿链漂移：跨子树边界的那根骨（pelvis→ThighL 之外……实际是
    # Hips→ThighL 段被拉长，因为 ThighL 及其子树整体平移而 Hips 不动）
    chain = ("ThighL", "ShankL", "FootL")
    injected, manifest = inject_drift(clip, rate=0.03, axis="x",
                                      joints=chain, start=150)
    findings = rule_bone_length_drift(injected, tol_rel=0.02)
    assert findings, "子树漂移必须被骨长规则抓到"
    drifted_bones = {f["bone"] for f in findings}
    assert any("ThighL" in b for b in drifted_bones), \
        f"跨子树边界的骨（Hips→ThighL）应漂移: {drifted_bones}"
    # 干净 clip 零 findings
    assert rule_bone_length_drift(clip, tol_rel=0.02) == []


def test_bone_length_floor_skips_millimetre_bones():
    """毫米级末端骨的相对漂移是数值噪声，不应报成骨长漂移。"""
    clip = make_clean_clip(seconds=2.0)
    foot = clip.joint_names.index("FootL")
    shank = clip.joint_names.index("ShankL")
    jitter = np.array([0.0, 0.0006] * (clip.n_frames // 2), dtype=float)
    tiny = clip.copy()
    tiny.positions[:, foot, :] = tiny.positions[:, shank, :] + np.stack(
        [0.002 + jitter, np.zeros_like(jitter), np.zeros_like(jitter)], axis=1)

    flagged = rule_bone_length_drift(tiny, tol_rel=0.02, min_length_m=0.0)
    assert any("FootL" in f["bone"] for f in flagged), "无下限时应报出来"

    quiet = rule_bone_length_drift(tiny, tol_rel=0.02, min_length_m=0.01)
    assert not [f for f in quiet if f.get("bone")], "1cm 下限应把毫米骨跳过"


def test_skeleton_rules_clean_clip_all_quiet():
    clip = make_clean_clip(seconds=10.0)
    assert rule_timestamp_gaps(clip) == []
    assert rule_timestamp_duplicates(clip) == []
    assert rule_joint_rotation_limit(clip, max_deg=170.0) == []
    assert rule_bone_length_drift(clip, tol_rel=0.02) == []
