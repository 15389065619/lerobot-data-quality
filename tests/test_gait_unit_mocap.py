"""光捕通道级 QC（Tier 1）验收：MotionClip IR + MotionDecode adapter + 四条规则。

  1. IR 结构校验（形状/Inf/NaN 不裁决）
  2. MotionDecode adapter：真实样本冒烟（存在才跑）+ 缺列报错 + 脏列丢弃
  3. 规则地面真值：注入的跳变/NaN 段/常值通道/越界，必须被对应规则找到
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verticals.gait_unit.adapters import load_motiondecode_csv
from verticals.gait_unit.motion import MotionClip, validate_motion
from verticals.gait_unit.qc_rules import (
    rule_constant_channel,
    rule_mad_jump,
    rule_nan_runs,
    rule_range_check,
)

# 真实样本（本仓库 data/ 下；缺失则冒烟测试自动跳过）
REAL_SAMPLE = (Path("data/chingmu_motiondecode/samples")
               / "1.1.Basic_Movement_Category/1.1.1.High_Dynamic_Movement"
               / "1.1.1.1.Standing_High_Jump/BM_Standing_High_Jump_00001.csv")


def _fixture_clip() -> MotionClip:
    """四通道合成 clip，每条规则埋一个已知缺陷。"""
    T = 600
    t = np.arange(T)
    rng = np.random.default_rng(11)
    a = np.sin(t * 0.05) + 0.02 * rng.standard_normal(T)   # 干净 + 注入尖峰
    a[300] += 20.0
    b = np.full(T, 1.25)                                    # 死通道
    c = np.sin(t * 0.03) + 0.01 * rng.standard_normal(T)
    c[100:105] = np.nan                                     # 连续 5 帧缺测
    c[420] = np.nan                                         # 单帧缺测
    d = 0.6 * np.sin(t * 0.04) + 0.02 * rng.standard_normal(T)
    d[200:206] = 2.5                                        # 越界段
    return MotionClip(
        fps=120.0,
        channel_names=("a", "b", "c", "dof_left_knee_joint(rad)"),
        channels=np.stack([a, b, c, d], axis=1),
        source={"source": "synthetic"},
    )


# Case 1: IR 结构校验

def test_motion_clip_validate():
    clip = _fixture_clip()
    assert validate_motion(clip) == []
    bad = MotionClip(fps=-1, channel_names=("a", "b"), channels=clip.channels[:, :2])
    issues = validate_motion(bad)
    assert any("fps" in s for s in issues)
    wrong_names = MotionClip(fps=120, channel_names=("a",),
                             channels=clip.channels[:, :2])
    assert any("channel_names" in s for s in validate_motion(wrong_names))


def test_motion_clip_nan_is_qc_object_not_structural():
    clip = _fixture_clip()
    issues = validate_motion(clip)
    assert not any("NaN" in s for s in issues), "NaN 是质检对象，不属于结构错误"


# Case 2: MotionDecode adapter

@pytest.mark.skipif(not REAL_SAMPLE.exists(), reason="真实样本不在本机")
def test_motiondecode_real_sample_smoke():
    clip = load_motiondecode_csv(REAL_SAMPLE)
    assert clip.n_channels == 36
    assert clip.channel_names[0] == "root_pos_x(m)"
    assert clip.channel_names[7] == "dof_left_hip_pitch_joint(rad)"
    assert clip.n_frames >= 1200         # 跳高片段，39.5 s @ 120fps ≈ 4740 帧
    assert validate_motion(clip) == []
    # 规则跑通即可（真实数据的 findings 数量不预注册，只要求不崩且留痕完整）
    for rule in (rule_mad_jump, rule_nan_runs, rule_constant_channel):
        for f in rule(clip):
            assert f["channel"] in clip.channel_names


def test_motiondecode_missing_column_fails(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少必需列"):
        load_motiondecode_csv(bad)


def test_motiondecode_dirty_column_dropped(tmp_path):
    csv = tmp_path / "with_label.csv"
    csv.write_text(
        "root_pos_x(m),root_pos_y(m),root_pos_z(m),dof_left_knee_joint(rad),label\n"
        "0.1,0.2,0.3,0.05,walk\n"
        "0.1,0.2,0.3,0.06,walk\n",
        encoding="utf-8",
    )
    clip = load_motiondecode_csv(csv)
    assert clip.n_channels == 4
    assert "label" in clip.source["dropped_columns"]


# Case 3: 规则地面真值

def test_rule_mad_jump_finds_injected_spike():
    clip = _fixture_clip()
    findings = rule_mad_jump(clip, k=6.0)
    by_ch = {f["channel"]: f for f in findings}
    assert "a" in by_ch, "注入的尖峰必须被抓到"
    f = by_ch["a"]
    assert (300, 301) in [tuple(r) for r in f["runs"]]
    assert f["max_z"] > 6.0
    # b 是常值通道（归 constant 规则）；c 是干净通道（只埋了 NaN）。
    # d 埋的是 6 帧越界平台，对局部窗口而言也是真实突跳，允许 mad_jump 同时
    # 报出（越界本身由 range_check 负责定性），因此不作为"干净通道"断言。
    assert "c" not in by_ch, "干净通道不应误报"
    assert "b" not in by_ch, "常值通道不应由跳变规则报出"


def test_rule_mad_jump_ignores_bimodal_pose_switch():
    """双峰姿态（0° ↔ 90°，中间平滑过渡）是正常动作，不是跳变。

    全局 MAD 口径下，这类通道的 MAD 由两簇间距主导，保持段会被误报
    （LAFAN1 实测 45,786 帧×关节）；局部窗口把过渡帧包含进来，局部 MAD
    随动作变大，因此不再误报。
    """
    T = 180
    x = np.concatenate([np.zeros(80), np.linspace(0, np.pi / 2, 10),
                        np.full(90, np.pi / 2)])
    clean = np.sin(np.arange(T) * 0.05)           # 对照：正常动态通道
    clip = MotionClip(fps=120.0,
                      channel_names=("finger", "leg"),
                      channels=np.stack([x, clean], axis=1),
                      source={"source": "synthetic"})
    findings = rule_mad_jump(clip, k=6.0)
    names = {f["channel"] for f in findings}
    assert "finger" not in names, "平滑换姿态不应被判为跳变"
    assert "leg" not in names, "干净动态通道不应误报"


def test_rule_mad_jump_finds_single_frame_spike_in_constant_segment():
    """常值段（局部 MAD=0）里的单帧飞点不能因安全下限而漏检。"""
    x = np.full(200, 0.3)
    x[100] = 2.0                                  # 真实飞点：0.3 → 2.0 → 0.3
    clip = MotionClip(fps=120.0, channel_names=("joint",),
                      channels=x[:, None], source={"source": "synthetic"})
    findings = rule_mad_jump(clip, k=6.0)
    assert len(findings) == 1
    assert (100, 101) in [tuple(r) for r in findings[0]["runs"]]


def test_rule_mad_jump_still_finds_real_spike_on_normal_channel():
    """下限只挡不可信尺度，不牺牲正常通道的真实尖峰。"""
    T = 600
    rng = np.random.default_rng(5)
    x = np.sin(np.arange(T) * 0.05) + 0.01 * rng.standard_normal(T)
    x[300] += 10.0
    clip = MotionClip(fps=120.0, channel_names=("joint",),
                      channels=x[:, None], source={"source": "synthetic"})
    findings = rule_mad_jump(clip, k=6.0)
    assert len(findings) == 1
    assert (300, 301) in [tuple(r) for r in findings[0]["runs"]]


def test_rule_nan_runs_finds_injected_runs():
    clip = _fixture_clip()
    findings = rule_nan_runs(clip)
    by_ch = {f["channel"]: f for f in findings}
    assert by_ch["c"]["longest_run"] == 5
    assert by_ch["c"]["n_nan"] == 6          # 5 连续 + 1 单帧
    assert [tuple(r) for r in by_ch["c"]["runs"]] == [(100, 105), (420, 421)]


def test_rule_constant_channel_finds_dead():
    clip = _fixture_clip()
    findings = rule_constant_channel(clip)
    assert len(findings) == 1 and findings[0]["channel"] == "b"
    assert abs(findings[0]["value"] - 1.25) < 1e-9


def test_rule_range_check_uses_limits_and_skips_rest():
    clip = _fixture_clip()
    limits = {"dof_left_knee_joint(rad)": (-1.0, 1.0)}
    findings = rule_range_check(clip, limits)
    assert len(findings) == 1
    f = findings[0]
    assert f["channel"] == "dof_left_knee_joint(rad)"
    assert f["n_violations"] == 6            # d 通道 200:206 = 2.5 > 1.0
    assert (200, 206) in [tuple(r) for r in f["runs"]]
    # 未配 limits 的通道（如 b/c/a）必须全部跳过
    assert all(x["channel"] in limits for x in findings)


def test_rule_range_check_empty_limits_is_noop():
    clip = _fixture_clip()
    assert rule_range_check(clip, None) == []
