"""基准 harness 验收：注入确定性 / 匹配逻辑 / 合成底片上的规则全查全。"""

from __future__ import annotations

import math

import numpy as np

from verticals.gait_unit.benchmark import (
    _match,
    _normalize,
    baseline_by_category,
    benchmark_on_clip,
    inject_random,
    summarize_baseline,
)
from verticals.gait_unit.defects import make_clean_clip
from verticals.gait_unit.motion import MotionClip
from verticals.gait_unit.qc_rules.skeleton_rules import (
    rule_bone_length_drift,
    rule_joint_rotation_limit,
    rule_timestamp_duplicates,
    rule_timestamp_gaps,
)


def test_inject_random_deterministic():
    clip = make_clean_clip(seconds=30.0)
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    out1, truth1 = inject_random(clip, rng1)
    out2, truth2 = inject_random(clip, rng2)
    assert truth1 == truth2
    assert np.array_equal(out1.positions, out2.positions)
    assert np.array_equal(out1.timestamps, out2.timestamps)


def test_inject_random_covers_all_types():
    clip = make_clean_clip(seconds=60.0)
    seen = set()
    rng = np.random.default_rng(7)
    for _ in range(40):
        _, truth = inject_random(clip, rng)
        seen.add(truth[0]["type"])
    assert seen == {"frame_drop", "duplicate_stamp", "joint_limit", "drift"}


def test_match_target_and_frame_overlap():
    truth = [{"type": "joint_limit", "target": "j1", "joints": {"j1"},
              "frames": (100, 150)}]
    norm = [
        {"rule": "joint_rotation_limit", "target": "j1", "runs": [(120, 130)]},   # 命中
        {"rule": "joint_rotation_limit", "target": "j2", "runs": [(120, 130)]},   # 目标不同
        {"rule": "joint_rotation_limit", "target": "j1", "runs": [(10, 20)]},     # 帧不交叠
    ]
    hit_truth, hit_findings = _match(truth, norm)
    assert hit_truth == {0}
    assert hit_findings == {0}


def test_match_clip_level_truth():
    truth = [{"type": "frame_drop", "target": None, "joints": None,
              "frames": (40, 45)}]
    norm = [{"rule": "timestamp_gaps", "target": None, "runs": [(39, 41)]}]
    hit_truth, hit_findings = _match(truth, norm)
    assert hit_truth == {0} and hit_findings == {0}
    # 没有规则命中时
    hit_truth, hit_findings = _match(truth, [])
    assert hit_truth == set() and hit_findings == set()


def test_benchmark_on_clip_rules_catch_all_types():
    """合成干净底片上，四类注入缺陷必须全部被对应规则查全（查全率 100%）；
    误报 = 未命中真值 **且** 底片基线解释不了的 finding——必须为零。"""
    from verticals.gait_unit.benchmark import _matches_baseline
    from verticals.gait_unit.qc_rules.channel_rules import rule_mad_jump

    clip = make_clean_clip(seconds=60.0)
    # 底片基线：干净 clip 上全规则的 findings（步态拐点等自有动态）
    baseline = [
        rule_timestamp_gaps(clip),
        rule_timestamp_duplicates(clip),
        rule_joint_rotation_limit(clip, max_deg=170.0),
        rule_bone_length_drift(clip, tol_rel=0.02),
    ]
    from verticals.gait_unit.benchmark import _angle_motion_clip
    baseline += [rule_mad_jump(_angle_motion_clip(clip), k=6.0)]
    baseline_norm = _normalize(clip, baseline)

    rng = np.random.default_rng(123)
    per_type: dict[str, list[bool]] = {}
    n_fp = 0
    for _ in range(12):
        ep = benchmark_on_clip(clip, rng)
        tp_idx = set(ep["tp_findings_indices"])
        for ti, inj in enumerate(ep["injected"]):
            per_type.setdefault(inj["type"], []).append(ti in ep["detected"])
        fp = [f for fi, f in enumerate(ep["findings_detail"])
              if fi not in tp_idx and not _matches_baseline(f, baseline_norm)]
        n_fp += len(fp)
    assert all(all(v) for v in per_type.values()), \
        f"存在漏检: { {k: sum(v) for k, v in per_type.items()} }"
    assert n_fp == 0, f"基线解释后仍有 {n_fp} 个误报 findings"


def _spike_clip(t: int = 100) -> MotionClip:
    """常值 + 单帧飞点：mad_jump 恰好命中 1 帧、1 个 run。"""
    x = np.zeros(t)
    x[t // 2] = 1.0
    return MotionClip(fps=120.0, channel_names=("j",),
                      channels=x[:, None], source={"source": "synthetic"})


def test_summarize_baseline_gates_thin_categories():
    records = [
        {"category": "walk", "frames": 100, "channels": 10, "flagged": 5, "runs": 5},
        {"category": "walk", "frames": 100, "channels": 10, "flagged": 5, "runs": 5},
        {"category": "aiming", "frames": 100, "channels": 10, "flagged": 1, "runs": 1},
    ]
    out = summarize_baseline(records, min_clips=2, k=6.0)
    assert "walk" in out["categories"], "2 段达到 min_clips，应进入可用基线"
    assert "aiming" in out["insufficient"], "1 段不足 min_clips，只作观察"
    walk = out["categories"]["walk"]
    # 10 个命中 / (200×10) cells × 1000
    assert walk["rate_per_1k_cells"] == 5.0
    assert walk["ci95_pct"] == round(196.0 / math.sqrt(10), 1)
    assert out["aggregate"]["n_clips"] == 3
    assert set(out["insufficient"]) == {"aiming"}


def test_baseline_by_category_counts_runs_not_frames():
    out = baseline_by_category([("solo", _spike_clip())], k=6.0, min_clips=1)
    row = out["categories"]["solo"]
    assert row["flagged"] == 1, "单帧飞点只命中 1 帧"
    assert row["runs"] == 1, "置信区间按独立 run 计数"
    # 1 命中 / (100×1) cells × 1000
    assert row["rate_per_1k_cells"] == 10.0
    assert row["ci95_pct"] == 196.0, "单 run 的相对 CI 退化为 196%"

