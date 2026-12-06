"""跨源对照脚本的纯函数验收：路径到类别的映射、池化口径、带判读。"""

from __future__ import annotations

from pathlib import Path

from tools.gait_cross_dataset import _pool, _verdict, lafan1_category, source_group


def test_lafan1_category_from_path_segments():
    assert lafan1_category(Path("1.14.Dance_and_Performance/1.14.6.Classical_Dance/a.csv")) == "dance"
    assert lafan1_category(Path("1.1.Basic_Movement_Category/1.1.1.High_Dynamic_Movement/b.csv")) == "jumps"
    assert lafan1_category(Path("1.6.Crawling_Category/c.csv")) == "ground"
    assert lafan1_category(Path("1.12.Action_Sequences_and_Comp/d.csv")) == "multipleActions"
    assert lafan1_category(Path("1.4.Constrained_Gait_Category/1.4.2.Weight_Carrying/e.csv")) == "walk"
    assert lafan1_category(Path("1.3.Basic_Gait_Category/f.csv")) == "walk"
    # 没有 LAFAN1 对应类别的只报实测值，不判读
    assert lafan1_category(Path("1.11.Special_Population_Actions/g.csv")) is None


def test_source_group_strips_numeric_prefix():
    assert source_group(Path("1.11.Special_Population_Actions/g.csv")) == "Special_Population_Actions"
    assert source_group(Path("4. Martial_Arts/h.csv")) == "Martial_Arts"


def test_pool_sums_counts_instead_of_averaging_rates():
    # 长集低报警率 + 短集高报警率：池化结果应接近长集，而不是两集报警率的平均
    long_rec = {"tj_dof": 10_000, "tj_all": 12_000, "flagged_dof_k6": 100, "flagged_all_k6": 120}
    short_rec = {"tj_dof": 100, "tj_all": 120, "flagged_dof_k6": 50, "flagged_all_k6": 60}
    out = _pool([long_rec, short_rec], (6.0,))
    assert out["n_episodes"] == 2
    # (100 + 50) / 10,100 × 1000；逐集均值会给出 (10 + 500) / 2 = 255
    assert out["rate_dof"] == {"6": 14.85}
    assert out["rate_all"] == {"6": 14.85}


def test_verdict_against_half_band():
    assert _verdict(100.0, 100.0, 0.5) == ([50.0, 150.0], "in_band")
    band, verdict = _verdict(40.0, 30.0, 0.5)
    assert band == [15.0, 45.0] and verdict == "in_band"
    assert _verdict(46.0, 30.0, 0.5)[1] == "out_above"
    assert _verdict(14.0, 30.0, 0.5)[1] == "out_below"
