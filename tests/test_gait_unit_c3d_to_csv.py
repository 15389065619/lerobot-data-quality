"""C3D → 长表转换：遮挡点必须保留为 NaN，不能被插值补掉。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from verticals.gait_unit.c3d_to_csv import c3d_to_long, write_csv


def test_unlabeled_points_become_nan_not_interpolated():
    pos = np.array([[[0.0, 0.0, 1000.0], [10.0, 0.0, 1000.0]],
                    [[1.0, 0.0, 1000.0], [20.0, 0.0, 1000.0]]])   # 毫米
    cam = np.array([[2.0, -1.0], [2.0, 3.0]])                     # -1 = 未标记
    rows, labels = c3d_to_long(pos, cam, ["RTOE", "LTOE"], fps=50.0,
                               unit_scale=0.001)
    assert rows.shape == (4, 5)
    assert labels == {0: "RTOE", 1: "LTOE"}
    # 第 0 帧的 LTOE 未标记：必须是 NaN，而不是沿用后一帧
    missing = rows[(rows[:, 0] == 0.0) & (rows[:, 1] == 1)][0]
    assert np.isnan(missing[2:]).all()
    # 有效点按毫米→米换算
    first = rows[(rows[:, 0] == 0.0) & (rows[:, 1] == 0)][0]
    assert first[2] == 0.0 and first[4] == 1.0
    recovered = rows[(rows[:, 0] == 0.02) & (rows[:, 1] == 1)][0]
    assert recovered[2] == 0.02


def test_csv_roundtrip_keeps_nan(tmp_path):
    pos = np.zeros((2, 1, 3))
    pos[1, 0, 0] = 5.0
    cam = np.array([[2.0], [-1.0]])
    rows, _ = c3d_to_long(pos, cam, ["A"], fps=50.0)
    target = tmp_path / "clip.csv"
    write_csv(rows, target)
    back = pd.read_csv(target)
    assert list(back.columns) == ["timestamp", "marker_id", "x", "y", "z"]
    assert len(back) == 2
    assert np.isnan(back.loc[1, "x"])