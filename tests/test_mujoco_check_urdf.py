# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""MuJoCo 复核工具的单测：模型、限位表、零位运动学、回放口径。

只在装了 mujoco 的环境跑（可选依赖 mujoco 组）；没装则整文件跳过。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from tools.mujoco_check_urdf import (   # noqa: E402
    DEFAULT_LIMITS,
    DEFAULT_URDF,
    FEET,
    check_limits,
    compile_model,
    load_limits,
    print_sweep_table,
    replay,
    rpy_to_quat,
    _quantile,
)
from verticals.gait_unit.motion import MotionClip   # noqa: E402


def _static_clip(n_frames: int = 40, root_z: float = 0.8, fps: float = 120.0) -> MotionClip:
    """根固定、全部关节为零的静止轨迹（可直接核对几何量）。"""
    _, qpos_addr, _, _, _ = compile_model_cached()
    names = ["root_pos_x(m)", "root_pos_y(m)", "root_pos_z(m)",
             "root_rot_w", "root_rot_x", "root_rot_y", "root_rot_z"]
    names += [f"dof_{n}(rad)" for n in qpos_addr]
    ch = np.zeros((n_frames, len(names)), dtype=np.float64)
    ch[:, 2] = root_z
    ch[:, 3] = 1.0
    return MotionClip(fps=fps, channel_names=tuple(names), channels=ch)


_CACHE: dict = {}


def compile_model_cached():
    if "m" not in _CACHE:
        model, qpos_addr, joint_range, feet, joints = compile_model(Path(DEFAULT_URDF))
        _CACHE.update(model=model, qpos_addr=qpos_addr, joint_range=joint_range,
                      feet=feet, joints=joints)
    return (_CACHE["model"], _CACHE["qpos_addr"], _CACHE["joint_range"],
            _CACHE["feet"], _CACHE["joints"])


def test_model_hinges_match_limit_table():
    _, _, joint_range, feet, _ = compile_model_cached()
    assert len(joint_range) == 29
    assert set(feet) == set(FEET)

    rows = check_limits(joint_range, load_limits(Path(DEFAULT_LIMITS)))
    mismatch = [r for r in rows if r["status"] != "一致"]
    assert not mismatch, mismatch


def test_zero_pose_kinematics():
    """零位姿态下踝关节应左右对称、距骨盆约 0.757 m，脚底略高于地面。"""
    import mujoco

    model, _, _, feet, _ = compile_model_cached()
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qpos[2] = 0.8
    data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)

    left = data.xpos[feet["left_ankle_roll_link"]]
    right = data.xpos[feet["right_ankle_roll_link"]]
    assert abs(left[0]) < 1e-5 and abs(right[0]) < 1e-5
    assert left[1] > 0.05 > right[1], "左右踝应分居两侧"
    assert abs(left[1] + right[1]) < 1e-5, "左右踝应关于中线对称"
    assert 0.74 < (0.8 - left[2]) < 0.78, f"腿长异常: {left[2]}"


def test_replay_static_pose_has_no_penetration_or_slip():
    model, qpos_addr, _, feet, _ = compile_model_cached()
    clip = _static_clip()
    rep = replay(model, qpos_addr, feet, clip, sole_offset=0.035, contact_thresh=0.02)

    assert rep["frames"] == 40
    # 静止且双脚都在接触阈值内：相对穿透为 0，滑移为 0，无腾空
    assert rep["penetration_rel"] == 0.0
    assert all(v == 1.0 for v in rep["contact_ratio"].values())
    assert rep["slip_all"]["max"] == 0.0
    assert rep["flight_ratio"] == 0.0
    # 零位下脚底高度 = 0.0431 - 0.035 ≈ 0.008 m
    assert abs(rep["sole_min"]["median"] - 0.008) < 0.002


def test_replay_detects_root_drop():
    """根高度压到 0.75 m 时脚底应落在地面参考以下，穿透量为正。"""
    model, qpos_addr, _, feet, _ = compile_model_cached()
    clip = _static_clip(root_z=0.75)
    rep = replay(model, qpos_addr, feet, clip, sole_offset=0.035, contact_thresh=0.02)
    assert rep["penetration_abs"] > 0.01


def test_rpy_to_quat_conventions():
    assert np.allclose(rpy_to_quat(0, 0, 0), [1, 0, 0, 0])
    w, x, y, z = rpy_to_quat(0, 0, math.pi / 2)
    assert np.allclose([w, z], [math.cos(math.pi / 4), math.sin(math.pi / 4)])
    assert abs(x) < 1e-12 and abs(y) < 1e-12

def test_quantile_skips_missing():
    assert _quantile([None, 0.1, 0.3], 50) == 0.2
    assert _quantile([], 50) is None
    assert _quantile([None], 50) is None


def test_sweep_table_renders_missing_as_dash(capsys):
    res = {
        "overall": {"clips": 2, "frames": 300, "pen_rel_p50": 0.001, "pen_rel_max": 0.004,
                    "contact_p50": 0.8, "slip_p50": 0.01, "slip_c50": 0.05,
                    "slip_c95": 0.2, "slip_max": 0.6, "flight_p50": 0.02},
        "categories": {
            "1.1 基础动作": {"clips": 1, "frames": 100, "pen_rel_p50": 0.001,
                             "pen_rel_max": 0.004, "contact_p50": 0.8, "slip_p50": 0.01,
                             "slip_c50": 0.05, "slip_c95": 0.2, "slip_max": 0.6,
                             "flight_p50": 0.02},
            "空类别": {"clips": 1, "frames": 200, "pen_rel_p50": None, "pen_rel_max": None,
                       "contact_p50": None, "slip_p50": None, "slip_c50": None,
                       "slip_c95": None, "slip_max": None, "flight_p50": None},
        },
    }
    print_sweep_table(res)
    out = capsys.readouterr().out
    assert "| 合计 |" in out
    assert "| 1.1 基础动作 | 1 | 100 | 1.0 / 4.0 | 80.0% | 0.010 |" in out
    assert "空类别" in out and "—" in out
