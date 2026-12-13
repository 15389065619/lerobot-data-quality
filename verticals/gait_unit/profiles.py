# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""按动作类别的规则参数与误报基线（数据驱动，LAFAN1 77 段校准）。

两层设计（源自 LAFAN1 校准的教训，2026-11-20；校准数字为 2026-12-06
按滑动窗口版 mad_jump 重跑后的值）：
  1. k 固定在 6：注入基准分辨不出 k 对查全的好处——时间戳两类与漂移的
     查全与 k 无关，joint_limit 注入导致的检出在四个 k 下是 23/20/23/23
     （共 101 例；表观查全 50 → 37 只是底片固有 mad_jump 报警带来的自动
     命中在减少）。k 能改变的是底片报警密度和丢帧接缝处的连带误报
     （k=6 时 8 条，k≥10 为 0）。取 6 是沿用原设计，不是因为它查全更高。
     这套设计诞生时的论据是整集 MAD 版校准表上 walk 本底 21、ground 49
     （/千帧×关节），提 k 压本底会让中等缺陷致盲；现行校准表下 k=6 的
     各类本底是 0.66–4.37，这组数字已不适用。
  2. 校准表用于分级排序：CALIBRATED_BASELINES 记录每个类别在 k=6 下的
     本底报警率——复核队列按"超出该类别本底的显著程度"排优先级，
     而不是把本底误当缺陷。LAFAN1 的带不能直接套到厂商重定向数据上
     （EVAL §12.6），换采集源要在目标域重标。

类别解析：从数据路径关键词匹配（样本目录自带类别名）；未知回落 default。
高动态特殊档（MotionDecode 的 High_Dynamic 路径）：k=10 + 跳过 root_pos_*
（局部口径下平滑的 root 位移不再被判为跳变，跳过保留作兜底；快速屈膝
在 k=6 仍会报、k=10 后消失，见 tests/test_gait_unit_tier2.py）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CALIBRATION_PATH = REPO / "reports" / "gait" / "lafan1_calibration.json"

__all__ = ["BUILT_IN_PROFILES", "resolve_profile", "profile_params",
           "calibrated_baselines"]

BUILT_IN_PROFILES: dict[str, dict] = {
    "default": {
        "mad_jump_k": 6.0,
        "mad_jump_skip_channel_patterns": [],
        # 空间层：接触 = 高度 ≤ ground + contact_h_max，且 |竖直速度| ≤
        # contact_vertical_speed_max；打滑 = 接触帧水平速度 >
        # skating_speed_max。纯高度阈值会把摆动期贴地的快脚算成接触，
        # 导致打滑段数虚高（LAFAN1 实测 walk1 434 → 98，walk 档）。
        "contact_h_max": 0.05,
        "contact_vertical_speed_max": 0.15,
        "skating_speed_max": 0.4,
        "skating_min_contact_frames": 5,
        # 骨长相对容差的绝对下限：低于 1cm 的骨段跳过，避免毫米级末端骨
        # 把数值噪声放大成 191% 这类假警（LAFAN1 实测）。
        "bone_length_min_m": 0.01,
    },
    "high_dynamic": {
        # MotionDecode High_Dynamic 路径：跳过被动作支配的 root_pos 通道
        "mad_jump_k": 10.0,
        "mad_jump_skip_channel_patterns": ["root_pos_*"],
    },
    # 走路抬脚高度低，5cm 会把摆动期整段圈进接触，收紧到 2cm
    "walk": {"contact_h_max": 0.02},
    "run": {"contact_h_max": 0.05},
    "sprint": {"contact_h_max": 0.05},
    "jumps": {"contact_h_max": 0.05},
}

# 类别关键词 → 档位（首个命中生效；顺序即优先级）
# 每个关键词按「词边界」匹配路径分段：run 命中 run3_subject1 / run1，
# 但不命中 runner / runtime。历史上用裸子串匹配，CI 的临时目录
# /tmp/pytest-of-runner/... 让 default 被误判成 run（2026-12-02）。
_PROFILE_KEYWORDS = (
    ("high_dynamic", ("high_dynamic",)),
    ("walk", ("walk",)),
    ("run", ("run",)),
    ("sprint", ("sprint",)),
    ("dance", ("dance",)),
    ("jumps", ("jumps",)),
    ("ground", ("ground",)),
    ("fight", ("fight",)),
    ("push", ("push",)),
    ("fallAndGetUp", ("fallandgetup", "fall")),
    ("obstacles", ("obstacles",)),
    ("aiming", ("aiming",)),
)

# 预编译：字母边界（前后不能紧跟英文字母），数字/下划线/点号都算边界，
# 因此 walk3_subject1.bvh、BM_Walk_00001.csv 仍能命中。
_PROFILE_PATTERNS = tuple(
    (
        profile,
        tuple(
            re.compile(rf"(?<![A-Za-z]){re.escape(keyword)}(?![A-Za-z])", re.IGNORECASE)
            for keyword in keywords
        ),
    )
    for profile, keywords in _PROFILE_KEYWORDS
)

_CALIBRATED_BASELINES: dict[str, float] | None = None


def calibrated_baselines() -> dict[str, float]:
    """LAFAN1 校准的各类别本底报警率（k=6，每千帧×关节被标帧数）。

    懒加载 reports/gait/lafan1_calibration.json；文件缺失时返回空 dict
    （此时 profile_params 不带 baseline 字段，报告少一列上下文而已）。
    """
    global _CALIBRATED_BASELINES
    if _CALIBRATED_BASELINES is None:
        if CALIBRATION_PATH.is_file():
            raw = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
            cats = raw.get("categories", {})
            _CALIBRATED_BASELINES = {
                c: float(per_k.get("6.0", 0.0)) for c, per_k in cats.items()
            }
        else:
            _CALIBRATED_BASELINES = {}
    return _CALIBRATED_BASELINES


def resolve_profile(path: str | Path) -> str:
    """从数据路径解析动作类别档位；未命中关键词回落 default。

    只按「路径分段 + 词边界」匹配，避免父目录里的偶然子串（例如
    /home/runner、runtime、drum）把无关数据误判成某个类别。
    """
    parts = Path(path).parts
    for profile, patterns in _PROFILE_PATTERNS:
        if any(pattern.search(part) for pattern in patterns for part in parts):
            return profile
    return "default"


def profile_params(name: str) -> dict:
    """取档位参数；附该类别在 LAFAN1 校准下的本底报警率（k=6，若已知）。

    以 default 为基底再覆盖类别差异——类别档只写自己改的键，
    避免漏写 mad_jump_k 之类的公共参数。
    """
    params = dict(BUILT_IN_PROFILES["default"])
    params.update(BUILT_IN_PROFILES.get(name, {}))
    baselines = calibrated_baselines()
    if name in baselines:
        params["baseline_rate_per_1k"] = baselines[name]
    return params
