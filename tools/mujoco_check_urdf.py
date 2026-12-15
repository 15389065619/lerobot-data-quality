# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""用 MuJoCo 独立复核 G1 限位表、并把 MotionDecode 轨迹按 URDF 运动学回放一遍。

三件事：
  1. 限位：把 URDF 转成 MJCF 编译后，逐关节比对 MuJoCo 看到的 range 与
     config/g1_29dof_limits.json（Tier 2 规则的数据基础），列出不一致项。
  2. 超限：把 W 帧 × D 通道的轨迹逐通道对照限位，统计超限帧数与最大超出量；
     只有一侧超限且方向统一时提示可能是符号翻转（joint_limit 低召回的候选根因）。
  3. 回放：每帧按 root_pos/root_rot + 29 个关节角设置 qpos，用 URDF 运动学
     算左右踝位置，输出脚底高度、穿透深度、接触占比、接触期滑移速度、腾空占比。

关于精度边界（写进输出，避免误读）：
  - URDF 只带几何引用、不带 STL，本工具只建运动学树 + 一个自由基座，不加碰撞体；
    脚底高度 = 踝关节原点 z − --sole-offset（默认 0.035 m，G1 踝到脚底的经验值）。
    因此这里给的是几何量，不是 MuJoCo 接触求解结果。
  - 世界原点是否在地面由数据决定：输出同时给绝对口径（z=0）与本轨迹口径
    （减去脚底高度的 1% 分位），后者用于跨录制场地比较。

用法：
  python tools/mujoco_check_urdf.py --check-limits
  python tools/mujoco_check_urdf.py --motion "data/.../CGC_Forward_Walking_00010.csv"
  python tools/mujoco_check_urdf.py --motion <csv> --json out.json --print-frames 5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:   # 直接以脚本方式运行时也能 import verticals.*
    sys.path.insert(0, str(REPO))
DEFAULT_URDF = REPO / "tests" / "assets" / "g1_description" / "g1_29dof.urdf"
DEFAULT_LIMITS = REPO / "config" / "g1_29dof_limits.json"
DEFAULT_SOLE_OFFSET = 0.035
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass
class UrdfJoint:
    name: str
    kind: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None


def parse_urdf(path: Path) -> tuple[list[str], list[UrdfJoint]]:
    """读 URDF 的链结构。只取运动学需要的字段，网格/惯性一概忽略。"""
    root = ET.parse(path).getroot()
    links = [link.get("name") for link in root.findall("link")]
    joints: list[UrdfJoint] = []
    for j in root.findall("joint"):
        origin = j.find("origin")
        xyz = _floats(origin.get("xyz") if origin is not None else None, 3)
        rpy = _floats(origin.get("rpy") if origin is not None else None, 3)
        axis_el = j.find("axis")
        axis = _floats(axis_el.get("xyz") if axis_el is not None else None, 3, default=(0.0, 0.0, 1.0))
        limit_el = j.find("limit")
        lower = upper = None
        if limit_el is not None:
            if limit_el.get("lower") is not None:
                lower = float(limit_el.get("lower"))
            if limit_el.get("upper") is not None:
                upper = float(limit_el.get("upper"))
        joints.append(UrdfJoint(
            name=j.get("name"), kind=j.get("type"),
            parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            xyz=xyz, rpy=rpy, axis=axis, lower=lower, upper=upper,
        ))
    return links, joints


def _floats(text: str | None, n: int, default: tuple[float, ...] | None = None) -> tuple[float, ...]:
    if text is None:
        return default if default is not None else (0.0,) * n
    vals = [float(x) for x in text.split()]
    return tuple(vals[:n]) if len(vals) >= n else tuple(default or (0.0,) * n)


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF 的固定轴 XYZ（等价于 Rz·Ry·Rx）转 wxyz 四元数。"""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return w, x, y, z


def build_mjcf(links: list[str], joints: list[UrdfJoint]) -> str:
    """把 URDF 链树写成 MJCF：只有一个自由基座，不带任何几何体。"""
    children: dict[str, list[UrdfJoint]] = {}
    child_links = set()
    for j in joints:
        children.setdefault(j.parent, []).append(j)
        child_links.add(j.child)
    roots = [name for name in links if name not in child_links]
    if len(roots) != 1:
        raise ValueError(f"URDF 根链不唯一: {roots}")

    lines = [
        '<mujoco model="g1_29dof_kinematic">',
        '  <compiler angle="radian" autolimits="false"/>',
        '  <option gravity="0 0 0"/>',
        "  <worldbody>",
    ]

    def emit_children(link: str, pad: str) -> None:
        for j in children.get(link, []):
            qw, qx, qy, qz = rpy_to_quat(*j.rpy)
            px, py, pz = j.xyz
            lines.append(f'{pad}<body name="{j.child}" pos="{px} {py} {pz}" '
                         f'quat="{qw} {qx} {qy} {qz}">')
            lines.append(f'{pad}  <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>')
            if j.kind in ("revolute", "continuous"):
                lo = -math.pi if j.lower is None else j.lower
                hi = math.pi if j.upper is None else j.upper
                ax, ay, az = j.axis
                lines.append(f'{pad}  <joint name="{j.name}" type="hinge" '
                             f'axis="{ax} {ay} {az}" range="{lo} {hi}" limited="true"/>')
            elif j.kind != "fixed":
                raise ValueError(f"未支持的关节类型 {j.kind}: {j.name}")
            emit_children(j.child, pad + "  ")
            lines.append(f"{pad}</body>")

    lines.append(f'    <body name="{roots[0]}">')
    lines.append('      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>')
    lines.append('      <freejoint name="root"/>')
    emit_children(roots[0], "      ")
    lines.append("    </body>")
    lines.append("  </worldbody>")
    lines.append("</mujoco>")
    return "\n".join(lines)

def compile_model(urdf: Path):
    """URDF → MJCF → model，并给出 name→qpos 地址与足端 body id。"""
    import mujoco

    links, joints = parse_urdf(urdf)
    model = mujoco.MjModel.from_xml_string(build_mjcf(links, joints))
    qpos_addr: dict[str, int] = {}
    joint_range: dict[str, tuple[float, float]] = {}
    for i in range(model.njnt):
        if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        qpos_addr[name] = int(model.jnt_qposadr[i])
        joint_range[name] = (float(model.jnt_range[i][0]), float(model.jnt_range[i][1]))
    feet = {name: int(model.body(name).id) for name in FEET}
    return model, qpos_addr, joint_range, feet, joints


def load_limits(path: Path) -> dict[str, tuple[float, float]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, tuple[float, float]] = {}
    for name, v in (raw.get("joints") or {}).items():
        if isinstance(v, dict) and "lower" in v and "upper" in v:
            out[name] = (float(v["lower"]), float(v["upper"]))
    return out


def check_limits(joint_range: dict[str, tuple[float, float]],
                 limits: dict[str, tuple[float, float]]) -> list[dict]:
    """MuJoCo 编译后的 range 与限位表逐项比对（rad）。"""
    rows = []
    for name in sorted(set(joint_range) | set(limits)):
        got = joint_range.get(name)
        want = limits.get(name)
        if got is None:
            rows.append({"joint": name, "status": "URDF 缺", "urdf": None, "table": want})
        elif want is None:
            rows.append({"joint": name, "status": "表缺", "urdf": got, "table": None})
        else:
            d_lo, d_hi = got[0] - want[0], got[1] - want[1]
            status = "一致" if max(abs(d_lo), abs(d_hi)) < 1e-6 else "不一致"
            rows.append({"joint": name, "status": status, "urdf": got, "table": want,
                         "d_lower": round(d_lo, 9), "d_upper": round(d_hi, 9)})
    return rows


def check_channels(clip, limits: dict[str, tuple[float, float]]) -> list[dict]:
    """轨迹逐通道对照限位：超限帧数、最大超出量、单侧性提示。"""
    rows = []
    for i, ch in enumerate(clip.channel_names):
        name = ch[len("dof_"):-len("(rad)")] if ch.startswith("dof_") and ch.endswith("(rad)") else None
        if name is None or name not in limits:
            continue
        lo, hi = limits[name]
        vals = clip.channels[:, i]
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            continue
        below = int((finite < lo).sum())
        above = int((finite > hi).sum())
        over_lo = float(max(0.0, lo - finite.min()))
        over_hi = float(max(0.0, finite.max() - hi))
        note = ""
        if below and not above and over_lo > 0.1:
            note = "仅下侧超限，疑符号/零位偏差"
        elif above and not below and over_hi > 0.1:
            note = "仅上侧超限，疑符号/零位偏差"
        rows.append({
            "channel": ch, "lower": lo, "upper": hi,
            "min": round(float(finite.min()), 5), "max": round(float(finite.max()), 5),
            "frames_below": below, "frames_above": above,
            "over_lower": round(over_lo, 5), "over_upper": round(over_hi, 5),
            "frames_total": int(finite.size), "note": note,
        })
    return rows


def replay(model, qpos_addr: dict[str, int], feet: dict[str, int], clip,
           sole_offset: float, contact_thresh: float) -> dict:
    """按帧设置 qpos 做正向运动学，给出脚底高度/穿透/接触/滑移/腾空。"""
    import mujoco

    data = mujoco.MjData(model)
    fps = float(clip.fps)
    dt = 1.0 / fps
    idx = {ch: i for i, ch in enumerate(clip.channel_names)}

    def col(name: str) -> np.ndarray:
        return clip.channels[:, idx[name]] if name in idx else np.full(clip.n_frames, np.nan)

    root_pos = np.stack([col("root_pos_x(m)"), col("root_pos_y(m)"), col("root_pos_z(m)")], axis=1)
    root_quat = np.stack([col("root_rot_w"), col("root_rot_x"),
                          col("root_rot_y"), col("root_rot_z")], axis=1)

    sole = {name: np.full(clip.n_frames, np.nan) for name in feet}
    xy = {name: np.zeros((clip.n_frames, 2)) for name in feet}
    for t in range(clip.n_frames):
        data.qpos[:] = 0.0
        data.qpos[0:3] = root_pos[t]
        data.qpos[3:7] = root_quat[t]
        for i, ch in enumerate(clip.channel_names):
            if ch.startswith("dof_") and ch.endswith("(rad)"):
                addr = qpos_addr.get(ch[len("dof_"):-len("(rad)")])
                if addr is not None:
                    data.qpos[addr] = clip.channels[t, i]
        mujoco.mj_forward(model, data)
        for name, bid in feet.items():
            pos = data.xpos[bid]
            sole[name][t] = float(pos[2]) - sole_offset
            xy[name][t] = pos[:2]

    heights = np.vstack([sole[n] for n in feet])
    min_sole = np.nanmin(heights, axis=0)
    ground_ref = float(np.nanpercentile(min_sole, 1)) if np.isfinite(min_sole).any() else 0.0
    contact = {name: sole[name] <= (contact_thresh + ground_ref) for name in feet}

    slip = {}
    for name in feet:
        d = np.linalg.norm(np.diff(xy[name], axis=0), axis=1) / dt
        # 只在「连续三帧都接触」的中点算滑移：落地/离地那一帧踝点本身在快速移动，
        # 算进来会得到 0.5 m/s 量级的假滑移。
        c = contact[name]
        stable = np.zeros_like(d, dtype=bool)
        if len(c) >= 3:
            stable[1:] = c[1:-1] & c[:-2] & c[2:]
        slip[name] = np.where(stable, d, np.nan)

    all_slip = np.concatenate([slip[n][np.isfinite(slip[n])] for n in feet]) if feet else np.array([])
    flight = ~(contact[FEET[0]] | contact[FEET[1]])
    runs, cur = [], 0
    for flag in flight:
        if flag:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)

    def stat(a: np.ndarray) -> dict:
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"n": 0}
        return {"n": int(a.size), "median": round(float(np.median(a)), 4),
                "p95": round(float(np.percentile(a, 95)), 4), "max": round(float(np.max(a)), 4)}

    return {
        "frames": int(clip.n_frames),
        "fps": fps,
        "sole_offset": sole_offset,
        "contact_thresh": contact_thresh,
        "ground_ref_z": round(ground_ref, 4),
        "sole_min": stat(min_sole),
        "penetration_abs": round(float(max(0.0, -np.nanmin(min_sole))), 4),
        "penetration_rel": round(float(max(0.0, ground_ref - np.nanmin(min_sole))), 4),
        "contact_ratio": {name: round(float(contact[name].mean()), 4) for name in feet},
        "slip_speed": {name: stat(slip[name]) for name in feet},
        "slip_all": stat(all_slip),
        "flight_ratio": round(float(flight.mean()), 4),
        "flight_runs": runs,
        "per_frame": {
            "sole_min": np.round(min_sole, 4).tolist(),
            "contact": {name: contact[name].tolist() for name in feet},
            "slip": {name: np.round(slip[name], 4).tolist() for name in feet},
        },
    }


def _clip_metrics(clip, model, qpos_addr, feet, sole_offset: float, contact_thresh: float) -> dict:
    """单条轨迹的汇总指标（只留标量，便于汇总与进程间传递）。"""
    rep = replay(model, qpos_addr, feet, clip, sole_offset, contact_thresh)
    return {
        "frames": rep["frames"],
        "penetration_rel": rep["penetration_rel"],
        "penetration_abs": rep["penetration_abs"],
        "ground_ref_z": rep["ground_ref_z"],
        "contact_left": rep["contact_ratio"][FEET[0]],
        "contact_right": rep["contact_ratio"][FEET[1]],
        "slip_p50": rep["slip_all"].get("median"),
        "slip_p95": rep["slip_all"].get("p95"),
        "slip_max": rep["slip_all"].get("max"),
        "flight_ratio": rep["flight_ratio"],
    }


_WORKER: dict = {}


def _init_worker(urdf: str, sole_offset: float, contact_thresh: float) -> None:
    _WORKER.update(model, qpos_addr, feet)  if False else None
    model, qpos_addr, _, feet, _ = compile_model(Path(urdf))
    _WORKER.update({"model": model, "qpos_addr": qpos_addr, "feet": feet,
                    "sole_offset": sole_offset, "contact_thresh": contact_thresh})


def _worker_one(path: str) -> dict:
    from verticals.gait_unit.adapters.motiondecode import load_motiondecode_csv

    try:
        clip = load_motiondecode_csv(path)
        m = _clip_metrics(clip, _WORKER["model"], _WORKER["qpos_addr"], _WORKER["feet"],
                          _WORKER["sole_offset"], _WORKER["contact_thresh"])
        return {"path": path, "ok": True, **m}
    except Exception as exc:                      # 单条坏文件不拖垮整轮扫描
        return {"path": path, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _quantile(values: list[float], q: float) -> float | None:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return round(float(np.percentile(vals, q)), 4)


def sweep(root: Path, urdf: Path, sole_offset: float, contact_thresh: float,
          workers: int) -> dict:
    """扫一个目录下所有 MotionDecode CSV，按顶层类别汇总。"""
    import concurrent.futures as cf

    files = sorted(str(p) for p in root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"{root} 下没有 CSV")
    print(f"待回放 {len(files)} 条轨迹，{workers} 个进程", flush=True)

    rows: list[dict] = []
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                initargs=(str(urdf), sole_offset, contact_thresh)) as pool:
        for i, res in enumerate(pool.map(_worker_one, files), 1):
            res["category"] = Path(res["path"]).relative_to(root).parts[0]
            rows.append(res)
            if i % 25 == 0 or i == len(files):
                print(f"  {i}/{len(files)}", flush=True)

    ok = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]
    groups: dict[str, list[dict]] = {}
    for r in ok:
        groups.setdefault(r["category"], []).append(r)

    def summarize(items: list[dict]) -> dict:
        return {
            "clips": len(items),
            "frames": int(sum(r["frames"] for r in items)),
            "pen_rel_p50": _quantile([r["penetration_rel"] for r in items], 50),
            "pen_rel_max": _quantile([r["penetration_rel"] for r in items], 100),
            "contact_p50": _quantile([(r["contact_left"] + r["contact_right"]) / 2 for r in items], 50),
            "slip_p50": _quantile([r["slip_p50"] for r in items], 50),
            "slip_c50": _quantile([r["slip_p95"] for r in items], 50),
            "slip_c95": _quantile([r["slip_p95"] for r in items], 95),
            "slip_max": _quantile([r["slip_max"] for r in items], 100),
            "flight_p50": _quantile([r["flight_ratio"] for r in items], 50),
        }

    return {
        "root": str(root),
        "n_files": len(files),
        "n_ok": len(ok),
        "n_failed": len(bad),
        "failures": [{"path": r["path"], "error": r["error"]} for r in bad],
        "overall": summarize(ok),
        "categories": {k: summarize(v) for k, v in sorted(groups.items())},
        "clips": ok,
    }


def print_sweep_table(res: dict) -> None:
    """按类别打印 markdown 表（穿透单位 mm，滑移 m/s）。"""

    def fmt(v, nd=3, unit=""):
        return "—" if v is None else f"{v:.{nd}f}{unit}"

    def pct(v):
        return "—" if v is None else f"{v:.1%}"

    def mm(v):
        return "—" if v is None else f"{v * 1000:.1f}"

    header = ("| 类别 | 片段 | 帧 | 相对穿透 p50 / max (mm) | 接触占比 p50 | 滑移中位 p50 (m/s) "
              "| 片段滑移 p95 中位 / p95 (m/s) | 单片段滑移最大 (m/s) | 腾空 p50 |")
    print()
    print(header)
    print("|---|---:|---:|---|---:|---:|---|---:|---:|")

    def line(name: str, s: dict) -> str:
        return (f"| {name} | {s['clips']} | {s['frames']} "
                f"| {mm(s['pen_rel_p50'])} / {mm(s['pen_rel_max'])} "
                f"| {pct(s['contact_p50'])} "
                f"| {fmt(s['slip_p50'])} "
                f"| {fmt(s['slip_c50'])} / {fmt(s['slip_c95'])} "
                f"| {fmt(s['slip_max'])} "
                f"| {pct(s['flight_p50'])} |")

    for name, s in res["categories"].items():
        print(line(name, s))
    print(line("合计", res["overall"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MuJoCo 复核 G1 限位表并回放 MotionDecode 轨迹")
    ap.add_argument("--urdf", default=str(DEFAULT_URDF))
    ap.add_argument("--limits", default=str(DEFAULT_LIMITS))
    ap.add_argument("--motion", help="MotionDecode 宽表 CSV（120 fps）")
    ap.add_argument("--sweep", help="递归回放一个目录下所有 CSV，按顶层目录分类汇总")
    ap.add_argument("--workers", type=int, default=1, help="--sweep 的进程数")
    ap.add_argument("--fps", type=float, default=None, help="覆盖数据里的帧率")
    ap.add_argument("--sole-offset", type=float, default=DEFAULT_SOLE_OFFSET,
                    help="踝关节原点到脚底的距离（米），默认 0.035")
    ap.add_argument("--contact-thresh", type=float, default=0.02,
                    help="离地多少米内算接触，默认 0.02")
    ap.add_argument("--check-limits", action="store_true", help="只做限位表比对")
    ap.add_argument("--print-frames", type=int, default=0, help="打印前 N 帧的脚底高度与滑移")
    ap.add_argument("--json", help="把结果写成 JSON")
    args = ap.parse_args(argv)

    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("需要 mujoco：pip install lerobot-data-quality[mujoco]", file=sys.stderr)
        return 2

    urdf, limits_path = Path(args.urdf), Path(args.limits)
    if not urdf.is_file():
        print(f"URDF 不存在: {urdf}", file=sys.stderr)
        return 2

    if args.sweep:
        res = sweep(Path(args.sweep), urdf, args.sole_offset, args.contact_thresh,
                    max(1, args.workers))
        print(f"成功 {res['n_ok']} / 失败 {res['n_failed']}")
        for f in res["failures"][:5]:
            print(f"  [失败] {Path(f['path']).name}: {f['error']}")
        print_sweep_table(res)
        if args.json:
            Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                                       encoding="utf-8")
            print(f"结果 -> {args.json}")
        return 0 if not res["n_failed"] else 1

    model, qpos_addr, joint_range, feet, _ = compile_model(urdf)
    limits = load_limits(limits_path)

    out: dict = {"urdf": str(urdf), "limits": str(limits_path),
                 "n_hinge": len(joint_range), "n_table": len(limits)}
    print(f"模型：{len(joint_range)} 个铰链关节，{len(feet)} 个足端 body；限位表 {len(limits)} 项")

    rows = check_limits(joint_range, limits)
    bad = [r for r in rows if r["status"] != "一致"]
    print(f"限位比对：{len(rows) - len(bad)}/{len(rows)} 一致"
          + ("" if not bad else f"，不一致/缺失 {len(bad)} 项"))
    for r in bad:
        print(f"  [{r['status']}] {r['joint']}  urdf={r['urdf']}  表={r['table']}"
              + (f"  Δ=({r.get('d_lower')}, {r.get('d_upper')})" if "d_lower" in r else ""))
    out["limit_rows"] = rows

    if args.motion:
        from verticals.gait_unit.adapters.motiondecode import load_motiondecode_csv

        clip = load_motiondecode_csv(args.motion, fps=args.fps or 120.0)
        print(f"轨迹：{Path(args.motion).name}  {clip.n_frames} 帧 × {clip.n_channels} 通道 @ {clip.fps:g} fps")

        ch_rows = check_channels(clip, limits)
        hits = [r for r in ch_rows if r["frames_below"] or r["frames_above"]]
        print(f"超限：{len(hits)}/{len(ch_rows)} 个通道出现越限"
              + ("" if not hits else f"（合计 {sum(r['frames_below'] + r['frames_above'] for r in hits)} 帧次）"))
        for r in sorted(hits, key=lambda x: -(x["frames_below"] + x["frames_above"]))[:8]:
            print(f"  {r['channel']:38} 下 {r['frames_below']:4} 上 {r['frames_above']:4} 帧"
                  f"  越 {max(r['over_lower'], r['over_upper']):.3f} rad  {r['note']}")
        out["channel_rows"] = ch_rows

        rep = replay(model, qpos_addr, feet, clip, args.sole_offset, args.contact_thresh)
        out["replay"] = rep
        print(f"回放：脚底最低 {rep['sole_min']['median']:.4f} m（p95 {rep['sole_min']['p95']:.4f}），"
              f"地面参考 {rep['ground_ref_z']:.4f} m")
        print(f"  穿透：绝对 {rep['penetration_abs']:.4f} m / 相对本轨迹地面 {rep['penetration_rel']:.4f} m")
        print("  接触占比：" + "  ".join(f"{k.split('_')[0]} {v:.2%}" for k, v in rep["contact_ratio"].items()))
        print(f"  接触期滑移 m/s：中位 {rep['slip_all'].get('median', float('nan')):.4f}，"
              f"p95 {rep['slip_all'].get('p95', float('nan')):.4f}，"
              f"最大 {rep['slip_all'].get('max', float('nan')):.4f}（{rep['slip_all'].get('n', 0)} 帧对）")
        print(f"  腾空占比 {rep['flight_ratio']:.2%}，腾空段 {len(rep['flight_runs'])} 段"
              + (f"，最长 {max(rep['flight_runs'])} 帧" if rep["flight_runs"] else ""))

        if args.print_frames:
            n = min(args.print_frames, clip.n_frames)
            print("  前 %d 帧：" % n)
            for t in range(n):
                print(f"    t={t:4d} 脚底 {rep['per_frame']['sole_min'][t]:+.4f} m "
                      f"L滑移 {rep['per_frame']['slip']['left_ankle_roll_link'][t]:+.4f} "
                      f"R滑移 {rep['per_frame']['slip']['right_ankle_roll_link'][t]:+.4f}")

    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
        print(f"结果 -> {args.json}")

    if args.check_limits and not args.motion:
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
