#!/usr/bin/env python3
# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""B+ 等量对照实验出图（读 eval_bplus_results.json，320 窗 × 3 臂逐窗口 loss）。

五张图各自回答一个问题：
    fig1  配对散点     A 比 B+ 好多少？B+ 和 B′ 有差吗？（对角线下 = 前者更优）
    fig2  差值森林图   三个对比的效应量 + 95% CI，0 线是否穿过
    fig3  差值分布     A−B+ 整体左移 vs B+−B′ 居中于 0（直方 + ECDF）
    fig4  效应拆分     总效应里「重复体积」和「独有信息」各占多少
    fig5  按集聚合     15 个 eval 集各自的平均差，检查是否被少数集拉动

用法：python evaluation/kaggle_ab/make_bplus_figures.py
输出：artifacts/exports/kaggle_ab/figures_bplus/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "artifacts" / "exports" / "bplus_out" / "eval_bplus_results.json"
OUT = REPO / "artifacts" / "exports" / "kaggle_ab" / "figures_bplus"
OUT.mkdir(parents=True, exist_ok=True)

C_A, C_B, C_P = "#2f6f9f", "#c0504d", "#4e9a51"

res = json.loads(SRC.read_text(encoding="utf-8"))
L = res["losses"]
win = res["windows"]
a = np.asarray(L["A"], dtype=float)
b = np.asarray(L["B2"], dtype=float)
p = np.asarray(L["Bplus"], dtype=float)
n = len(a)

d_ab = a - b       # A − B′
d_ap = a - p       # A − B+
d_pb = p - b       # B+ − B′


def stats(d: np.ndarray) -> tuple[float, float, float, tuple[float, float]]:
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(20000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), se, float(d.mean() / se), (float(lo), float(hi))


rows = [
    ("A − B′", d_ab, C_A),
    ("A − B+", d_ap, C_A),
    ("B+ − B′", d_pb, C_P),
]
print(f"n={n} windows")
for name, d, _ in rows:
    m, se, t, ci = stats(d)
    print(f"{name:<8} diff {m:+.5f}  SE {se:.5f}  t {t:+.2f}  CI [{ci[0]:+.5f}, {ci[1]:+.5f}]")


# ---------------------------------------------------------------- fig1 配对散点
fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0), dpi=150)
for ax, (x, y, xl, yl, title, d) in zip(axes, [
    (b, a, "B+ loss", "A loss", "A vs B+（对角线下 = A 更优）", d_ap),
    (b, p, "B′ loss", "B+ loss", "B+ vs B′（点几乎压在对角线 = 无差异）", d_pb),
]):
    worse = d > 0
    ax.scatter(x[~worse], y[~worse], s=14, alpha=0.65, color=C_A, edgecolor="none",
               label=f"前者更优（{100 * (~worse).mean():.1f}%）")
    ax.scatter(x[worse], y[worse], s=14, alpha=0.55, color="#b0b0b0", edgecolor="none",
               label=f"前者更差（{100 * worse.mean():.1f}%）")
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lim, lim, ls="--", lw=1.1, color="#666666", zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(f"{title}\nmean diff = {d.mean():+.4f}", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.2)
fig.suptitle(f"B+ 等量对照：{n} 个冻结窗口逐窗口配对（horizon=50）", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig1_paired_scatter.png", bbox_inches="tight")
plt.close(fig)


# ----------------------------------------------------------------- fig2 森林图
fig, ax = plt.subplots(figsize=(7.8, 3.5), dpi=150)
ys = np.arange(len(rows))[::-1]
for y, (name, d, color) in zip(ys, rows):
    m, se, t, (lo, hi) = stats(d)
    ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", ms=8, capsize=4, lw=1.6,
                color=color, ecolor=color, zorder=3)
    ax.annotate(f"{m:+.4f}  (t={t:+.2f})", xy=(m, y), xytext=(10, -4),
                textcoords="offset points", fontsize=9, color=color)
ax.axvline(0, color="#999999", lw=1.2, zorder=1)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("配对差（负值 = 前者 loss 更低）")
ax.set_title("效应量：A−B+ 远离 0，B+−B′ 穿过 0\n误差棒 = 20000 次 bootstrap 95% CI", fontsize=10)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig2_diff_ci.png", bbox_inches="tight")
plt.close(fig)


# ------------------------------------------------------------- fig3 差值分布
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=150)

ax = axes[0]
bins = np.linspace(min(d_ap.min(), d_pb.min()), max(d_ap.max(), d_pb.max()), 41)
ax.hist(d_ap, bins=bins, alpha=0.60, color=C_A, label=f"A − B+（mean {d_ap.mean():+.4f}）")
ax.hist(d_pb, bins=bins, alpha=0.55, color=C_P, label=f"B+ − B′（mean {d_pb.mean():+.4f}）")
ax.axvline(0, color="#666666", lw=1.2)
ax.axvline(d_ap.mean(), color=C_A, ls="--", lw=1.3)
ax.axvline(d_pb.mean(), color=C_P, ls="--", lw=1.3)
ax.set_xlabel("逐窗口配对差")
ax.set_ylabel("窗口数")
ax.set_title("差值分布：A−B+ 整体左移，B+−B′ 居中\n"
             "注意重尾：最负 10 个窗口贡献了 A−B+ 总差的 52%", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

ax = axes[1]
for d, color, label in ((d_ap, C_A, "A − B+"), (d_pb, C_P, "B+ − B′")):
    xs = np.sort(d)
    ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=color, lw=1.8, label=label)
ax.axvline(0, color="#666666", lw=1.2, ls="--")
ax.axhline(0.5, color="#bbbbbb", lw=0.8, ls=":")
ax.set_xlabel("配对差")
ax.set_ylabel("累积比例")
ax.set_title("ECDF：越早到达 1.0 说明该差值的分布越负", fontsize=10)
ax.legend(fontsize=9)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "fig3_diff_dist.png", bbox_inches="tight")
plt.close(fig)


# ----------------------------------------------------------------- fig4 拆分
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=150,
                         gridspec_kw={"width_ratios": [1.05, 1.0]})

ax = axes[0]
total = d_ab.mean()
vol = d_pb.mean()          # 补体积带来的收益（B+ 相对 B′）
info = d_ap.mean()         # 补内容带来的收益（A 相对 B+）
ax.barh([0], [vol], color=C_P, label=f"重复样本体积 {vol:+.4f}（{100 * vol / total:.1f}%）")
ax.barh([0], [info], left=[vol], color=C_A,
        label=f"29 集独有信息 {info:+.4f}（{100 * info / total:.1f}%）")
ax.axvline(0, color="#666666", lw=1.1)
ax.set_yticks([])
ax.set_xlabel("对 A − B′ 总效应的贡献")
ax.set_title(f"总效应 A − B′ = {total:+.4f}", fontsize=10)
ax.legend(fontsize=8, loc="lower left")
ax.grid(axis="x", alpha=0.2)

ax = axes[1]
means = [a.mean(), b.mean(), p.mean()]
ses = [a.std(ddof=1) / np.sqrt(n), b.std(ddof=1) / np.sqrt(n), p.std(ddof=1) / np.sqrt(n)]
names = ["A\n157块/81,229帧", "B′\n106集/55,632帧", "B+\n157块/81,229帧"]
colors = [C_A, C_B, C_P]
bars = ax.bar(names, means, yerr=ses, capsize=5, color=colors, alpha=0.85, width=0.55)
for rect, m in zip(bars, means):
    ax.annotate(f"{m:.4f}", xy=(rect.get_x() + rect.get_width() / 2, m),
                xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
lo = min(means) - 0.02
ax.set_ylim(lo, max(means) + 0.02)
ax.set_ylabel("320 窗口平均 flow-matching loss")
ax.set_title("三臂均值：B+ 与 B′ 同高，A 更低", fontsize=10)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "fig4_effect_split.png", bbox_inches="tight")
plt.close(fig)


# ----------------------------------------------------------- fig5 按集聚合
eps = np.asarray([w["episode_index"] for w in win])
uniq = sorted(set(eps.tolist()))
per_ap = [d_ap[eps == e].mean() for e in uniq]
per_pb = [d_pb[eps == e].mean() for e in uniq]


def cluster_t(v: list[float]) -> float:
    """以 15 个 eval 集为独立单元（cluster-robust）：抵消同集窗口相关性。"""
    arr = np.asarray(v, dtype=float)
    se = arr.std(ddof=1) / np.sqrt(len(arr))
    return float(arr.mean() / se)


t_ap, t_pb = cluster_t(per_ap), cluster_t(per_pb)

fig, ax = plt.subplots(figsize=(10.4, 4.2), dpi=150)
x = np.arange(len(uniq))
w = 0.38
ax.bar(x - w / 2, per_ap, w, color=C_A, alpha=0.85, label="A − B+")
ax.bar(x + w / 2, per_pb, w, color=C_P, alpha=0.85, label="B+ − B′")
ax.axhline(0, color="#666666", lw=1.1)
ax.set_xticks(x)
ax.set_xticklabels([f"ep{e}" for e in uniq], fontsize=8, rotation=45)
ax.set_xlabel("eval 集编号（15 个冻结评测集，两臂训练集都不含）")
ax.set_ylabel("该集内窗口平均配对差")
ax.set_title(f"按集聚合（最保守口径：15 集当 15 个独立样本）\n"
             f"A−B+：{sum(1 for v in per_ap if v < 0)}/{len(uniq)} 个集为负，"
             f"集级 {np.mean(per_ap):+.4f}，t = {t_ap:+.2f}　|　"
             f"B+−B′：{sum(1 for v in per_pb if v < 0)}/{len(uniq)} 为负，"
             f"集级 {np.mean(per_pb):+.4f}，t = {t_pb:+.2f}", fontsize=10)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "fig5_per_episode.png", bbox_inches="tight")
plt.close(fig)

print("已输出 ->", OUT)
for f in sorted(OUT.glob("*.png")):
    print(f"  {f.name}  {f.stat().st_size / 1024:.0f} KB")


# --------------------------------------------------------- fig6 三臂损失箱线图
# 分布重尾（0.02 ~ 2.0），线性坐标会被长尾压扁，故并排放线性与 log10 两个视角。
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150)

data = [a, b, p]
names = ["A\n157块/81,229帧", "B′\n106集/55,632帧", "B+\n157块/81,229帧"]
colors = [C_A, C_B, C_P]
rng = np.random.default_rng(0)

for ax, scale in zip(axes, ("linear", "log")):
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#222222", lw=1.6),
                    whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"),
                    boxprops=dict(edgecolor="#555555"))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for i, (arr, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.uniform(-0.16, 0.16, size=len(arr))
        ax.scatter(i + jitter, arr, s=7, alpha=0.35, color=color, edgecolor="none", zorder=2)
        ax.scatter([i], [arr.mean()], marker="D", s=34, color="#111111", zorder=4,
                   label="均值" if i == 1 else None)
        ax.text(i, 0.015, f"均值 {arr.mean():.4f}\n中位 {np.median(arr):.4f}",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.5, linespacing=1.35)
    if scale == "log":
        ax.set_yscale("log")
        ax.set_ylabel("flow-matching loss（log10）")
        ax.set_title("log 坐标：看主体分布与长尾", fontsize=10)
    else:
        ax.set_ylabel("flow-matching loss")
        ax.set_title("线性坐标：长尾把箱体压扁", fontsize=10)
    ax.set_xticks(range(1, 4))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    if scale == "linear":
        ax.legend(fontsize=8, loc="upper left")

fig.suptitle(f"三臂逐窗口 loss 分布（n={n} 窗口；须线 = 1.5×IQR，离群点不画、以散点呈现）",
             fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig6_loss_box.png", bbox_inches="tight")
plt.close(fig)

print(f"  fig6_loss_box.png  {(OUT / 'fig6_loss_box.png').stat().st_size / 1024:.0f} KB")
