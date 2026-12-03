# POSTMORTEM：步态质检三条规则的误报修复（2026-12-03）

## 1. 事件摘要

在研究 NVIDIA SONIC 使用的 BONES-SEED 数据集时，把真实动捕 BVH 灌入
`verticals/gait_unit` 质检引擎，三条规则在高品质干净数据上产生大量报警：

| 规则 | 现象（LAFAN1 aiming1_subject1，14367 帧 × 96 关节） |
|---|---|
| `mad_jump` | 18 个通道 / 45,786 帧×关节被标；指尖通道 `max_z = 22552` |
| `joint_limit` | Hips 报 `max = 261.9°`，1,968 帧超限 |
| 四元数翻转 | 朴素 `dot<0` 报 230 次 |

结论：**全部是规则实现/契约问题，不是数据物理瑕疵**。BONES-SEED 全量数据
因 Gated 权限未到位，本次以同源的干净动捕 LAFAN1（77 段、已校准）作为
真实基线；SEED 侧复现命令见 `tools/seed_qc_probe.py`。

## 2. 根因

### 2.1 `mad_jump`：MAD 分母塌缩

`z = |x−median| / (1.4826·MAD)` 只挡了 `MAD == 0`。手指等关节长期停在
同一角度（近常值/双峰分布），MAD 小到 `4e-5`，z 冲到 `1e4~1e7`，
静止姿态被当成跳变。

**关键决策：下限用作「可信度闸门」而不是把 MAD 夹到下限。**

若按 `mad_eff = max(mad, 1e-3·span)` 夹值，数学上无法抑制误报：

```
max|x − median| ≥ span/2
⇒ z_max ≥ (span/2) / (1.4826 · 1e-3 · span) ≈ 337 ≫ k
```

也就是说任何非常值通道都会至少在极值帧报警，夹值只是把 `max_z` 从 2 万
降到几百，报警帧数不变。因此实现改为：`MAD / span < 1e-3` 时整条通道跳过，
把"尺度不可信"的通道交给 `rule_constant_channel` 与后续模态感知规则，
遵循"不确定就不做统计推断"的原则。

### 2.2 `joint_limit`：四元数双覆盖 + 根关节语义

1. `quat_angle = 2·acos(w)` 对 `q ≡ -q` 不成立。转身使 w<0 时，
   真实的 98° 被算成 262°（补角）。改为 `2·acos(|w|)`，与
   `scipy Rotation.magnitude` 一致，范围 `[0, π]`。
2. 根关节的"局部旋转"其实是**全身朝向**，转身 180° 完全合法。
   规则默认按 `parents < 0` 识别根并豁免（`exempt_root=True`）。
3. 新增可选 `rest_rotations`（(J,4) wxyz）：SOMA 的 BVH 是
   `absolute_pose=True`，T-pose 朝向已烘进通道，必须先做
   `q_rel = q_rest⁻¹ ⊗ q_t`，否则静止姿态本身就被算成偏转。

### 2.3 四元数翻转：单点积不是判据

朴素 `dot(q_t, q_{t-1}) < 0` 会把欧拉角 ±180° 回绕（179°→-179°，
真实角差约 2°）误判为翻转。正确判据是"点积接近 -1 **且** 测地线角
`2·acos(|dot|)` 接近 0"——即同一个姿态的两种符号表示（q≡-q），
这类事件是表示层等价、无害的。本次未新增独立规则，而是在
`tools/seed_qc_probe.py` 中固化双口径对照，作为后续接入前的验证工具。

## 3. 修复清单

| 文件 | 变更 |
|---|---|
| `verticals/gait_unit/ir.py` | `quat_angle` 改为 `2·acos(|w|)`；新增 `quat_conj` |
| `verticals/gait_unit/qc_rules/channel_rules.py` | `rule_mad_jump` 新增 `mad_floor_rel=1e-3` 可信度闸门 |
| `verticals/gait_unit/qc_rules/skeleton_rules.py` | `rule_joint_rotation_limit` 新增 `exempt_root`、`rest_rotations` |
| `verticals/gait_unit/benchmark.py` | `_angle_motion_clip` 同步 `|w|` 口径 |
| `tests/test_gait_unit_skeleton_rules.py` | 原有 200° 注入调整为 160°（见下）；新增 3 条断言 |
| `tests/test_gait_unit_mocap.py` | 新增 2 条 `mad_jump` 断言 |
| `tools/seed_bvh_probe.py`、`tools/seed_qc_probe.py` | BONES-SEED 样本下载与规则诊断工具 |

原有测试 `test_joint_rotation_limit_finds_injected_overrotation` 用
"17° + 200° = 217°" 构造超限。按修正后的语义，217° 与 143° 是同一旋转，
本来就不该报超限——该用例实际固化了缺陷行为。为保证"注入的超限仍能被
检出"，把注入量改为 160°（17°+160°=177°，归一后仍 >170°），断言逻辑不变；
同时新增双覆盖测试证明 200° 不再误报。

## 4. 验证

- 新增测试（5 条）：
  - `test_rule_mad_jump_skips_mad_collapse_channels`
  - `test_rule_mad_jump_still_finds_real_spike_on_normal_channel`
  - `test_joint_rotation_limit_ignores_quaternion_double_cover`
  - `test_joint_rotation_limit_exempts_root`
  - `test_joint_rotation_limit_normalizes_soma_rest_pose`
- 全量测试：**488 条全部通过**（修复前 483 条，新增 5 条）。
- LAFAN1 实测前后（aiming1_subject1）：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| mad_jump k=6 报警 | 45,786 帧×关节（33.2/千） | 26,256（19.04/千） |
| 指尖 max_z | 22,552 | 12.77 |
| joint_limit 超限 | 1,968 帧 | **0 帧**（根豁免） |
| 朴素 dot<0 / 真翻转 | 230 / 147 | 230 / 147（仅诊断） |

## 5. 残余风险与后续

1. **双峰通道仍有残余误报**：`MAD/span ≈ 5e-3` 的手指通道（MAD 未被
   1e-3 闸门挡住）在 k=6 下仍会标出约 2 万帧×关节。根因是全局中位数/
   MAD 无法描述"两个保持姿态"，需要改为**差分/局部窗口**判据（或按
   模态分簇后再看离群）。这是下一步的独立改动。
2. **校准表需重跑**：`reports/gait/lafan1_calibration.json` 的
   `baseline_rate_per_1k` 仍由旧口径生成，规则变更后应重新校准，
   否则复核队列的"超出本底程度"排序会偏保守。
3. **SOMA rest 姿态来源**：`rest_rotations` 需要从
   `soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh` 的首帧提取；
   该文件在 Gated 仓库内，待权限到位后接入。
4. **G1 29DOF 限位**：BVH 是 77 关节 SOMA 骨架，G1 限位表契约是
   `dof_<urdf_joint>(rad)`（CSV 通道），两者不能直接套用。要检查
   SEED 的 G1 分支，需先解 `g1.tar.gz` 并写列名映射适配器。

## 6. 教训

- 稳健统计的"下限"有两种语义：**夹值**与**闸门**。夹值在
  `max|x−median| ≥ span/2` 的约束下必然失效，闸门才是正确形态。
- `q ≡ -q` 是四元数最容易踩的坑：任何角度类规则都必须先做符号归一，
  否则转身/跨 180° 的干净数据会系统性误报。
- 根关节不是普通关节：它的局部旋转承载全身朝向，任何"相对父系偏转"
  的规则都应默认豁免。
- 测试断言可能固化缺陷行为（217° 用例）；修复时要区分"断言逻辑"与
  "测试数据"，只调整后者并补充反例测试，避免为了绿灯保留 bug。
- 外部数据集（Gated）不可得时，用同源、已校准的公开数据做引擎基线，
  并明确标注数字的适用范围，比编造"目标数据集结论"更可靠。
