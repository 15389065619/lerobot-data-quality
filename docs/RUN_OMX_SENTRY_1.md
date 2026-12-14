# 真实数据集端到端实操记录：omx_sentry_1

> 目的：用一份**真实下载的 LeRobot v3 数据集**完整走一遍「导入 → 质检 → 人工裁决 → 清洗 → 验证 → 训练闸门」，
> 留下可复现的命令、真实数字和判读依据。
> 环境：Windows + PowerShell 5，项目根目录 `G:\Lerobot`，无需 lerobot 库（流水线自身零重依赖）。

---

## 0. 数据集与结论摘要

| 项 | 值 |
|---|---|
| 数据集路径 | `data/external/omx_sentry_1` |
| 体积 | 35.8 MB |
| 规模 | 7 集 / 1007 帧 / 30 fps |
| 机器人 | `omx_follower`，6 维 state + 6 维 action |
| 相机 | `observation.images.top`、`observation.images.wrist`（480×640×3，各 1 个 mp4） |
| 集长 | 142 / 148 / 148 / 147 / 147 / 148 / 127 帧 |
| 任务描述 | `{0: ''}` —— **空字符串** |

**最终结论**：

- 结构层（账本、录像、索引）**零问题**；
- 内容层 **7/7 集全部告警**（`state_jump` / `action_jump` / `missing_task`）；
- 人工复核裁决 **全部 keep**，自动处置 **drop = 0**；
- 清洗产物 `noop-copy`，逐帧内容与源数据完全一致；
- 清洗产物再预检通过（退出码 0）。

结论：这份数据能训，但采集流程有问题。跳变是真实的快速运动；任务描述缺失需要在采集侧补，不是删数据能解决的。

---

## 1. 导入：一个路径就够了

项目没有注册表、没有数据集索引库。「导入数据集」= 提供一个含 `meta/info.json` 的目录：

```powershell
python main.py --dataset_path g:\Lerobot\data\external\omx_sentry_1 --output_dir <输出目录>
```

代码层面唯一入口是 `pipeline.loader.load_dataset(root)`，它把磁盘翻译成 `LeRobotDatasetView`：

| 内存对象 | 来源 | 作用 |
|---|---|---|
| `info` / `stats` / `features` / `fps` | `meta/info.json`、`meta/stats.json` | 说明书解析结果 |
| `tasks` | `meta/tasks.parquet` | 任务文本（本数据集为空） |
| `episodes`（7 行） | `meta/episodes/**/*.parquet` | **目录**：每集全局行号区间 + 视频时间窗 |
| `frames`（1007 行） | `data/**/*.parquet` | **明细**：逐帧 timestamp / state / action |
| `video_index` | `videos/**/*.mp4` | **录像索引**：哪路相机在哪个文件 |

### 1.1 三个必须看懂的字段

- `dataset_from_index` / `dataset_to_index`：v3 所有集共用一个 parquet，靠**全局行号**切分，区间为半开 `[from, to)`。
  - 设计取舍：文件数大幅减少，代价是**索引表错 = 整个数据集不可信**。这就是所有 `frame_mismatch` / `video_span_mismatch` 规则的来源。
- `videos/<camera>/from_timestamp` / `to_timestamp`：账本与录像的**唯一绑定**。第 0 集对应视频 0.000–4.733 s。
- `timestamp`：30 fps → 每帧 0.0333 s，`timestamp_step_deviation` 检查其稳定性。

### 1.2 首次观察（尚未构成结论）

- `tasks = {0: ''}` → 任务描述缺失；
- 集长仅 127–148 帧（≈4.2–4.9 s）→ 可能触发"过短"规则。

---

## 2. 质检

### 2.1 训练前预检（轻量结构校验）

```powershell
python -m pipeline.precheck --dataset_path g:\Lerobot\data\external\omx_sentry_1 `
    --json g:\Lerobot\artifacts\tutorial_omx\precheck.json
```

结果：**退出码 0**，7 集 / 1007 帧可用，7 集有告警（全部 `review`）。

### 2.2 完整质检（不含清洗）

```powershell
python main.py --dataset_path g:\Lerobot\data\external\omx_sentry_1 `
    --output_dir g:\Lerobot\artifacts\tutorial_omx\run_qa `
    --skip-clean --skip-pointcloud --skip-plots
```

耗时 **2.3 s**。

### 2.3 结果：结构性零问题，内容级全告警

| 层 | 规则 | 命中 |
|---|---|---|
| 结构 | `frame_mismatch` / `video_span_mismatch` / `video_missing` / `timestamp_*` / `meta_*` | **0** |
| 内容 | `state_jump` | **7/7 集** |
| 内容 | `action_jump` | **7/7 集** |
| 内容 | `missing_task` | **7/7 集** |
| 内容 | `frame_count_abnormal` | 1/7（ep6，127 帧，`too_few`） |
| 数据集级 | `stats_pollution` | 1 项（action 第 4 维） |

`summary` 关键字段：

```json
{
  "valid_episodes": 0,
  "invalid_episodes": 7,
  "valid_ratio": 0.0,
  "severity": {"error": 0, "warning": 7, "info": 0, "ok": 0},
  "disposition": {"keep": 0, "repair": 0, "review": 7, "drop": 0},
  "invalid_frames": 1007,
  "remaining_episodes": 7,
  "health_level": "severe",
  "has_video_probe": true
}
```

注意两件事：

1. **`valid_episodes = 0` 不代表删数据**——处置是 `review`（人工复核），`remaining_frames` 仍是 1007。
2. **`health_level = severe` 与 `drop = 0` 并存**：health 反映**告警密度**，disposition 反映**可用性**。两项必须分开看。

### 2.4 阈值不是拍脑袋：逐维自适应

`state_jump` 的解析阈值（`resolved_thresholds`）：

```
阈值_dim = max(绝对下限 1.0, 3 × 该维「非零变化量」的中位数)
```

| 维度 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| state 阈值 | 1.000 | 1.211 | 1.162 | 1.000 | 1.000 | 4.127 |
| state 非零变化中位数 | 0.0977 | 0.3419 | 0.2930 | 0.0977 | 0.1465 | 0.9768 |
| action 阈值 | 1.000 | 2.627 | 1.937 | 1.000 | 1.000 | 1.000 |

含义：不是"超过 1 度就算异常"，而是"比该关节平时的变化大 3 倍才算异常"。各关节动态范围差异大（本数据 state 跨 -63°~55°），固定阈值必然误杀或漏检。

### 2.5 ep0 原始证据

```json
{
  "state_jump":  {"jump_count": 20, "max_delta": 2.6862, "worst_frame": 32, "worst_dim": 2},
  "action_jump": {"jump_count": 22, "max_delta": 6.3288},
  "examples": [
    {"frame": 1,  "dim": 0, "delta": 1.221, "threshold": 1.000},
    {"frame": 55, "dim": 1, "delta": 1.221, "threshold": 1.211},
    {"frame": 56, "dim": 1, "delta": 1.807, "threshold": 1.211},
    {"frame": 58, "dim": 1, "delta": 1.612, "threshold": 1.211}
  ]
}
```

复核时**直接跳到这些帧号**，不需要从头看视频。

### 2.6 数据集级问题：stats 被卷绕脉冲污染

```json
{
  "code": "stats_pollution",
  "detail": {
    "dims": [4],
    "per_dim": [{"dim": 4, "spike_count": 4,
                 "recorded_std": 3.469851, "trimmed_std": 1.083541}],
    "hint": "成对脉冲（如 ±2π 卷绕的忠实 delta）抬高了该维 std；stats.json 未改动，是否剔除/unwrap 由下游决定"
  }
}
```

记录值 std 是剔除尖峰后的 **3.2 倍**。若训练侧直接按记录值归一化，该维会把正常动作压得过小、把卷绕帧放得过大。

**项目的处理是只报告不改**——改统计等于改数据语义，必须由人决定。

### 2.7 系统性提示（最重要的一条）

```
异常率 100% 偏高，属系统性问题：建议先修采集流程再清洗，
否则剩余数据不足以支撑训练。
```

触发机制：`SYSTEMIC_HIT_RATIO = 0.95`——单条规则命中占比 ≥95% 时视为「系统性疑似误判」，禁止批量剔除。

一条规则杀掉 100% 的数据，大概率是规则或采集流程的问题，不是数据的问题。

### 2.8 落盘产物：检测与决策分离

| 文件 | 内容 |
|---|---|
| `intermediate/01_dataset_summary.json` | 数据集规模、字段、fps |
| `intermediate/02_validation_result.json` | **纯事实**：命中规则、帧号、跳变幅度 |
| `intermediate/03_dispositions.json` | **处置结论**：keep/repair/review/drop |
| `quality_report.json` | 汇总报告（含阈值、频次、建议） |
| `review_queue.csv` | 人机接口 |

> 设计取舍：同一份 `02` 换配置重出 `03`，不必重扫视频。

---

## 3. 人工裁决与清洗

### 3.1 人机接口

`review_queue.csv` 每集一行，需要人工填写的只有两列：

- `reviewer_disposition`：`keep` / `repair` / `review` / `drop`
- `reviewer_note`：裁决依据

> `repair` 只在两类情况下生效：该集已有自动修复计划（trim/split/window），或病因可映射到明确的 `timestamps`/`index` 重建。硬损坏（中段 NaN、缺视频、读取失败等）填 `repair` 会被拒绝并保留原处置——避免只重建索引却把缺陷原样写进清洗产物。此类 episode 请选 `keep` 或 `drop`，或先离线修复后重跑。

本次填写的关键内容（`artifacts/tutorial_omx/review_decisions.csv`）：

| ep | 裁决 | 依据 |
|---|---|---|
| 0 | keep | 第 1/32/55 帧为快速摆臂非追踪丢失；缺任务描述需采集侧补 |
| 1–3 | keep | 跳变集中在抓取/放置动作段，属真实运动 |
| 4 | keep | 最大跳变 1.42/4.89 接近阈值，判定为正常抖动 |
| 5 | keep | 跳变集中在抓取动作段，属真实运动 |
| 6 | keep | 127 帧短于其他集 21 帧但动作完整；帧数规则为统计阈值不宜删 |

### 3.2 回灌与清洗

```powershell
python main.py --dataset_path g:\Lerobot\data\external\omx_sentry_1 `
    --output_dir g:\Lerobot\artifacts\tutorial_omx\run_fix `
    --overrides g:\Lerobot\artifacts\tutorial_omx\review_decisions.csv `
    --skip-pointcloud --no-cli
```

- 回灌结果：`disposition = {keep: 7}`，`overridden_by_human = 7`，`source = "override"`；
- 清洗方式：**`noop-copy`**（删除 0 / 修复 0 / 保留 7）；
- `meta/stats.json` 重算（9 个特征），`meta/info.json` 更新为 `total_episodes=7, total_frames=1007`；
- 生成 5 张可视化图；
- 总耗时 **6.0 s**。

`--no-cli` 表示使用项目内置清洗实现，不依赖 `lerobot-edit-dataset`。

### 3.3 处置阶梯（代码依据）

`pipeline/policy.py` 中的判定顺序：

| 步 | 条件 | 处置 |
|---|---|---|
| 1 | 坏帧仅落在首尾（NaN）且可裁 | `repair / trim` |
| 2 | 硬损坏 **且** severity=`error` | `drop` |
| 2' | 硬损坏但仅 warning（如帧数偏短） | **人工复核** |
| 3 | 纯结构损坏 | `repair / split / window / timestamps / index`（零丢弃） |
| 4 | severity=`info` | `keep` |
| 5 | 软规则（`state_jump`/`state_wrap`/`timestamp_step_deviation`） | `review`，**永不自动删** |
| 6 | 其余 warning | `review` |

三道熔断：

- `SOFT_NEVER_DROP_CODES`：软规则即使被配成 error 也不自动删；
- `SYSTEMIC_HIT_RATIO = 0.95`：单规则命中 ≥95% → 降级为复核；
- `MASS_DROP_RATIO = 0.80` + `MASS_DROP_MIN_EPISODES = 10`：整体删除比例过高 → 全部降级复核。

**ep6 未被直接删的原因**：`frame_count_abnormal` 属硬损坏码，但本次 severity 是 warning，命中第 2 步的 `severity == "error"` 守卫。代码注释写明理由：否则「`--frame_count min` 这类统计阈值会把合法短任务批量删掉」。

> 后续变更（2026-11-29）：`frame_count_abnormal(too_many)` 增加了**显式白名单改判**——若 meta 多段且段长与物理 `frame_index` 回退点逐段吻合，policy 改判为 `repair(split)`；段数 >10、最长/最短段比 >5、或全部段含局部缺陷证据时转整集 `review`。本次记录仍是当时的真实行为，未回改。

### 3.4 为什么"什么都没删也要产出副本"

`noop-copy` 仍然写出一份完整数据集，理由：

1. 下游只认一个入口，避免"有变化给新路径、没变化给原路径"的双分支；
2. `episode_index_map` 提供重编号映射（本次为恒等映射）；
3. `stats.json` 与 `info.json` 与产物保持一致。

**这是刻意的边界**：stats 重算后 `action.std[4]` 从 3.4699 → 3.4698，几乎不变——说明**重算 ≠ 修污染**，脉冲帧仍在，统计如实反映。

---

## 4. 验证

| 检查项 | 结果 |
|---|---|
| 集数 / 帧数 | 7 / 1007，与源一致 |
| 逐集帧数 | 完全一致 |
| 逐帧 `timestamp`、`observation.state`、`action` | **完全一致** |
| 视频文件 | `top` + `wrist` 两路 mp4 齐全 |
| 产物目录结构 | `.gitattributes` / `README.md` / `data` / `meta` / `videos` |
| 产物再预检 | 通过，退出码 0 |

`cleaning` 字段留痕：

```json
{
  "performed": false, "success": true, "method": "noop-copy",
  "removed_episode_indices": [], "removed_count": 0,
  "repaired_episode_indices": [], "kept_episodes": 7,
  "episode_index_map": {"0":0,"1":1,"2":2,"3":3,"4":4,"5":5,"6":6}
}
```

**反事实**：若将 ep6 标为 `drop`，产物应为 6 集 / 880 帧，`removed_episode_indices=[6]`，报告可追溯、可回滚。

---

## 5. 图表判读与训练闸门

### 5.1 五张图各回答一个问题

| 图 | 回答 |
|---|---|
| `plots/01_frame_count_distribution.png` | 各集长度分布，谁明显偏短 |
| `plots/02_valid_vs_invalid_pie.png` | 有效比例 |
| `plots/03_state_joint_curves.png` | 关节轨迹是否连续、有无断档 |
| `plots/04_action_scatter.png` | 动作分布有无离群点 |
| `plots/05_before_after_comparison.png` | 清洗前后规模对比 |

### 5.2 一个反直觉的观察

ep0 的 6 条关节曲线在图上**完全光滑、没有可见尖刺**，但规则报了 20 次 `state_jump`、最大 2.69°。

计算一下就明白：

```
纵轴跨度 = 55 - (-63) = 118°
2.69° / 118° ≈ 2.3%  → 在约 500 px 高的图里约 11 px
```

肉眼看图不能替代数值检查。图用于建立直觉，判据必须来自计算。

同一张图还证明：`shoulder_lift` 跨度 48°，`gripper` 几乎恒定在 48——各维动态范围差异大，这正是阈值必须逐维自适应的理由。

### 5.3 嵌进训练脚本（闸门）

```python
from pipeline.precheck import precheck, DirtyDatasetError

try:
    # 只读预检：strict=True 时，只要存在 drop 级（硬损坏）episode 就抛异常
    res = precheck("/data/lerobot_ds", strict=True)

    # 走到这里说明没有不可用数据；review 只提示，不阻断训练
    print(f"数据可用：{res.total_episodes} 集 / {res.total_frames} 帧，待复核 {res.review} 集")

except DirtyDatasetError as exc:
    # 主动抛 SystemExit：让失败"很响"，而不是在脏数据上悄悄跑完
    raise SystemExit(f"数据未通过预检，拒绝启动训练：{exc}")
```

要点：

- `strict=True` 只拦 `drop`（NaN、空白视频、文件缺失等硬损坏），**不拦 warning**；否则本数据（7/7 告警）将永远无法训练；
- 抛异常而非返回 `False`：返回值极易被 `if not ok: pass` 忽略；
- 内部为**流式两遍扫描**，不驻留整表，大内存数据集同样可用。

### 5.4 退出码语义

| 情况 | 退出码 | CI 含义 |
|---|---|---|
| 无 drop 级 | 0 | 放行 |
| 存在 drop 级（`--strict`） | 2 | 拦截 |

实测：清洗产物 `--strict` → `EXIT_CODE=0`。

---

## 6. 复盘：这次真实数据暴露了什么

| 现象 | 判读 | 依据 |
|---|---|---|
| 结构层 0 问题 | 账本/录像/索引对得上 | `reason_frequency` 结构类全 0 |
| 7/7 集跳变告警 | 快速摆臂被自适应阈值标记 | ep0 曲线光滑，跳变 1.2–2.7° |
| `missing_task` 全中 | 真实缺陷，需采集侧补任务文本 | `tasks = {0: ''}` |
| `stats_pollution` dim4 | ±2π 卷绕脉冲污染 std（3.47 vs 1.08） | 只报告不改，交下游决定 |
| 异常率 100% | 系统性问题，禁止批量剔除 | `SYSTEMIC_HIT_RATIO` 生效 |
| health=severe 但 keep=7 | 告警密度 ≠ 可用性 | 两套指标必须分开看 |

**核心结论**：能修就修、能切就切、拿不准就隔离，删除是穷尽前四条之后的选择，且每次删除必须留痕可复盘。

---

## 附录 A：完整命令清单

```powershell
# 0) 预检（轻量结构校验，可写 JSON）
python -m pipeline.precheck --dataset_path g:\Lerobot\data\external\omx_sentry_1 `
    --json g:\Lerobot\artifacts\tutorial_omx\precheck.json

# 1) 完整质检（不产出清洗结果）
python main.py --dataset_path g:\Lerobot\data\external\omx_sentry_1 `
    --output_dir g:\Lerobot\artifacts\tutorial_omx\run_qa `
    --skip-clean --skip-pointcloud --skip-plots

# 2) 回灌人工裁决 + 清洗 + 可视化（使用内置 cleaner）
python main.py --dataset_path g:\Lerobot\data\external\omx_sentry_1 `
    --output_dir g:\Lerobot\artifacts\tutorial_omx\run_fix `
    --overrides g:\Lerobot\artifacts\tutorial_omx\review_decisions.csv `
    --skip-pointcloud --no-cli

# 3) 产物预检（闸门）
python -m pipeline.precheck --dataset_path g:\Lerobot\artifacts\tutorial_omx\run_fix\cleaned_dataset --strict
```

## 附录 B：产物清单

```
artifacts/tutorial_omx/
├── precheck.json                 # 预检结论
├── review_decisions.csv          # 人工裁决（回灌用）
├── run_qa/                       # 阶段 2：只质检
│   ├── quality_report.json
│   ├── review_queue.csv
│   └── intermediate/
│       ├── 01_dataset_summary.json
│       ├── 02_validation_result.json
│       └── 03_dispositions.json
└── run_fix/                      # 阶段 3-4：回灌 + 清洗 + 可视化
    ├── quality_report.json
    ├── review_queue.csv
    ├── cleaned_dataset/          # LeRobot v3 产物（7 集 / 1007 帧）
    ├── plots/                    # 5 张诊断图
    └── intermediate/
```

## 附录 C：本次命中的规则码

| 规则码 | 级别 | 标签 | 命中 |
|---|---|---|---|
| `state_jump` | warning | state 相邻帧突跳 | 7/7 |
| `action_jump` | warning | action 相邻帧跳变异常 | 7/7 |
| `missing_task` | warning | 任务描述缺失或为空 | 7/7 |
| `frame_count_abnormal` | warning | episode 帧数超出分布区间 | 1/7 |
| `stats_pollution` | 数据集级 | action 归一化统计被尖峰脉冲污染 | 1 项 |
