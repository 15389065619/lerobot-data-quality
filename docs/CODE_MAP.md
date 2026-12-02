# 源码导航图（CODE MAP）

> 用途：**不读全量代码，只认主干**。项目共 32,284 行 Python（171 个文件，非空行），但一次运行只经过 8 个模块。
> 建议每次迷路时先看本文，再决定要不要进某个文件。
> 配套实操记录：[RUN_OMX_SENTRY_1.md](RUN_OMX_SENTRY_1.md)；执行主线详解：[SOURCE_WALKTHROUGH.md](SOURCE_WALKTHROUGH.md)（原 PIPELINE_WALKTHROUGH 已并入）

---

## 1. 一次运行的数据流

```
命令行参数
   │
   ▼
main.py                 ← 编排 8 个阶段，落盘 intermediate/
   │
   ├─ pipeline/config.py        合并配置（默认 < 文件 < 机器人覆盖 < CLI）
   ├─ pipeline/loader.py        磁盘 → LeRobotDatasetView（三张内存表）
   ├─ pipeline/schema.py        字段声明审计
   ├─ pipeline/validator/       23 条规则（19 episode + 4 dataset）→ ValidationResult（纯事实）
   ├─ pipeline/policy.py        事实 → Decision（keep/repair/review/drop）
   ├─ pipeline/reporter.py      → quality_report.json + 终端报告
   ├─ pipeline/cleaner/         按 Decision 重写数据集
   └─ pipeline/visualizer.py    5 张诊断图
```

**关键设计：检测（validator）与决策（policy）分离。** 同一份检测结果换配置可重新出处置，不用重扫视频。

---

## 2. 主干模块速查

### 2.1 `main.py`（653 行）

| 项 | 内容 |
|---|---|
| 公开符号 | `build_parser()`、`setup_logging(verbose)`、`step(title, index, total)`、`save_intermediate(output_dir, name, payload)`、`main(argv)` |
| 作用 | CLI 入口；按顺序调用 8 个阶段；把每阶段结果写到 `<output_dir>/intermediate/` |
| 何时看 | 想加一个新阶段、想改参数、想知道某产物在哪一步生成 |
| 对应测试 | `test_precheck.py`、`test_incremental.py` |

### 2.2 `pipeline/config.py`（404 行）

| 项 | 内容 |
|---|---|
| 公开符号 | `load_config(path, robot_type, overrides, strict)`、`cfg_get(config, dotted, default)`、`severity_of(config, code)`、`snapshot(config)`、`validate_config(data)`、`read_config_file(path)`、`write_default_config(path)` |
| 作用 | 四层配置合并；`cfg_get` 用点号路径取值（如 `thresholds.state_jump.abs_floor`） |
| 何时看 | 改阈值、加机器人覆盖、排查"我的配置为什么没生效" |
| 对应测试 | `test_config.py` |

### 2.3 `pipeline/loader.py`（1,294 行，最大文件）

| 项 | 内容 |
|---|---|
| 公开符号 | `load_dataset(dataset_path, max_episodes=None)`、`LeRobotDatasetView`、`iter_frame_chunks(...)`、`heavy_feature_keys(features)`、`DatasetFormatError` |
| 作用 | **只读**：把 LeRobot v2.1/v3 目录翻译成内存表，不做任何判断 |
| 输出 | `info / stats / features / tasks / episodes / frames / video_index / fps / codebase_version` |
| 何时看 | 新数据格式读不进来、字段缺失、大文件内存问题（`iter_frame_chunks` 是流式分片入口） |
| 对应测试 | `test_loader_edge_cases.py`、`test_loader_meta_missing_columns.py`、`test_loader_order_guard.py`、`test_loader_max_episodes_types.py`、`test_streaming.py` |

> 提醒：这个文件大，但**日常不需要读**。只需要知道 `load_dataset()` 返回什么。

### 2.4 `pipeline/schema.py`（262 行）

| 项 | 内容 |
|---|---|
| 公开符号 | `audit_schema(...)` |
| 作用 | 检查 `info.json` 的 features 声明与 parquet 实际列是否一致 |
| 对应测试 | `test_schema_contract.py`、`test_feature_declaration.py`、`test_nonstandard_fields.py` |

### 2.5 `pipeline/validator/`（`rules.py` 959 行 + `__init__.py` 323 行 + `types.py`）

| 项 | 内容 |
|---|---|
| 公开符号 | `validate_dataset(dataset, config)`；`RULE_MAP`、`EpisodeResult`、`ValidationResult`（在 `validator/types.py`） |
| 规则函数（`rules.py`） | `check_state_jump`、`check_action_jump`、`check_timestamp`、`check_alignment`、`check_frame_mismatch`、`check_meta_consistency`、`check_task`、`check_blank_video`、`check_frame_count`、`check_static`、`check_joint_limits`、`check_duplicate`、`check_finite` |
| 作用 | 逐 episode 产出**事实**：命中哪条规则、第几帧、幅度多大 |
| 何时看 | 要加规则、改判据、排查"为什么这集被报异常" |
| 对应测试 | `test_validator.py`、`test_validator_frame_count_bounds.py`、`test_state_wrap.py`、`test_action_jump_paired_spikes.py`、`test_alignment.py`、`test_dual_take_ruler.py` |

### 2.6 `pipeline/policy.py`（639 行）

| 项 | 内容 |
|---|---|
| 公开符号 | `decide(validation, on_review="keep", overrides=None, dataset=None, scale_action=None)`、`Decision`、`write_review_queue(...)`、`read_overrides(path)`、`summarize(decisions)`、`systemic_decisions(...)` |
| 作用 | 分级处置阶梯 + 两道熔断 + 硬损坏拆分改判，把事实翻译成动作 |
| 关键常量 | `REPAIR_ACTIONS`、`HARD_DROP_CODES`、`SOFT_NEVER_DROP_CODES`、`SYSTEMIC_HIT_RATIO=0.95`、`MASS_DROP_RATIO=0.80`、`MASS_DROP_MIN_EPISODES=10`、`SPLIT_REJUDGE_HARD_CODES={"frame_count_abnormal"}`、`SPLIT_MAX_SEGMENTS=10`、`SPLIT_MAX_LENGTH_RATIO=5.0` |
| 拆分改判 | `frame_count_abnormal` 且 `direction=="too_many"`、且硬损坏码全在显式白名单内、且 `_split_plan` 可构造时，由 `_rejudge_split` 改判为 `repair="split"`；段数 >10、最长/最短段比 >5、或全部段都含局部缺陷证据时转整集 `review` |
| 何时看 | 想改处置策略、想知道某集为什么是 review 而不是 drop、想调拆分白名单与兜底 |
| 对应测试 | `test_policy_cleaner.py`、`test_precheck.py`、`test_repair_split_window.py`、`test_baseline_whitelist.py` |

### 2.7 `pipeline/reporter.py`（686 行）

| 项 | 内容 |
|---|---|
| 公开符号 | `build_report(...)`、`write_report(report, output_dir)`、`attach_cleaning_result(...)`、`attach_artifacts(...)`、`print_summary(report)`、`attribute_by_metadata(...)`、`dataset_fingerprint(dataset)` |
| 作用 | 汇总成 `quality_report.json`；生成终端表格与建议 |
| 何时看 | 报告缺字段、想加新的汇总指标、想改终端输出 |
| 对应测试 | `test_reporter_fingerprint.py`、`test_card.py`、`test_card_skipped_reasons.py` |

### 2.8 `pipeline/cleaner/`（`__init__.py` 210 行 + `manual.py` 793 行）

| 项 | 内容 |
|---|---|
| 公开符号 | `clean_dataset(dataset, dispositions, output_dir)` |
| 作用 | 按 Decision 重写数据集：删除 / trim / split / window / 时间轴重建 / 索引重建；无变更时 `noop-copy` |
| 拆分血缘 | 拆分计划里带 `review` 的段不写入产物、不占新编号，血缘（源集 / 段号 / 源帧区间 / 依据）进 `CleaningResult.review_segments`，落在 `meta/quality_cleaning_notes.json` |
| 何时看 | 产物结构不对、想改重写逻辑、想接入 `lerobot-edit-dataset` |
| 对应测试 | `test_cleaner_matrix.py`、`test_cleaner_stats.py`、`test_cleaner_concat_frames.py`、`test_cleaner_empty_episode.py`、`test_cleaner_timestamp_scope.py`、`test_cleaner_cross_file_ext.py`、`test_cleaner_cross_file_trim.py` |

### 2.9 辅助：`visualizer.py`（263）、`manifest.py`（245）、`precheck.py`（147）

| 模块 | 作用 | 何时看 |
|---|---|---|
| `visualizer.py` | `generate_plots(dataset, validation, output_dir)` → 5 张图 | 想加图 |
| `manifest.py` | `QualityManifest`、`config_digest`、`cleaning_signature` → 增量/断点续传 | 排查 `--incremental` 复用不对 |
| `precheck.py` | `precheck(dataset_path, strict=False)`、`DirtyDatasetError` → 训练闸门 | 接入训练脚本、CI |

---

## 3. 其余目录：默认不读

| 目录 | 行数 | 性质 |
|---|---|---|
| `evaluation/` | 4,923 | Kaggle 实验脚本、分析脚本，与主干完全解耦（含 B+ 等量对照） |
| `verticals/` | 2,096 | 第二产线（步态/动捕等），独立 |
| `tools/` | 2,118 | 造演示数据、模拟采集包、发布到 HF 等一次性工具；`v3_writer.py` 是造数公共写盘件 |
| `ui/` | 716 | Web 面板 |
| `adapters/` | 817 | 非 LeRobot 数据源（ROS bag、动捕 CSV、模拟采集包）→ 帧表 / v3 |
| `tests/` | 7,462 | **最好的说明书**，436 个用例；按需读 |

需要对应能力时再看，否则整目录跳过。

---

## 4. 想改一处东西，去哪找

| 目标 | 去哪里 | 还要同步改 |
|---|---|---|
| 调阈值 | `config.py` + YAML 配置 | `tests/test_config.py` |
| 加一条新规则 | `validator/rules.py` 加 `check_*` | `validator/types.py` 的 `RULE_MAP`（级别、tier、修复动作）+ 新测试 |
| 改处置策略（谁会 drop） | `policy.py` 的 `_decide_one` + 三个熔断常量 | `tests/test_policy_cleaner.py` |
| 报告加字段 | `reporter.py` 的 `build_report` | `test_reporter_fingerprint.py` |
| 改清洗行为 | `cleaner/manual.py` | `test_cleaner_matrix.py` |
| 加一张图 | `visualizer.py` | — |
| 接入训练前拦截 | 调 `precheck.precheck(path, strict=True)` | `test_precheck.py` |

---

## 5. 六个反直觉的设计点（理解这些就懂了 80%）

1. **加载器只读不判**：`loader.py` 不含任何"好坏"判断，所有判断在 `validator/`。
2. **检测与决策分离**：`02_validation_result.json`（事实）与 `03_dispositions.json`（决策）分开落盘。
3. **软规则永不自动删**：`SOFT_NEVER_DROP_CODES`（state_jump / state_wrap / timestamp_step_deviation）即使被配成 error 也只送复核。
4. **系统性熔断**：单规则命中 ≥95% → 降级复核，禁止批量剔除（"一条规则杀掉全部数据"通常是规则错）。
5. **删干净不动也要产出**：`noop-copy` 仍写出完整数据集，保证下游只有一个入口。
6. **硬损坏也有显式白名单改判**：只有 `frame_count_abnormal(too_many)` 且拆分计划可构造时才改判 `repair(split)`；其余硬损坏码照旧剔除，新增硬损坏码默认不放行。

---

## 6. 15 分钟重建理解的练习

**先预测，再验证**：

```powershell
# 预测：--on-review drop 会让那 7 集变成 drop 吗？
# 提示：state_jump 在 SOFT_NEVER_DROP_CODES 里
python main.py --dataset_path g:\Lerobot\data\external\omx_sentry_1 `
    --output_dir g:\Lerobot\artifacts\tutorial_omx\run_onreview `
    --on-review drop --skip-clean --skip-pointcloud --skip-plots
```

然后对比 `quality_report.json` 的 `summary.disposition`：

- 若 `drop` 仍为 0 → **熔断优先于 `--on-review`**；
- 若 `drop` 变为 7 → `--on-review` 优先。

再去 `policy.py` 里找对应分支，验证你的推断。**测出来的优先级比读十遍代码记得牢。**

---

## 7. 迷路时的固定动作

1. 想回答"某字段哪来的"→ 在 `reporter.py` 搜字段名，顺藤摸到 `validator`。
2. 想回答"为什么这集是这个处置"→ 看 `intermediate/03_dispositions.json` 的 `reasons` + `source`。
3. 想回答"这条规则怎么判的"→ `validator/rules.py` 搜 `check_*`，再搜同名测试。
4. 想确认自己没改坏 → 跑全量测试：

```powershell
python -m pytest tests -q
```
