# LeRobot 数据质量治理流水线

![CI](https://github.com/15389065619/lerobot-data-quality/actions/workflows/ci.yml/badge.svg?branch=main)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![tests](https://img.shields.io/badge/tests-584%20passed-brightgreen)
![Docker](https://img.shields.io/badge/docker-available-informational)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

面向机器人模仿学习的数据治理引擎。它不训练模型，回答三个问题：这份数据能不能训、怎么修、修完值多少。

输入本地 LeRobot 数据集（v3.0 / v2.1 布局：parquet + mp4，可选点云），输出清洗后的数据集、逐 episode 报告与可复核队列。源数据严格只读，仓库不含训练代码。

## 量化结果（光捕第二产线）

> 在 77 个 LAFAN1 动作文件上做 385 次缺陷注入：时间戳类规则召回 95–100%、漂移 90%、精确率 0.989–1.000；
> 同时在 49 个真实数据集上验证报警密度梯度，并用跨源对照量化了 LAFAN1 校准带的适用边界。
> 以下数字为 2026-12-06 按现行规则（滑动窗口 mad_jump）重跑的结果。

注入召回与精确率（LAFAN1，77 文件 × 5 trials = 385）

| MAD k | precision | 误报数 | frame_drop | duplicate_stamp | joint_limit | drift |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 0.989 | 8 | 95% (73/77) | 100% (107/107) | 50% (50/101) | 90% (90/100) |
| 8 | 0.999 | 1 | 95% (73/77) | 100% (107/107) | 44% (44/101) | 90% (90/100) |
| 10 | 1.000 | 0 | 95% (73/77) | 100% (107/107) | 41% (41/101) | 90% (90/100) |
| 12 | 1.000 | 0 | 95% (73/77) | 100% (107/107) | 37% (37/101) | 90% (90/100) |

跨数据集对照（厂商重定向数据 vs LAFAN1 基线带，报警率单位：每千帧×通道）

| 数据集 | 类别 | k=6 | k=8 | k=10 | k=12 | LAFAN1 同类（k=6） | 判定 |
|---|---|---:|---:|---:|---:|---:|---|
| chingmu_subset（光捕） | dance | 0.00 | 0.00 | 0.00 | 0.00 | 4.37 | 4/4 低于带 |
| classical_dance（光捕） | dance | 0.06 | 0.04 | 0.03 | 0.02 | 4.37 | 4/4 低于带 |
| chingmu_subset（光捕） | jumps | 0.45 | 0.23 | 0.14 | 0.08 | 2.75 | 4/4 低于带 |

> 时间戳类规则接近满分且不随 k 波动；`joint_limit` 为 37–50%，是已主动声明的短板，其中四成到一半是自动命中（注入关节在干净底片上本来就有 mad_jump 报警），注入导致的检出约 23/101。
> drift 的 10 例漏检都注入在 End Site（长度为 0 的骨段）上，普通关节上的 66 例全部检出。
> 误报全部出现在丢帧注入的接缝处：丢帧造成的角度突变被 mad_jump 报出，但丢帧真值是片段级的，匹配不上。
> 厂商重定向数据的报警率在所有类别上都远低于 LAFAN1 同类带，LAFAN1 校准带不能直接迁移，需要按采集源重标。
> 三套「误报/召回」口径不可混用（注入基准的 precision 不等于干净数据零报警），
> 完整口径说明与 49 个真实数据集的命中分布见 [reports/质检指标总表.md](reports/质检指标总表.md)。

## 核心能力

- 核心引擎：自适应阈值（median ± k·MAD）与四档处置 keep / repair / review / drop，能用修复解决的不删；`--streaming` 按 parquet 分片扫描、点云按 batch 流式处理，逐帧表不驻留内存；并发结论与串行逐位一致，`--incremental` 复用已算结论；`precheck()` 可接 CI
- 可扩展：`adapters/`（ROS Bag / FZMotion / MotionDecode）与 `verticals/gait_unit/`（光捕第二产线）同主线零依赖；适配器只把异构数据读成帧表，缺陷统一交下游规则裁决
- 闭环评估：Kaggle 上训 SmolVLA 做 A/B 对照，最小修复臂优于完整清洗臂（同 epoch −0.021，t=−5.45），多 seed 复验 −0.0199 ± 0.0023；窗口级 DiD（−0.046，t=−3.76）说明被 drop 的窗口仍携带可学习信号，处置政策据此改为 repair-not-drop
- 规模权衡：结构错位（多段 take、视频窗口漂移、时间轴/索引不一致）在小数据集上默认 repair 以保住多样性；总帧数超过 `defaults.scale_policy` 阈值（默认 100 万帧）时改判 drop，因为重编码的算力开销与 PTS 偏移风险随规模放大

![架构动图](docs/architecture.gif)

## 快速开始

```bash
git clone https://github.com/15389065619/lerobot-data-quality && cd lerobot-data-quality
pip install -e .
python tools/make_demo_dataset.py                                  # 生成含 13 处注入异常的演示集
lerobot-data-quality --dataset_path demo_dataset --output_dir outputs
```

演示集 36 个 episode / 3008 帧，一次运行的结论：

```
正常 24 (66.7%)    异常 12    健康度: 严重（先修采集流程）
处置建议    : 保留 25 / 修复 2 / 复核 2 / 剔除 7
预计保留    : 29 个 episode, 2393 帧（丢弃 612 帧，裁帧 3 帧）
```

| 帧数分布（正常/异常分色） | 处置结果占比 |
|---|---|
| ![帧数分布](examples/plots/01_frame_count_distribution.png) | ![占比](examples/plots/02_valid_vs_invalid_pie.png) |

| 清洗前后对照（关节曲线） | 时间跳变诊断 |
|---|---|
| ![清洗前后](examples/plots/05_before_after_comparison.png) | ![跳变诊断](examples/plots/06_jump_diagnosis.png) |

产物写入 `outputs/`：

| 文件 | 内容 |
|---|---|
| `quality_report.json` | 逐 episode 帧号级证据、阈值快照、处置统计、归因与建议 |
| `review_queue.csv` | 复核队列，填 `reviewer_disposition`（并可留 `reviewer` / `reviewed_at` 审计痕迹）后用 `--overrides` 回灌 |
| `cleaned_dataset/` | 清洗后数据集：删除 + 修复、索引重映射、视频重建、stats 重算 |
| `plots/` | 帧数分布、处置占比、关节曲线、清洗前后对比、跳变诊断 |

[`examples/`](examples) 里存着一份样例产物。`python tools/demo.py --force` 跑完整链路（质检 → 清洗 → 版本快照 → 数据卡片），额外产出 `DATASET_CARD.md` 并做一次 dry-run 回滚演练。

Docker：

```bash
docker build -t lerobot-data-quality .
docker run --rm -v /path/to/dataset:/data:ro -v /path/to/outputs:/outputs \
  lerobot-data-quality --dataset_path /data --output_dir /outputs
```

## 处置与规则

每条 episode 按「证据强度 × 可修复性」落到四档之一：

| 处置 | 含义 | 演示集里的例子 |
|---|---|---|
| keep | 正常，或只记录不改数据 | timestamp 步长抖动 |
| repair | 修好后保留 | 首尾 NaN 裁帧、时间轴重建 |
| review | 机器判不了，交人工 | 过短的 episode、任务描述缺失 |
| drop | 硬损坏 | 中段 NaN/Inf、黑屏、空转、重复采样、视频截断 |

严重度与阈值可在 `config/default.yaml` 按 robot_type 覆盖；结构错位类的 repair / drop 另受 `scale_policy` 规模阈值控制。全部规则（episode 级 / 数据集级 / 点云）与判据见 [docs/ARCHITECTURE.md §7](docs/ARCHITECTURE.md)。

## 实测摘要

| 场景 | 结论 |
|---|---|
| demo_dataset（36 ep / 3008 帧） | 注入 13 处异常命中 12 处，0 误报；清洗后 29 ep / 2393 帧 |
| 真实数据集编号错位（behavior1k，14 GB / 200 ep） | 修复前 200/200 error、建议删光；自动对齐后保留 195 / 复核 5 / 剔除 0 |
| Kaggle A/B（SmolVLA） | 最小修复臂 A 显著优于完整清洗臂 B′：−0.021（t=−5.45），multi-seed −0.0199 ± 0.0023，DiD −0.046（t=−3.76），详见 [results.md](evaluation/kaggle_ab/results.md) |
| 光捕（gait_unit） | LAFAN1 77 段校准 + 385 次注入基准：时间戳类查全 95–100%、漂移 90%、joint_limit 37–50%（约一半为自动命中）；LAFAN1 校准带不能直接迁移到厂商重定向数据 |
| 成功标签审计（droid_100 / pusht） | droid_100：保留档 45/45 成功、复核档 36/54、剔除档 0/1；pusht 导出的 `next.success` 全为 False，判为标签退化，不计算成功率。见 [badcase_success_audit.md](reports/badcase_success_audit.md) |

点云、并发、容错续传、19 个数据集审计与已知边界见 [docs/EVAL.md](docs/EVAL.md)。清洗收益只报可复现的代理指标，不声称精度提升。

耗时数字可用 [benchmarks/bench_pointcloud.py](benchmarks/bench_pointcloud.py) 复跑（只读源数据集，清洗写临时目录）：

```bash
python benchmarks/bench_pointcloud.py --dataset data/gym_xarm_pointcloud --workers 8
```

## 分布式演进（为什么没上 Spark / Ray）

当前是单机 pandas + pyarrow，多进程只用在质检扫描。分片边界已经抽出并固定：

- [pipeline/shard.py](pipeline/shard.py) 定义 `ShardProcessor`（一批行进、一批结论出）与 `run_shards`：执行侧有两个 backend——主进程按 batch 流式读（内存有界）、进程池按 row group 并发。点云扫描的串行与并发共享同一份判据，语义由 [tests/test_shard.py](tests/test_shard.py) 固定；
- 换 Ray Data `map_batches` 或跨机进程池只需另写一个 driver，业务算子不动。

清洗写盘路径不走这条边界，但已按 parquet 分片并发：`hold-last-good` 只依赖同文件、同 episode 的上一好帧（原实现就是每文件重置状态），所以分片之间互相独立，结论与串行逐位一致；子进程只写 `.tmp`，原子替换统一由主进程完成（`tests/test_pointcloud.py::test_clean_workers_match_serial` 固定）。

不上 Spark 是量过之后的取舍：

| 观测 | 实测 | 结论 |
|---|---|---|
| 点云扫描（18374 帧 / 50 episode） | 单进程 178 s → 体素哈希后 70 s；8 进程 20 s（较优化前串行 8.9×），两种 backend 结论逐位一致 | 纯 CPU、无共享状态，属分片并行 + 单帧算法成本问题，不是 shuffle/join 问题 |
| 单帧成本构成 | 优化前 8.9 ms，其中邻域计数 7.8 ms（88%） | 瓶颈在单个算法函数，加机器之前先改算法：体素哈希把这一项压到 2.0 ms |
| 清洗重写（18374 帧，强制 100 帧走修复） | 串行 62.3 s → 6 进程 43.4 s（1.4×） | 读盘 + 写盘占主导，加速比受 IO 限制；结论仍与串行逐位一致 |
| 单数据集规模 | ≤128 万帧 / 14 GB | 元数据层（报告/复核/ledger）是结构化聚合，pyarrow 秒级；换引擎只能加速次要部分 |

另有两条工程理由：规则是自定义 numpy（邻域配对、去重），进 Spark 只能走 Python UDF，要付序列化往返且吃不到内置函数的向量化路径；跨帧规则与占位逻辑需要 `mapWithState` 一类的状态算子加 checkpoint，复杂度净增而收益为零。

以上数字由 [benchmarks/bench_pointcloud.py](benchmarks/bench_pointcloud.py) 产出，可随时复跑核对。

判据写死：并行度不够时优先加 backend（Ray / 跨机进程池），只有当跨数据集 join、聚合超过单机内存时才重新评估 Spark。

## 元数据检索（可选，DuckDB）

产物都是文件（`review_queue.csv` / `quality_report.json` / `ingest_ledger.jsonl` / 数据集 parquet），[pipeline/catalog.py](pipeline/catalog.py) 用 DuckDB 把它们原地注册成只读视图，跨运行检索不需要任何 ETL：

```bash
pip install -e .[catalog]
lerobot-data-quality-catalog --outputs outputs --dataset data/gym_xarm_pointcloud --list
lerobot-data-quality-catalog --outputs outputs --sql \
  "select filename, count(*) from reviews where coalesce(reviewer_disposition,'') <> '' group by 1"
```

视图：`reviews` / `reports` / `ledger` / `frames`（`frames` 惰性扫 parquet，可只选需要的列做 join）。duckdb 是可选依赖，不装不影响主链路。

## 更多能力

| 能力 | 说明 |
|---|---|
| 3D 点云 | `[N, D]` 特征按 batch 流式质检 + 清洗：8 条几何/颜色/时序规则；邻域计数用体素哈希（`O(n²)` → `O(n·k)`，与全配对逐点一致），单帧成本 8.9 → 3.1 ms；位置度量按去重后取中位数、优先只用工作空间内点，重复点不会被误判成位移，整帧刚体漂移判 `pc_temporal_jump` → review 且不改数据；清洗按 parquet 分片并发、主进程原子替换；四档计数互斥（review 不计入保留），复核队列带 `reviewer`/`reviewed_at` 审计列；episode 跨分片时显式告警；9 类缺陷注入固化为 [tests/test_injection.py](tests/test_injection.py) |
| 数据源适配 | `adapters/`：ROS Bag（`.bag` / rosbag2 / `.mcap`，`pip install lerobot-data-quality[rosbag]`）、FZMotion 动捕 CSV、MotionDecode G1 轨迹 CSV；C3D → marker 长表（`verticals.gait_unit.c3d_to_csv`，`pip install lerobot-data-quality[c3d]`） |
| 光捕第二产线 | `verticals/gait_unit/`：两级 IR、三层 Tier 规则，LAFAN1 全库校准；`lerobot-data-quality-bvh` 可直接扫描 BVH 目录出质检报告 |
| Web Dashboard | `python ui/dashboard_server.py --dataset_path ... --output_dir ... --open`，按档位过滤、多维曲线、视频拖动预览 |
| 训练前预检 | `precheck(path, strict=True)` 只读拦截，有 drop 级 episode 抛 `DirtyDatasetError` |
| 版本管理 | `python -m pipeline.versions commit / restore / log / diff`，内容寻址快照，回滚默认 dry-run |
| 修复策略学习 | `python -m pipeline.tuning` 按人工复核率给出 YAML patch，人工评审后才合并 |
| 回流接入 | `python -m pipeline.ingest --inbox ./inbox --work ./ingest_work`：一批一目录，内容指纹幂等，accepted / needs_review / rejected / failed 状态机，坏批不阻断 |
| 数据飞轮 | 批次可带 `flywheel.json`（轮次 / 策略版本 / 采集模式 / 被纠正对象），每轮产出 `flywheel_report.json`，卡片与版本快照可绑定轮次 |
| 元数据 SQL 检索 | `lerobot-data-quality-catalog`：DuckDB 只读视图（`pip install lerobot-data-quality[catalog]`），跨运行 join 复核队列 / 报告 / ledger / 帧表，零 ETL |
| MuJoCo 复核 | `tools/mujoco_check_urdf.py`：URDF 编译后核对 29 关节限位与 `config/g1_29dof_limits.json` 是否一致，再按 URDF 运动学回放 MotionDecode 轨迹，给出脚底高度、穿透、接触占比、接触期滑移与腾空占比（`pip install lerobot-data-quality[mujoco]`） |

## 常用命令

`python main.py …` 与 `lerobot-data-quality …` 等价，`--help` 看全量参数。未上传 PyPI，用 `pip install -e .` 从源码安装。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dataset_path` / `--output_dir` | 必填 / `outputs` | 数据集根目录 / 输出根目录 |
| `--config` | 内置默认 | 策略 YAML/JSON（按 robot_type 覆盖，含 `scale_policy`） |
| `--overrides` | 无 | 人工复核结果 CSV 回灌 |
| `--on-review` | `keep` | 未复核的 warning 如何处置（keep / drop） |
| `--workers` | 1 | 并发进程数（episode 质检、点云扫描与点云清洗；清洗的落盘仍由主进程原子替换） |
| `--streaming` | 关 | 流式分片扫描，自动跳过清洗；缺 `tasks` 列的数据集会误报 `missing_task`（预检同），结论以全量模式为准 |
| `--incremental` / `--force` | 关 | 增量复用 / 忽略缓存强制重跑 |
| `--skip-clean` / `--skip-plots` / `--skip-pointcloud` | 关 | 跳过对应阶段 |

### 回流接入（批量）

收件箱下每个子目录算一个采集批次（必须是完整 LeRobot 数据集，源目录只读）：

```bash
python -m pipeline.ingest --inbox ./inbox --work ./ingest_work            # 处理新批
python -m pipeline.ingest --inbox ./inbox --work ./ingest_work --status   # 只看汇总
python -m pipeline.ingest --inbox ./inbox --work ./ingest_work --retry-failed
```

每批跑一次只读质检（默认跳过清洗与出图），按 `accepted / needs_review / rejected / failed` 写队列指针，`ingest_ledger.jsonl` 为 append-only 记录。批次指纹保证重复投递不重跑；坏批不阻断后续批，有失败批时退出码 6。accepted 只产清单与报告，不物理合并数据——合并交给官方 `lerobot-edit-dataset`。

想记录「这批数据属于哪一轮、喂给哪版策略」时，加 `--round r1 --policy-version v3 --collection-mode teleop`，或在批次根目录放 `flywheel.json`（批内优先）。每轮结束会写 `flywheel_report.json`，包含本轮构成、被纠正清单与相对上一轮的增量；详情与 5 分钟演示、Linux 定时部署见 [docs/FLYWHEEL.md](docs/FLYWHEEL.md)。

### BVH 光捕数据集质检

递归扫描目录下所有 `*.bvh`，解析骨骼层级与逐帧运动，跑骨架/空间规则并输出 JSON：

```bash
lerobot-data-quality-bvh \
  --source data/external/lafan1_resolved/extracted/bvh \
  --out reports/gait/lafan1_bvh_report.json \
  --scale 0.01                                  # LAFAN1 源单位是厘米
```

- 骨架规则：时间戳缺口/重复、关节旋转超限、骨长漂移
- 空间规则：脚底打滑、腾空；传 `--ground-z` 才跑穿地，不传不造假警报
- 足端关节缺省自动识别（排除 toe 与 End Site，必须恰好两个），识别不稳时跳过空间规则并留痕；可用 `--feet LeftFoot,RightFoot` 指定
- `--up-axis y|z` 声明垂直轴，`--max-files N` 先跑子集
- 退出码：`0` 干净、`6` 有 findings/结构错误/解析失败、`2` 目录或参数错误；`--allow-findings` 只让解析错误报红
- 真实干净数据自身会有基线 findings（步态拐点、摆动期），报告只留证据，处置交给 policy/人

### C3D（原始 marker）数据质检

光捕第二产线的「真脏数据」入口。C3D 转成 marker 长表后直接走现有质检链路：

```bash
pip install -e ".[c3d]"
python -m verticals.gait_unit.c3d_to_csv \
  --source data/external/<c3d目录> --out data/external/<c3d目录>_csv
python -m verticals.gait_unit.report \
  --source data/external/<c3d目录>_csv --out reports/gait/marker_report.json
```

- 转换只做格式搬运：C3D 未标记点（residual = −1）保留为 NaN、不插值——遮挡本身就是要查的缺陷，补点等于质检前先把脏洗掉
- 输出 `timestamp,marker_id,x,y,z` 长表，marker 按 id 排序成 `marker_000…`；因此空间规则跳过（无足端语义），点级规则（`marker_dropout` / `marker_jump`）生效
- 转换时打印每文件缺失率：低于 1% 通常说明被 gap-fill 过，不满足「原始脏数据」；临床数据单 marker 缺失率常见 5–20%
- 数据不进仓库：`data/` 已在 `.gitignore`，公开临床集多带许可限制

公开数据源（按「自带缺陷」排序）：

| 数据集 | 内容 | 获取 |
|---|---|---|
| SCAI-SCI Gait（PhysioNet） | 300 个 C3D，20 marker，脊髓损伤患者步行 | 免费，需 PhysioNet 账号 + CITI 培训 |
| BioCV（Bath） | marker 轨迹 + 官方缺失记录 `markerNotes.tar` | 填申请即得 |
| 髋关节置换 137 例（Scientific Data） | 术后患者日常动作 C3D | 论文通常附 figshare 直链 |
| c3d.org 样例 | 450 帧 × 26 marker，自带 1.93% 遮挡 | 直接下载，用于烟测 |

> 在 11 个 c3d.org 样例上冒烟：3 条 clip 报出 `marker_dropout` 12 处、`marker_jump` 45 处。
> 该路径同时暴露并修复了 `rule_marker_jump` 在带 NaN 输入下的掩码长度错误（合成数据无遮挡时不可见）。

开发与测试：

```bash
pip install -e .[dev]
python -m pytest tests      # 584 passed, 1 skipped
```

CI 在 Python 3.10 / 3.11 / 3.12 上跑全量测试，分支覆盖率门槛 64%。

## 文档导航

| 文档 | 内容 |
|---|---|
| [docs/START_HERE.md](docs/START_HERE.md) | **入门唯一必读**：五个概念、一次运行的八步、四档处置、三个关键产物 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架构设计、权衡、编号对齐案例；§7 附全部规则与 Schema 契约 |
| [docs/EVAL.md](docs/EVAL.md) | 全量实测记录、故障注入表、已知边界 |
| [docs/FLYWHEEL.md](docs/FLYWHEEL.md) | 飞轮元数据、5 分钟演示脚本、Linux 定时部署 |
| [docs/COMPARISON.md](docs/COMPARISON.md) | 与同生态质检工具的逐项对照与选型建议 |
| [docs/POSTMORTEM.md](docs/POSTMORTEM.md) | 四次判定错误复盘（现象 → 证伪 → 修复 → 防回归） |
| [docs/RUN_OMX_SENTRY_1.md](docs/RUN_OMX_SENTRY_1.md) | 真实数据集 omx_sentry_1 从导入到验收的完整现场 |

## 技术栈与数据格式

pandas + pyarrow（直接操作 Arrow 表，保住 `fixed_size_list` / `Array2D` schema）、ffprobe/ffmpeg、matplotlib、pytest、GitHub Actions。不强依赖 `lerobot` 包：纯删除场景优先走官方 `lerobot-edit-dataset`，存在修复项时走内置实现。

```
dataset/
├── data/chunk-000/file-000.parquet          # 多 episode 合并存储
├── meta/info.json, stats.json, tasks.parquet
├── meta/episodes/chunk-000/file-000.parquet # length、tasks、视频 chunk/file/from/to_timestamp
└── videos/<camera>/chunk-000/file-000.mp4   # 多 episode 拼接，按时间窗切分
```

兼容 v2.1 布局（episode-per-file、`episodes.jsonl`、`tasks.jsonl`）。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)。
