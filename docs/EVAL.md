# 实测记录

所有数字均来自本机真实运行（Windows 11 / Python 3.11 / 同一台机器）。

## 0. 环境与数据集指纹（复现基线）

| 项 | 值 |
|---|---|
| 代码版本 | `1933192`（本文全部数字都在该提交上测得） |
| Python | 3.11.7 |
| 依赖 | pandas 2.2.3 / pyarrow 26.0.0 / numpy 2.2.3 / matplotlib 3.11.2 |
| 平台 | Windows 11，纯 CPU（无 GPU） |
| 演示数据集 | `tools/make_demo_dataset.py` 生成，36 episode / 3008 帧 / 2 相机 / 13 处 episode 级注入异常；另将 `stats.json` 的 mean 改为 `mean×1.15+0.02`、std 改为 `std×1.3`，用于覆盖 `stats_stale` 重算路径 |
| 点云数据集 | HuggingFace `rishabhrj11/gym-xarm-pointcloud`，v3.0 / 50 episode / 18374 帧 / fps 50 / 4 相机 |

复现命令（仓库根目录执行；前两步会重建本文用到的数据集）：

```powershell
pip install -e .[dev]
python tools/make_demo_dataset.py                      # 注入缺陷的 demo_dataset
python main.py --dataset_path demo_dataset --output_dir outputs
python -m pytest tests -q --cov --cov-branch           # 覆盖率门槛见 pyproject

# 点云数据集（需联网，统一走 hf-mirror，下载到 data/gym_xarm_pointcloud）
$env:HF_ENDPOINT = 'https://hf-mirror.com'   # bash 用 export HF_ENDPOINT=...
$env:HF_HUB_DISABLE_XET = '1'                # 镜像不支持 Xet，走普通 HTTP
python -c "from huggingface_hub import snapshot_download; snapshot_download('rishabhrj11/gym-xarm-pointcloud', repo_type='dataset', local_dir='data/gym_xarm_pointcloud')"
python main.py --dataset_path data/gym_xarm_pointcloud --output_dir outputs_pc_full
```

## 1. demo_dataset（36 episode / 3008 帧 / 2 相机）

- 13 处 episode 级注入异常全部命中，**0 误报**（自适应阈值下正常轨迹不触发跳变告警）；另有 1 处 `stats_stale`（stats.json 被刻意改成过期值），由清洗阶段重算覆盖
- 处置（默认策略，复核未裁决）：保留 24 / 修复 2（边界裁帧、时间轴重建）/ 复核 3 / 剔除 7；把 ep7 判 drop 后才是 保留 24 / 修复 2 / 复核 2 / 剔除 8
- 修复验证：裁帧后 NaN 归零，重建的时间轴与 `frame_index/fps` 完全一致
- 清洗产物：默认策略 29 episode / 2393 帧，裁决 ep7 后 28 episode / 2335 帧（ep7 有 58 帧，2393 − 58 = 2335，与 §10 的口径同一份产物）；两种产物的 `length==rows`、视频窗口==行数、index 连续、stats 对齐都通过
  - 这一格原来写的是 2388，那来自仓库里一份**旧口径的 `outputs/cleaned_dataset`**（那一轮 ep11 的 5 帧被 auto-drop、ep7 留在复核，`removed = [3,9,11,13,17,19,27,31]`、`drop 8 / review 2`）。2026-11-13 用当前代码重跑 `python tools/demo.py --force` 复核：默认是 `keep 24 / repair 2 / review 3 / drop 7`、产物 29 ep / 2393 帧、`verification.ok=true`，与 README 的控制台快照逐位对上；2388 已经不是当前代码能复现出来的数。
- 复核回灌：override 后 ep7 剔除 / ep23 保留，报告标注「人工覆盖 2 条」
- 归因：bob 批次异常率 44.4% vs alice 27.8%，直接定位到人

## 2. 真实点云数据集 gym_xarm_pointcloud

数据集：HuggingFace `rishabhrj11/gym-xarm-pointcloud`（LeRobot v3.0 原生点云，50 episode / 18374 帧 / 4 相机 224×224 / 点云 512×6）。

```bash
python main.py --dataset_path data/gym_xarm_pointcloud --output_dir outputs_pc_full
```

- 全流程 **8 步跑通**；`observation.environment_state` 被识别为重型二维特征（512×6），流式读取不占主内存
- 数值质检：50/50 episode 正常；点云质检：18374/18374 帧正常（0 NaN / 0 离群 / 0 重复 / 0 越界 / 0 颜色异常）
- 点云自适应阈值实测：场景尺度 1.138 m，离群半径 0.0615 m（1-NN 中位数 0.0246 m × 2.5），工作空间 `[0.87,-0.21,0.43] ~ [1.89,0.78,0.97]`
- 修复链路走 `noop`（数据本身干净），产物为完整 `cleaned_dataset`（含 4 路视频）

### 2.1 真实数据故障注入（人工注入 8 类坏帧后重跑点云质检 + 清洗）

| 注入 | 命中规则 | 处置 |
|---|---|---|
| 1 点 NaN | `pc_non_finite` | repair |
| 25% 重复点 | `pc_duplicate` | repair |
| 60 点 @8 m | `pc_outliers` + `pc_out_of_bounds` | repair |
| 30 点 @100 m | `pc_out_of_bounds` | repair |
| 20 点负颜色 | `pc_color_invalid` | repair |
| 整体 +0.08 m | `pc_temporal_jump`（2 帧） | review |
| 只留 8 点 | `pc_empty_or_sparse` | drop → hold-last-good |
| 全部同一点 | `pc_degenerate` | drop → hold-last-good |

结果：8 条规则全部命中；`repair 5 / drop 2 / keep 1802`；移除 221 点、补回 221 点；清洗后**行数不变（1809）、每帧仍 512 点、全部有限、`ARROW:extension:name` 保留**，修复点最大坐标 1.8555 m < 工作空间上界 1.89 m。

### 2.2 behavior1k_task0042（14 GB，200 episode / 128 万帧 / 9 路相机）：编号空间错位导致的全量误判

这是把工具缺陷当成数据缺陷的典型案例，也是本轮最重要的修复。

数据集来自官方仓库，`meta/episodes` 用全局 episode ID（420010, 420020, …, 步长 10，51 处缺口），而 `data/*.parquet` 里是 0..199，**两侧交集为 0**。定位全部落空后，逐 episode 检查把每一条都判成「视频帧数不一致 + 任务缺失」：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| episode 判定 | 0 正常 / **200 error** | 195 正常 / 5 warning |
| `frame_mismatch` | 200（100%） | **0** |
| `missing_task` | 200（100%） | **0** |
| 处置建议 | 剔除 200 个 / **128 万帧** | 保留 195 / 复核 5 / 剔除 0 |
| 健康度 | 严重 | 轻微 |

判定数据本身没坏的三条独立证据（均 200/200 精确成立）：

1. `meta.length` == 数据实际行数（逐条相等，合计 1,279,960 帧）
2. 视频时间窗帧数 == 数据行数（9 路相机取 RGB 三路核对）
3. `dataset_from_index` == length 的累计和

修复后的匹配逻辑与结论：

- 加载层按顺序建立映射 `0→420010, 1→420020, …`，两重证据一致率均 **1.0**，映射被接受（`mode=remapped`）
- 本次真正命中的问题只有 **5 个 episode 的 `action_jump`**（转人工复核），以及一个**真实**的 `meta_index_inconsistent`（`index` 列每个 episode 从 0 重启，max=9431 而 rows=133255）
- 全量 200 episode 流式跑完约 7 分钟；加载阶段多花 1.3 s 做单列扫描（`episode_index` 一列，约 10 MB）

顺带修掉的两个度量缺陷：

| 问题 | 表现 | 修法 |
|---|---|---|
| `stats_stale` 用 `\|recorded_mean\|` 作分母 | 均值接近 0 的维度把微小漂移放大成 **913 倍** | 分母改用该维自身量级 `max(\|mean\|, std)` → 同数据变为 0.99 |
| 子集扫描比全量 stats | `--max_episodes 20` 必然偏差，被报成「stats 过期」 | 部分扫描时标记为不可比并写入 `skipped_checks`，只有全量运行才判定 |

### 2.3 本地 17 个数据集全量审计（v3.0 / v2.1 混合，共 4108 episode）

把仓库里全部数据集跑一遍，看的是规则在真实分布上是否还成立。

> 口径：`data/` 下原有 18 个数据集根目录，17 = 这 18 个减去 §2.4 单独交叉验证的 `chingmu_classical_dance`（18 ep）；合成 `demo_dataset`（36 ep）归 §1，不计入。4108 是这 17 个的**实测 episode 之和**，不是 info 声明求和——humanoid 声明 4885 实测 1418、gym_xarm_pc 声明 50 实测 5。用 `python tools/dataset_inventory.py` 可复算。加上 §2.5 两份外部集 = **19 个数据集 / 5855 episode**（4108 + 1693 + 54）。

| 数据集 | episode | 健康度 | 主要结论 |
|---|---:|---|---|
| behavior1k_task0042 (14 GB) | 200 | 轻微 | 编号错位自动对齐；195 keep / 5 info / 0 drop |
| libero_10_image (12.8 GB) | 379 | 轻微 | 378 keep；ep290 仅比自适应下限短 3.8% |
| humanoid_everyday_h1 (v2.1) | 1418 | 轻微 | info 声明 4885 ep / 1.66M 帧，实际 1418 ep / 452K 行 |
| kuavo4_hotel_services (v2.1) | 484 | 严重 | 两路腕部相机视频目录为空，前视仅 156/484 |
| gym_xarm_pc | 5 | 严重 | info 声明 50 ep / 18374 帧，实际 5 ep / 1809 行 |
| chingmu_subset (120 Hz) | 20 | 严重 | 6 个片段帧数超出 120 Hz 动捕的分布区间 |
| pusht | 206 | 中等 | 17 条 action_jump，超阈 1.06~1.28 倍 |
| w01_v3 / xarm_lift_medium / gym_xarm_pointcloud / aloha 系 | 1151 | 干净 | 无结构性脏数据 |

这一轮暴露的三处工具缺陷（已修，均有回归测试）：

| 缺陷 | 表现 | 修法 |
|---|---|---|
| `video_missing` 分支不可达 | `video_location()` 内部先做 `is_file()` 过滤，文件缺失永远走 `video_unlocatable` → 被记成「帧数不一致」。kuavo4 484/484 全部误标，会把人引去查帧率和编码 | 增加 `require_exists` 参数；缺文件单独成规则 `video_missing`（error），定位失败降 info |
| v2.1 套用 v3 的 index 契约 | humanoid（每集归零）被判 error 并置顶阻断；kuavo4（全局偏移）却因 index 被重排而放过——同一版本两种结论 | 契约按 `codebase_version` 选择；v2 只要求 episode 内连续不重复，起点不限 |
| info 计数与实物不符时静默 | gym_xarm_pc 丢了 45/50 个 episode，报告只说「正常 0 / 异常 5」 | Schema 增加 `total_episodes` 与 `total_frames` 两条对账断言 |
| `action_jump` 命中集中在阈值边缘 | 54 条命中里超阈中位数仅 1.10~1.63 倍，humanoid 14/14 等于 `abs_floor` | 按超阈倍数分级：<1.5 降 info，默认行为不再新增剔除 |

### 2.4 第二份光捕数据集（120 Hz 古典舞）：换一份分布做交叉验证

`chingmu_subset` 覆盖的几乎全是跳跃类高动态动作，为确认结论不是「对单一样本集过拟合」，从同一原始库另切一份**零重叠**子集：`1.14.6.Classical_Dance` 下全部 18 条片段（18 ep / 16,975 帧 / 36 维 / 120 Hz / 无视频），沿用同一份 `config/chingmu_manual.yaml` 跑完整流水线。

| 指标 | 结果 |
|---|---|
| episode 判定 | 16 正常 / 2 warning / 0 error |
| 命中规则 | `frame_count_abnormal` 1、`action_jump` 1 |
| 处置 | keep 16 / review 2 / drop 0；清洗 0 删 0 修，18 集、16,975 帧原样保留 |
| 跳过项 | `frame_mismatch`、`blank_video`（无视频特征）；点云（无二维点云特征） |

两条 warning 逐条核对后**都不是规则误报**：

- ep6（`DP_Five_Position_Brush`）599 帧，比手填下限 600 少 1 帧（4.99 s）。这是业务硬约束的正常命中，不是 bug；若 5 s 只是名义下限，把 `frame_count.min` 降到 500 即可滤掉这类边界噪声。
- ep11（`DP_Ground_Kick`）frame 1009 的 dim 8/9 同时跳 0.4685 / 0.3193（阈值 0.25，1.87×），但前序 Δ 是 0.12→0.19→0.24→0.28 的连续加速、之后停在高位平台，属于真实快速踢腿而非单帧尖峰，转人工复核（不剔除）是正确处置。放宽邻域判定会一并放过「加速后停住的持续型跳变」，故不改规则。

反向漏报检查：ep1 有 16 处超阈值跳变，全部是 dim 3–6 的四元数 `q ↔ -q` 整体取反，已被 sign-flip 规则正确忽略，未发现漏报。

### 2.5 外部公开数据集交叉验证（libero 1693 ep / dual-lidar-umi 54 ep）

§2.3 那 17 个数据集是我自己挑的（其中不少也来自公开渠道，但选哪些由我定），为了排除「规则只对我挑的样本成立」，从 Hugging Face 直连下载两份**我从没碰过的第三方全量集**（不 `--allow-patterns` 裁剪、不抽分片），跑同一套流水线。

| 数据集 | 版本 / fps / 机型 | 规模 | info 声明 vs 实测 | 判定 |
|---|---|---|---|---|
| `lerobot/libero` | v3.0 / 10 Hz / panda | 1693 ep / 273465 帧 / 1.94 GB / 457 文件 / 2 相机 / state 8 维 / action 7 维 / 40 任务 | **逐位一致**，编号对账 `mode=native`，schema 契约 0 违反 | 全量模式 keep 1692 / drop 1 / review 0（health minor），端到端 **1617 s**（8 workers，含清洗与复检） |
| `brandonyang/dual-lidar-umi-filtered` | v3.0 / 30 Hz / robot_type=null | 54 ep / 52067 帧 / 716 MB / 222 文件 / 2 相机 / state 12 维 / **无 action 列** / 1 任务 | **逐位一致**，`mode=native`，schema 契约 0 违反 | keep 54 / review 0 / drop 0（health clean，79 s） |

两份首次运行就精确对上 `total_episodes` / `total_frames`。§2.3 为 humanoid、gym_xarm_pc 的计数虚报而加的那两条对账断言，第一次在「声明本来就正确」的数据集上被验证为**不响**——只报警不误报才算对上。dual-lidar 是全仓**唯一没有 `action` 特征**的数据集，它和 `robot_type=null` 一起把两条退化路径跑通了。

#### 外部数据推翻的 4 条结论

这四条在我自己挑的数据上都测不出来，逐条给机制与复算证据。

| # | 现象 | 机制 | 证据 |
|---|---|---|---|
| M1 | `missing_task` 在 libero 上命中 **1693/1693**。`--streaming` 把 health 判成 `severe`、valid_ratio 0.0，建议「先修采集流程再清洗」；默认全量模式对同一份数据判 keep 1692 / review 0 | [loader.py:342](../pipeline/loader.py) `task_of()` 只有两条解析路径：`meta/episodes` 的 `tasks` 列，或逐帧 `task_index`。libero 的 `meta/episodes` 14 列里没有任何 task 列，只能走逐帧；而 [precheck.py:96](../pipeline/precheck.py) 用 `load_frames=False` 加载、流式路径同样不把整表读进内存 → 两条路同时断掉，返回空串 | 全量模式 `reason_frequency.missing_task = 0`，`--streaming` = 1693，precheck = 1692 条 review；连**清洗产物的自动复检**都被它判成 `review 1692`（见下方「清洗产物复检」）。dual-lidar 有 `tasks` 列（`['bimanual umi demo']`），三种模式全是 0 |
| M2 | 全量模式报 `stats_stale`：`max_relative_deviation = 0.4809`（容差 0.05）、`worst_dims = [4,5,2]`，但 `stats.json` 其实是**对的** | [context.py:372](../pipeline/validator/context.py) 取 `stale_stats.sample_episodes`（默认 200）个 episode 算均值，取的是**前缀**而非随机样本；libero 按任务排序，前 200 集只覆盖部分任务 → 前缀有偏。同函数 :363-371 已经承认「子集均值与全量 stats 不可比」，但只在用户传 `--max_episodes` 时跳过，没管自己的 200 集上限 | 我按前缀长度独立重算：200→**0.4809**（与报告逐位吻合）、400→0.3486、800→0.2364、全量 1693→**0.0002**。偏差随样本增大单调收敛 = 抽样偏差，不是 stats 过期。产物未受损：cleaner 从清洗后数据整体重算 stats（[meta.py:209](../pipeline/cleaner/meta.py)），假阳性只停在报告文本里。**同一条规则已经出过两次假阳性**：[POSTMORTEM 案例 2](POSTMORTEM.md) 修的是分母（`\|Δ\|/\|mean\|` → `\|Δ\|/max(\|mean\|,std)`，913 → 0.99），这次是分子——分母修好后残余的 0.15 / 0.48 这类数，来源就是前缀样本本身有偏 |
| M3 | 全场唯一的 drop：ep306 有 505 帧，超自适应上限 496 达 **1.8%**，直接判 error 剔除 | `frame_count` 的 MAD 上限算在**跨任务池化**分布上（median=140 mad=30）。全库最长的 6 集（505/466/458/457/455/450）**全部**属于 task 6「put both moka pots on the stove」；该任务 29 集、长度中位 401，是全局中位的 2.9 倍 → 最难的任务类别被当成了分布尾部 | 方向不对称本身是刻意设计（[rules.py:360-362](../pipeline/validator/rules.py)：过短降 warning 交人审、过长保持 error 剔除，注释里还专门点了 LIBERO）；但过长侧没有 `action_jump` 那种 <1.5× 边际降级。报告证据含 median/mad/bounds，**不含 task_index**，复核者看得见 1.8% 的边距、看不见它为什么长 |
| M4 | dual-lidar 根本没有 `action` 列，但 20 条检查里只有 1 条被标成 skipped | [validator/\_\_init\_\_.py:308](../pipeline/validator/__init__.py) 的无 action 分支只塞了 `action_jump` 一个代理键；[reporter.py:152](../pipeline/reporter.py) 的 `status` 就是对 `skipped_checks` 做成员判断 → `nan_action`、`duplicate_episode` 显示 `enabled / 0 命中`，而这两个函数只在 action 分支内调用（:300、:306） | `checks` 数组 19 条 enabled + 1 条 skipped，逐条回看调用点才确认虚报的是这 2 条。`static_episode` 标 enabled 是**对的**，state 分支同样调用它（:288） |

M1 和 M4 的错误方向更危险：把没跑过的检查报成「跑过且通过」。

#### 没有被推翻的 3 条

- 熔断成立。missing_task 命中率 99.9%，但 `protected_by_systemic_guard = 0` 是正确的——该规则 severity 为 warning，处置本来就是 review，没有批量 drop 需要拦；报告另有「异常率 100% 偏高，属系统性问题」的告警。「不会一次删光你的数据」在 libero 上成立。
- 源数据集只读成立。全流程跑完后源目录最新 mtime 仍等于下载完成时刻，早于流水线启动时间，0 个源文件被改写。
- 无脏可洗时不硬造。dual-lidar 走 `method=noop-copy`，仍产出结构完整的 54 集副本，`meta/stats.json` 重算 10 个特征。

#### 清洗产物复检（第四行口径）

清洗不是终点，报告里必须回答「洗出来的东西是不是真的更干净」。两份外部集的复检字段：

| 数据集 | `cleaning.verification` | 复检结论 |
|---|---|---|
| `lerobot/libero` | `ok=true`，`episodes=1692`、`frames=272960`、`episode_indices_contiguous=true` | **结构层全过**：ep306 剔除后编号连续、帧数与 `info.json` 逐位一致。**规则层被 M1 污染**：`rule_recheck = {keep 0, review 1692, drop 0}`，附带文案「1692 个 episode 有告警，建议跑完整流水线修复」——一份刚洗完、全量模式判 `review 0` 的数据集，被自己的复检判成「还需要再修」。复检走流式路径，所以 task 解析失败在这里第三次复现，而且这次打在**流水线自己的产物**上 |
| `brandonyang/dual-lidar-umi-filtered` | `{}`（`method=noop-copy`，无脏可洗，不触发复检） | 54 集副本结构完整，`meta/stats.json` 重算 10 个特征 |

这条是 M1 最有力的证据：流水线的自检环节会对自己刚产出的干净数据集给出与全量模式相反的结论，不只是「换个模式结论不同」。清洗本身没问题——问题在复检路径复用了那条坏掉的 task 解析。

#### 自适应阈值的一处边界（是代价，不是 bug）

dual-lidar 的 12 个 state 维，最终阈值 **12/12 全部等于 `abs_floor`**：自适应项 `med + 3·1.4826·MAD` 逐维只有 0.0115–0.0467，而 floor 按 30 Hz 标定后是 1.0/帧（[context.py:271](../pipeline/validator/context.py) `floor = abs_floor · ref_fps / eff_fps`）。全库 52067 帧实测最大逐帧 Δ = 0.352 → 规则只在 >1.0 时报，对 0.35–1.0 这一段（典型尾部 p99.9 = 0.040 的 9–25 倍）不敏感。`config/default.yaml:95` 已注明 floor 是「弧度/米混用数据集的兜底」，所以这是「换机器人不改代码」换来的代价：低速高精度机型上 `state_jump` 退化为只抓灾难性瞬移。同一现象在 120 Hz 的 chingmu_subset 上是 36 维里 32 维落在 floor（0.250/帧）。

#### 这 4 条现在的状态：M1 / M2 / M3 / M4 均已处理

M1/M2/M3 已在 2026-12-02 修复并用 libero 复验；M4 复核代码时发现无 action 分支其实已写全三条 skipped，只是缺回归用例和文档更新，本次一并补齐。

| # | 状态与修法 | 验证结果 |
|---|---|---|
| M1 | **已修**：`_validate_non_video` 直接从当前 episode 的帧数据解析 `task_index`，不再依赖整表 `dataset.frames`；流式、precheck、清洗产物复检共用这条路径 | libero：precheck 从 1692 条 review 降为 **0**，全量 `missing_task` 仍为 0 |
| M2 | **已修**：stats 时效性改为全量精确均值——内存模式分块累计整表；流式在 Pass 2 逐行累计 state 的 sum/count，且两条路径统一按「整行所有维度有限」过滤 | libero：`stats_stale` 假阳性消失（旧实现偏差 0.4809，全量均值后 0）；含部分 NaN 的数据两条路径结论一致 |
| M3 | **已修**：仅 auto 自适应上限做边际降级——界外 1.5 倍以内 warning，超过仍 error；manual / fixed 是显式硬边界，不降级。阈值可配 `frame_count.downgrade_ratio` | libero ep306 505/496≈1.02×：`drop` → **review**；全量 drop 从 1 降为 0 |
| M4 | **已具备 + 补测试**：无 action 分支已把 `action_jump` / `nan_action` / `duplicate_episode` 一并写入 `skipped_checks`；本次新增内存/流式双路径回归用例 | 无 action 数据集不再出现「检查通过」的假象 |

M1 修复前，同一份数据全量判 `review 0`、流式判 1693 条 review，而清洗后自检又对刚产出的干净副本给出 1692 条 review；这三条路径现在已一致。

#### 复现

```powershell
# 走 hf-mirror 全量下载（不裁剪文件）
$env:HF_ENDPOINT = 'https://hf-mirror.com'   # bash 用 export HF_ENDPOINT=...
$env:HF_HUB_DISABLE_XET = '1'
python -c "from huggingface_hub import snapshot_download as s; \
           s('lerobot/libero', repo_type='dataset', local_dir='data/libero')"
python main.py --dataset_path data/libero --output_dir outputs_libero --workers 8               # keep 1692 / drop 1
python main.py --dataset_path data/libero --output_dir outputs_libero_stream --streaming --skip-clean  # review 1692
python -m pipeline.precheck --dataset_path data/libero                                          # 同样 1692 条复核
python main.py --dataset_path data/dual_lidar_umi_filtered --output_dir outputs_lidar            # 79 s，clean
```

### 2.6 复测补充：lerobot/tokyo_u_lsmo（2026-11-17，第 3 份外部集）

数据：`lerobot/tokyo_u_lsmo`，24 MB，v3.0，50 集 / 11925 帧，**fps=5**，`robot_type` 未声明；经 hf-mirror.com 下载至 `data/hf_retest/`。数据集总数口径统一走 `tools/dataset_inventory.py` 实时统计（2026-11-17 实测 30 个根目录 / 6648 episode，含基准与损坏注入副本，计数不符 4 个），文档不再硬编码分母。

| 项 | 结果 |
|---|---|
| 预检 / 全量 | 预检通过（24 集有告警）；全量 **5.1 s**；第三次运行 `--incremental` 快路径直接复用（首次从非增量切增量时做过一次全量重建，处置结论逐位一致） |
| v3.0 契约 | 契约检查 0 违反：index 连续、视频窗换算帧数逐集一致（fps=5 下无翻车）、meta 对账、时间戳单调、0 NaN、0 重复、编号对账 `mode=native`、schema 契约 0 违反 |
| 处置 | 保留 26 / 修复 0 / **复核 24** / 剔除 0，预计丢弃 0 帧（health=severe、valid_ratio=0.52——24/50 集送复核本身就是本次复测发现的主问题，见缺口 G4） |
| 24 条复核的构成 | 全部命中 `frame_count_abnormal`（过短：1 集 237 帧、23 集 238 帧，对照塌缩下限 239；`severity` 自动降 warning）；其中 3 条同时命中 `state_jump`。视频 / meta / 时间戳 / index 零命中 |
| `state_jump` 证据 | 3 条 `max_delta` = 6.2831 / 6.2820 / 6.2797，均 ≈ 2π 且全在 dim5——关节角 ±π 卷绕（后经原始 parquet 核对确认：state dim5 值域 [−3.1415, +3.1415]，端点精确贴 ±π；action dim5 同帧存在 ±2π 单帧脉冲且逐位等于 `next_state − state`）→ 缺口 G5 |
| 阈值口径 | state/action 跳变阈值全部被 floor 托住：自适应项 ≈0.003，`abs_floor_effective = 6.0`（floor 按 fps 折算 1.0×30/5，同 §2.5 dual-lidar 一节的已知代价，低速数据上跳变检测退化为绝对阈值） |
| 清洗 | `method=noop-copy`，结构完整副本 + `stats.json` 重算，自检通过 |

复测暴露两条规则层缺口（MAD=0 塌缩把 ±1~2 帧抖动批量送复核、±π 卷绕与成对尖峰漏检），连同修法记入 [COMPARISON.md 规则层缺口表 G4/G5](COMPARISON.md)，并于当日修复（`194d52e` / `b8e00d7` / `31bb938`）。修复后同数据复跑：`frame_count_abnormal` 24→0、`state_jump` 3→0（卷绕转 `state_wrap` info 留痕）、`action_jump` 0→3（成对 ±2π 脉冲被救回，warning 进复核）；处置变为保留 47 / 复核 3 / 剔除 0，另有数据集级提示 `stats_pollution`（action dim5 记录 std 0.115 vs 剔尖峰 0.0024，stats.json 未改动）。

复现：

```bash
export HF_ENDPOINT='https://hf-mirror.com'   # PowerShell 用 $env:HF_ENDPOINT=...
export HF_HUB_DISABLE_XET='1'
python -c "from huggingface_hub import snapshot_download as s; \
           s('lerobot/tokyo_u_lsmo', repo_type='dataset', local_dir='data/hf_retest/tokyo_u_lsmo')"
python main.py --dataset_path data/hf_retest/tokyo_u_lsmo --output_dir outputs_hf_retest        # 保留 26 / 复核 24 / 剔除 0
```

## 3. 并发加速（同一数据集，workers=1 vs workers=8）
| 阶段 | workers=1 | workers=8 | 加速比 |
|---|---|---|---|
| 全流程总耗时 | 190.1 s | 64.7 s | 2.9× |
| 其中点云扫描 | ~170 s | 52 s | 3.3× |

点云扫描占单进程耗时的 89%，因此并行重点放在 `(parquet 文件, row group)` 分片粒度。8 项产物在归一化时间戳与输出路径后与串行**逐字节一致**，`tests/test_parallel.py` 把这条不变量钉死。

上表是体素哈希优化前的口径。把邻域计数从全配对改成体素哈希后（计数逐点一致，`tests/test_pointcloud.py::test_neighbor_counts_matches_pairwise` 固定），同一台机器上 18374 帧的点云扫描从 ~178 s 降到 ~70 s（单帧 8.9 → 3.1 ms，其中邻域计数 7.8 → 2.0 ms），8 进程 ~20 s；清洗阶段也支持按分片并发，落盘仍由主进程原子替换。

## 4. 容错与断点续传（故障注入 + 四连跑）

把 `gym_xarm_pointcloud` 复制一份，人为损坏其中一个 parquet 分片（`file-001.parquet` 写成 82 字节垃圾）：

| 轮次 | 命令 | 耗时 | 结果 |
|---|---|---|---|
| run1 | 冷跑 | 35.3 s | 不中断；23 个 episode 标 `episode_read_error` → 剔除；好分片 9380 帧照常质检 |
| run2 | 同命令重跑 | **1.6 s** | manifest 整体短路（22× 加速） |
| run3 | `--force` 强制重检 | 7.7 s | 点云帧级缓存命中，扫描阶段 27 s → 0 s |
| run4 | 修复该分片后 | 40.0 s | 指纹变化自动重扫该分片，18374 帧全部恢复，episode 剔除自动撤销 |

## 5. 测试与 CI

- **529 个用例 / 68 个测试文件**（2026-12-08 `python -m pytest tests` 实测全绿）。逐文件数量以 collect 输出为准，文档不保留会过期的分项小计。
  - `tests/test_rosbag_loader_e2e.py` 需可选依赖 `rosbags`，本机未装时模块顶层 `importorskip` 会在收集阶段整文件跳过。
- 覆盖率 **73.73%**（branch=true；2026-11-13 那次 CI 运行 `Required test coverage of 64.0% reached. Total coverage: 73.73%`，门槛由 pyproject 的 `fail_under=64` 强制，只升不降）
  - 这个数需装 `requirements-dev.txt` 后跑 `python -m pytest tests -q --cov --cov-branch` 复算，或直接看 Actions 最新 CI 日志（CI 三个 Python 版本都装了 `rosbags`）。
- GitHub Actions 在 **Python 3.10 / 3.11 / 3.12** 三个版本 × 干净 Linux 环境全部通过
- 打包链路本地预演（2026-11-04）：`python -m build` 产出 wheel 181 KB + sdist 177 KB，`twine check` 双产物 PASSED；在全新 venv 中安装 wheel 后 5 个 console 脚本全部生成、`lerobot-data-quality --help` 退出码 0、`import lerobot_data_quality / pipeline / main` 正常。OIDC 上传这一步需要 PyPI 侧配置好 Trusted Publisher 后由 CI 完成，本地无法替代

## 6. 已知边界（如实说明）

- 单机运行，适配 ≤ 数十 GB / 数千 episode；更大规模可按 parquet 文件分片并行（规则函数已无状态，扩展点在 main 的批处理循环）
- 视频重建用 libx264 重编码（crf20），画质有轻微损失；官方 CLI 场景由其自行处理编码
- 视频内容检测（黑屏）默认只抽首相机、限 400 次探针，可通过 config 调整
- `--overrides` 只改变处置动作，不改数据内容（如「补标任务」需在上游完成后重跑质检）
- `lerobot-edit-dataset` 分支按官方 CLI 契约实现但未在本机实测（未安装 lerobot），不可用时自动回退并在报告标注 `method: manual`
- 点云只做几何/颜色/时序质量，不做语义级检查（物体缺失、遮挡、标注错误）
- 固定点数契约下，`drop` 帧用 hold-last-good 占位：能保证训练张量对齐，但占位帧不是真实观测，全部记录在 `pointcloud_cleaning_notes.json`
- 离群半径/工作空间是**整数据集自适应**；多机器人、多场景混采的数据集建议在 config 里用 `workspace.mode=fixed` 明确包围盒
- 不加载逐帧表的两条路径（`--streaming`、precheck）解析不了 task：`meta/episodes` 没有 task 列的数据集（如 `lerobot/libero`）会被全量误报 `missing_task`，清洗后自检也走这条路。修好前这两条的结论不能当全量用——见 §2.5 M1
- `checks` 里标 `enabled` 不等于真的跑过：无 `action` 列的数据集只把 `action_jump` 记进 `skipped_checks`，`nan_action` / `duplicate_episode` 会以「已跑且 0 命中」出现（§2.5 M4）
- 两处度量样本口径仍有已知偏差：`stats_stale` 取前缀 200 集而非随机样本（任务排序的集上会假阳性，§2.5 M2），`frame_count` 上下限算在跨任务池化分布上（最长任务类别会被判成分布尾部，§2.5 M3）
- 时序规则只看质心平移，不检测纯旋转（需要位姿/坐标系参考才能判断）

## 7. Metrics & Precision

> 统计对象：`artifacts/**/review_queue.csv` 历史异常记录；脚本：`evaluation/eval_precision.py`。
> 当前状态：已生成 100 条待标注样本（`eval_annotation.csv`），人工结论待回填。

### 7.1 抽样与标注口径

- 71 个历史 `review_queue.csv` 共 2476 条记录，按 `(dataset, episode_index, reasons, frame_count, detail)` 去重后 1339 条；
- 抽样先保证每条规则至少 1 条，其余随机补足，`--seed 42` 可复现；
- 标注只填 `human_label`：`true_positive` / `false_positive`；拿不准的保持 `unknown`，统计时跳过；
- 精确率 = TP / (TP + FP)，按规则统计；记录级精确率每条记录只计一次；
- 召回率需要全量标注（`--full-labels`，列为 `dataset, episode_index, rule_code, present`），否则显示 `-`。

### 7.2 精确率结果（待回填）

| 规则 | 抽样数 | 已标注 | TP | FP | 精确率 |
|---|---|---|---|---|---|
| frame_mismatch | _待填_ | | | | |
| action_jump | _待填_ | | | | |
| missing_task | _待填_ | | | | |
| episode_read_error | _待填_ | | | | |
| frame_count_abnormal | _待填_ | | | | |
| 其他（nan_state / duplicate / blank_video / timestamp 等） | | | | | |
| **记录级总体** | 100 | | | | |

### 7.3 召回率（需全量标注）

_待填：完成全量标注后，用 7.4 的命令生成 `recall` 列。未做全量标注时，本节明确写「未评估」，不臆造数字。_

### 7.4 复现命令

```bash
# 1) 抽样（默认扫描仓库根目录下所有 review_queue.csv）
python evaluation/eval_precision.py sample --n 100 --out eval_annotation.csv

# 2) 人工填写 human_label 后统计精确率
python evaluation/eval_precision.py report --annotations eval_annotation.csv

# 3) 可选：有全量标注时同时算召回率，并导出 Markdown 表格回填本章
python evaluation/eval_precision.py report --annotations eval_annotation.csv \
    --full-labels full_labels.csv --markdown-out docs/metrics_table.md
```

## 8. 单机读取性能与流式架构

测试数据：`data/stress/libero_10_image` 中最大的 5 个 data parquet，压缩体积 497.7 MB，
共 3,994 行，含两路图像 binary（与线上校验负载一致）。每种方式在独立子进程中运行，
用 psutil 每 10 ms 采样 RSS 峰值；`--repeat 2` 取热缓存后的最快一次。

| 方式 | 行数 | 耗时 (s) | 峰值 RSS (MB) | 增量 RSS (MB) | 吞吐 (MB/s) |
|---|---|---|---|---|---|
| `pandas.read_parquet(list)` | 3,994 | 0.94 | 2,694 | 2,616 | 531 |
| `duckdb.read_parquet(...).fetch_arrow_table()` | 3,994 | 0.52 | 1,509 | 1,478 | 954 |
| 流式 `ParquetFile.iter_batches(256)` | 3,994 | 0.46 | 732 | 691 | 1,090 |

复现：

```bash
python tools/benchmark_reader.py --dataset data/stress --n-files 5 --repeat 2
```

### 8.1 读法

- pandas 会把 5 个文件拼成一个 DataFrame，增量内存约为压缩体积的 **5.3 倍**（2.6 GB / 0.5 GB）。
  按同样倍率线性外推，14 GB 数据需要 ~74 GB 内存，24 GB 单机必然 OOM；TB 级更无从谈起。
- DuckDB 不经过 Python 对象，但 `fetch_arrow_table()` 仍把结果完整物化，增量约为 **3.0 倍**
  （1.5 GB / 0.5 GB）。它适合“读进来马上聚合/过滤”的查询，不适合“只扫一遍做校验”。
- 流式只保留当前 row group / batch，增量约 **1.4 倍**（0.7 GB），且不随文件数线性增长：
  内存上限由「最大 row group × 解码中间量」决定，而不是数据集总大小。本组数据每个文件只有
  1 个 row group 且含 2 路图像，因此单批解码仍有约 0.7 GB；纯数值列或更小 row group 会更低。
- 流式在这组数据上反而最快（1,090 MB/s），因为它只做 Arrow 解码、不把每行图像转成 Python
  `bytes`，也没有 pandas 拼接/索引开销。

### 8.2 为什么选择流式架构

1. **内存不随数据集增长**：TB 级数据无法整体放进单机内存，流式把峰值压在「一个 row group」
   量级；边缘设备（8–16 GB）也能跑完整个校验流程。
2. **校验任务本身就是单遍扫描**：frame_mismatch、action_jump、timestamp 等规则只需要顺序
   累积统计量，不需要随机访问或全量 join；`iter_batches` 天然匹配。
3. **可裁剪列**：校验只需要 `observation.state/action/timestamp/frame_index/episode_index`
   等少量列，`iter_batches(columns=...)` 可以跳过图像/视频列；本章为了与 pandas 公平对比
   才读取全部列，线上路径的实际内存更低。
4. **代价可控**：流式牺牲了随机访问和“读完即拿 DataFrame”的便利，换来常数级内存；对
   需要反复交互分析的场景仍可先用 DuckDB 聚合，再按需物化小结果。

> 本节的两组测量。「清洗让数据变好」这种话最容易自证，所以同一份数据量了两次：
> §9 是流水线的真实默认行为（只剔除 `drop`，`review` 原样留在产物里），
> §10 是把复核队列里那条单帧 ±18 的碰撞跳变人工判为 `drop` 后重跑导出的结果。
> 两次之差，就是「人工复核回灌」这一步的边际价值。
> 指标定义、归因方法与适用边界见 §9.5，请与结论一起读。

<!-- ACTION_DIST:BEGIN -->
## 9. 清洗前后动作分布对比（下游收益代理指标）

> 原始：`demo_dataset`（36 ep / 3,008 帧） → 清洗：`cleaned_dataset`（29 ep / 2,393 帧）
> 中间基线：同一份原始数据，只取清洗后保留的 episode —— 用来把「剔除」和「修复」两种效应拆开。
> 跳变阈值：`|Δ|∞ > 1.000`（`action_jump.abs_floor` 按 fps 折算）；口径：逐维总体方差（ddof=0）跨维平均。
> 复现：`python evaluation/analyze_action_distribution.py --raw demo_dataset --cleaned <cleaned_dataset> --report <quality_report.json> --update-eval docs/EVAL.md`

### 9.1 总量指标

| 指标 | 原始（全部） | 原始（仅保留集） | 清洗后 | 总变化 |
|---|---|---|---|---|
| episode 数 | 36 | 29 | 29 | -7 |
| 帧数 | 3,008 | 2,396 | 2,393 | -20.4% |
| 动作维度 | 7 | 7 | 7 | — |
| **逐维方差均值** | 0.4426 | 0.4317 | 0.4319 | **-2.4%** |
| 动作标准差 | 0.6653 | 0.6570 | 0.6572 | -1.2% |
| 离差平方和（SSE） | 9,320 | 7,240 | 7,234 | -22.4% |
| 最大跳变 max\|Δ\|∞ | 34.018 (ep31) | 34.004 | 34.004 | -0.0% |
| 每集最大跳变中位数 | 0.1709 | 0.1722 | 0.1722 | +0.7% |
| 每集最大跳变 P90 | 0.2031 | 0.2018 | 0.2018 | -0.7% |
| 超阈帧数 | 6 | 3 | 3 | -3 |
| 均值（跨维平均） | 0.0034 | -7.71e-04 | -0.0012 | -0.0047 |
| 归一化跳变 max\|Δ\|/std | 51.131 | 51.756 | 51.744 | +1.2% |

### 9.2 变化归因：剔除 vs 修复

删样本一定会改变方差，所以「方差下降 X%」必须先拆开，否则等于把删数据说成提纯。SSE 可跨 episode 相加，是这里唯一能做加法分解的量：

| 效应 | 定义 | 方差变化 | 说明 |
|---|---|---|---|
| 选择（剔除） | 原始全部 → 原始仅保留集 | -2.5% | 剔除 7 个 episode、612 帧（占帧数 20.346%），带走 22.262% 的离差平方和 |
| 修复 | 原始仅保留集 → 清洗后 | +0.0% | 边界裁帧 3 帧、时间戳重建；不改动作幅值 |
| **合计** | 原始全部 → 清洗后 | **-2.4%** | 两项之和（方差对样本构成非线性，故为近似） |

均值漂移：逐维均值差的最大值 0.0344（按原始 std 归一化 0.0517），其中由裁剪/重建贡献 9.07e-04。

### 9.3 被剔除 episode 的尾部贡献

| episode | 帧数 | 帧数占比 | 方差 | max\|Δ\|∞ | SSE 占比 | 剔除原因 |
|---|---|---|---|---|---|---|
| 31 | 84 | 2.793% | 1.384 | 34.018 | 9.101% | nan_state / action_jump |
| 17 | 104 | 3.457% | 0.5054 | 0.1978 | 4.421% | blank_video |
| 13 | 95 | 3.158% | 0.3585 | 0.1697 | 2.741% | duplicate_episode |
| 3 | 112 | 3.723% | 0.2335 | 0.1551 | 2.249% | nan_state |
| 27 | 76 | 2.527% | 0.2743 | 0.1812 | 1.841% | nan_action / action_jump |
| 19 | 77 | 2.560% | 0.2682 | 0.1330 | 1.799% | video_span_mismatch / frame_mismatch |
| 9 | 64 | 2.128% | 1.86e-14 | 5.61e-07 | 0.1100% | static_episode |
| **合计** | 612 | 20.346% | — | — | **22.262%** | — |

### 9.4 结论

- 剔除 7 个 episode（612 帧）后，整体动作方差由 0.4426 降至 0.4319，**-2.4%**；其中选择效应 -2.5%、修复效应 +0.0%（两项之和与合计略有出入，方差对样本构成非线性，见 §9.2）。
- 归一化跳变（max|Δ|/std）由 51.131 变为 51.744（+1.2%，未收窄）；清洗后单帧最大位移仍为 34.004，超过阈值 34.004 倍 —— 极值所在的 episode 不在本次剔除集合内（多为 review 未裁决，仍留在产物里）。
- 超过 `|Δ|∞ > 1.000` 的帧：6 → 3（涉及 2 → 1 个 episode）。
- 均值漂移 0.0344（0.0517 个 std，可忽略，动作中心未被移动）。

### 9.5 边界（这段不能删）

- **没有训练模型。** 本节给的是代理指标：异常跳变帧减少、归一化跳变幅度收窄、对应梯度被放大的通道变少。这不等于「精度提升」，也不等于「loss 曲线更平滑」；要那条结论必须做清洗前后的训练对照（同 seed、同 step、同评测集）。
- **方差下降不等于数据变好。** 剔除高方差 episode 必然降低整体方差——若这些 episode 是真实的高动态任务（而非碰撞/断连），降方差反而是信息损失。判断依据只能是 §9.3 的剔除原因，而不是方差这个数字本身。
- 逐维方差对量纲敏感；跨机器人/跨任务混采的数据集不能直接和本表比较。
- 跳变阈值取配置 `abs_floor`（按 fps 折算），不做量纲自适应：像素动作（如 pusht 的 0–512）上该阈值没有物理意义，重跑时用 `--jump-threshold` 显式指定。
- 修复阶段只裁剪边界帧与重建时间戳，不动动作幅值，因此「修复效应」理论上应接近 0；若它明显非 0，说明清洗改写了动作内容，需要单独解释。

> 互校：`stats.json` 里 action 各维 std 的均值为 0.6516，本脚本逐维 std 实算均值 0.6531（差 +0.2%）。两者应一致；不一致说明 stats 未随清洗重算，训练侧的归一化会用错分布。

<!-- ACTION_DIST:END -->

<!-- ACTION_DIST_REVIEW:BEGIN -->
## 10. 复核回灌后的再测量：把跳变 episode 判为 drop

> 原始：`demo_dataset`（36 ep / 3,008 帧） → 清洗：`cleaned_dataset`（28 ep / 2,335 帧）
> 中间基线：同一份原始数据，只取清洗后保留的 episode —— 用来把「剔除」和「修复」两种效应拆开。
> 跳变阈值：`|Δ|∞ > 1.000`（`action_jump.abs_floor` 按 fps 折算）；口径：逐维总体方差（ddof=0）跨维平均。
> 复现：`python evaluation/analyze_action_distribution.py --raw demo_dataset --cleaned <cleaned_dataset> --report <quality_report.json> --update-eval docs/EVAL.md --section-id ACTION_DIST_REVIEW --section-title "## 10. 复核回灌后的再测量：把跳变 episode 判为 drop"`

### 10.1 总量指标

| 指标 | 原始（全部） | 原始（仅保留集） | 清洗后 | 总变化 |
|---|---|---|---|---|
| episode 数 | 36 | 28 | 28 | -8 |
| 帧数 | 3,008 | 2,338 | 2,335 | -22.4% |
| 动作维度 | 7 | 7 | 7 | — |
| **逐维方差均值** | 0.4426 | 0.3984 | 0.3985 | **-10.0%** |
| 动作标准差 | 0.6653 | 0.6312 | 0.6313 | -5.1% |
| 离差平方和（SSE） | 9,320 | 6,520 | 6,514 | -30.1% |
| 最大跳变 max\|Δ\|∞ | 34.018 (ep31) | 0.2121 | 0.2121 | -99.4% |
| 每集最大跳变中位数 | 0.1709 | 0.1709 | 0.1709 | +0.0% |
| 每集最大跳变 P90 | 0.2031 | 0.1946 | 0.1946 | -4.2% |
| 超阈帧数 | 6 | 0 | 0 | -6 |
| 均值（跨维平均） | 0.0034 | 5.74e-04 | 1.07e-04 | -0.0033 |
| 归一化跳变 max\|Δ\|/std | 51.131 | 0.3360 | 0.3359 | -99.3% |

### 10.2 变化归因：剔除 vs 修复

删样本一定会改变方差，所以「方差下降 X%」必须先拆开，否则等于把删数据说成提纯。SSE 可跨 episode 相加，是这里唯一能做加法分解的量：

| 效应 | 定义 | 方差变化 | 说明 |
|---|---|---|---|
| 选择（剔除） | 原始全部 → 原始仅保留集 | -10.0% | 剔除 8 个 episode、670 帧（占帧数 22.274%），带走 29.973% 的离差平方和 |
| 修复 | 原始仅保留集 → 清洗后 | +0.0% | 边界裁帧 3 帧、时间戳重建；不改动作幅值 |
| **合计** | 原始全部 → 清洗后 | **-10.0%** | 两项之和（方差对样本构成非线性，故为近似） |

均值漂移：逐维均值差的最大值 0.0453（按原始 std 归一化 0.0681），其中由裁剪/重建贡献 9.29e-04。

### 10.3 被剔除 episode 的尾部贡献

| episode | 帧数 | 帧数占比 | 方差 | max\|Δ\|∞ | SSE 占比 | 剔除原因 |
|---|---|---|---|---|---|---|
| 31 | 84 | 2.793% | 1.384 | 34.018 | 9.101% | nan_state / action_jump |
| 7 | 58 | 1.928% | 1.640 | 34.004 | 7.711% | action_jump |
| 17 | 104 | 3.457% | 0.5054 | 0.1978 | 4.421% | blank_video |
| 13 | 95 | 3.158% | 0.3585 | 0.1697 | 2.741% | duplicate_episode |
| 3 | 112 | 3.723% | 0.2335 | 0.1551 | 2.249% | nan_state |
| 27 | 76 | 2.527% | 0.2743 | 0.1812 | 1.841% | nan_action / action_jump |
| 19 | 77 | 2.560% | 0.2682 | 0.1330 | 1.799% | video_span_mismatch / frame_mismatch |
| 9 | 64 | 2.128% | 1.86e-14 | 5.61e-07 | 0.1100% | static_episode |
| **合计** | 670 | 22.274% | — | — | **29.973%** | — |

### 10.4 结论

- 剔除 8 个 episode（670 帧）后，整体动作方差由 0.4426 降至 0.3985，**-10.0%**；其中选择效应 -10.0%、修复效应 +0.0%（两项之和与合计略有出入，方差对样本构成非线性，见 §10.2）。
- 归一化跳变（max|Δ|/std）由 51.131 收窄到 0.3359（-99.3%）；单帧最大位移从 34.018 降到 0.2121，已回到阈值以内。
- 超过 `|Δ|∞ > 1.000` 的帧：6 → 0（涉及 2 → 0 个 episode）。
- 均值漂移 0.0453（0.0681 个 std，可忽略，动作中心未被移动）。

### 10.5 边界（这段不能删）

- **没有训练模型。** 本节给的是代理指标：异常跳变帧减少、归一化跳变幅度收窄、对应梯度被放大的通道变少。这不等于「精度提升」，也不等于「loss 曲线更平滑」；要那条结论必须做清洗前后的训练对照（同 seed、同 step、同评测集）。
- **方差下降不等于数据变好。** 剔除高方差 episode 必然降低整体方差——若这些 episode 是真实的高动态任务（而非碰撞/断连），降方差反而是信息损失。判断依据只能是 §10.3 的剔除原因，而不是方差这个数字本身。
- 逐维方差对量纲敏感；跨机器人/跨任务混采的数据集不能直接和本表比较。
- 跳变阈值取配置 `abs_floor`（按 fps 折算），不做量纲自适应：像素动作（如 pusht 的 0–512）上该阈值没有物理意义，重跑时用 `--jump-threshold` 显式指定。
- 修复阶段只裁剪边界帧与重建时间戳，不动动作幅值，因此「修复效应」理论上应接近 0；若它明显非 0，说明清洗改写了动作内容，需要单独解释。

> 互校：`stats.json` 里 action 各维 std 的均值为 0.6295，本脚本逐维 std 实算均值 0.6309（差 +0.2%）。两者应一致；不一致说明 stats 未随清洗重算，训练侧的归一化会用错分布。

<!-- ACTION_DIST_REVIEW:END -->

<!-- ACTION_DIST_BEHAVIOR1K:BEGIN -->
## 11. 真实规模复核：behavior1k 的 5 条跳变 review 判为 drop

> 原始：`behavior1k_task0042`（200 ep / 1,279,960 帧） → 清洗：`仅保留集（代理）`（195 ep / 1,251,667 帧） **（代理口径，见下）**
> 中间基线：同一份原始数据，只取清洗后保留的 episode —— 用来把「剔除」和「修复」两种效应拆开。
> 跳变阈值：`|Δ|∞ > 1.000`（`action_jump.abs_floor` 按 fps 折算）；口径：逐维总体方差（ddof=0）跨维平均。
> 跳变统计排除 3 个离散维（取值种数 ≤ 3）：dim6、dim14、dim22 —— 与规则 `action_jump` 同口径；不排除的话夹爪开合（一次 ±2）会被当成跳变，每条轨迹都「有跳变」。
> 复现：`python evaluation/analyze_action_distribution.py --raw behavior1k_task0042 --proxy-from-kept --report <quality_report.json> --update-eval docs/EVAL.md --section-id ACTION_DIST_BEHAVIOR1K --section-title "## 11. 真实规模复核：behavior1k 的 5 条跳变 review 判为 drop"`

### 11.1 总量指标

> **本节的「清洗后」是代理口径。** 报告记录 `trim_frames=0`、`repair_frames=0`，本次清洗只做整集剔除、不改任何一帧的内容，因此「原始仅保留集」与真实清洗产物在动作数值上逐帧等价；本节据此省略了清洗产物（生成它需要重编码全部视频，耗时数小时，而本节只比较动作数值）。代价是**修复效应无法测量**，表中记为 n/a 而不是 0。
| 指标 | 原始（全部） | 原始（仅保留集） | 清洗后 | 总变化 |
|---|---|---|---|---|
| episode 数 | 200 | 195 | 195 | -5 |
| 帧数 | 1,279,960 | 1,251,667 | 1,251,667 | -2.2% |
| 动作维度 | 23 | 23 | 23 | — |
| **逐维方差均值** | 0.1691 | 0.1671 | 0.1671 | **-1.2%** |
| 动作标准差 | 0.4112 | 0.4088 | 0.4088 | -0.6% |
| 离差平方和（SSE） | 4,978,784 | 4,810,366 | 4,810,366 | -3.4% |
| 最大跳变 max\|Δ\|∞ | 1.349 (ep40) | 0.9972 | 0.9972 | -26.1% |
| 每集最大跳变中位数 | 0.2691 | 0.2633 | 0.2633 | -2.1% |
| 每集最大跳变 P90 | 0.5418 | 0.5063 | 0.5063 | -6.5% |
| 超阈帧数 | 5 | 0 | 0 | -5 |
| 均值（跨维平均） | -0.0398 | -0.0391 | -0.0391 | 6.36e-04 |
| 归一化跳变 max\|Δ\|/std | 3.281 | 2.440 | 2.440 | -25.7% |

### 11.2 变化归因：剔除 vs 修复

删样本一定会改变方差，所以「方差下降 X%」必须先拆开，否则等于把删数据说成提纯。SSE 可跨 episode 相加，是这里唯一能做加法分解的量：

| 效应 | 定义 | 方差变化 | 说明 |
|---|---|---|---|
| 选择（剔除） | 原始全部 → 原始仅保留集 | -1.2% | 剔除 5 个 episode、28,293 帧（占帧数 2.210%），带走 3.370% 的离差平方和 |
| 修复 | 原始仅保留集 → 清洗后 | n/a | 未生成清洗产物，修复效应未测量（不是 0） |
| **合计** | 原始全部 → 清洗后 | **-1.2%** | 只由剔除构成（无逐帧修复，见 §11.5） |

均值漂移：逐维均值差的最大值 0.0111（按原始 std 归一化 0.0270）；因未生成清洗产物，无法再拆出「裁剪/重建」的贡献。

### 11.3 被剔除 episode 的尾部贡献

| episode | 帧数 | 帧数占比 | 方差 | max\|Δ\|∞ | SSE 占比 | 剔除原因 |
|---|---|---|---|---|---|---|
| 34 | 5,500 | 0.4297% | 0.1455 | 1.188 | 0.9101% | action_jump |
| 11 | 7,699 | 0.6015% | 0.1822 | 1.284 | 0.8576% | action_jump |
| 40 | 5,035 | 0.3934% | 0.1376 | 1.349 | 0.7485% | action_jump |
| 179 | 6,328 | 0.4944% | 0.1432 | 1.017 | 0.4590% | action_jump |
| 106 | 3,731 | 0.2915% | 0.1993 | 1.160 | 0.3953% | action_jump |
| **合计** | 28,293 | 2.210% | — | — | **3.370%** | — |

### 11.4 结论

- 剔除 5 个 episode（28,293 帧）后，整体动作方差由 0.1691 降至 0.1671，**-1.2%**；其中选择效应 -1.2%（本次只做剔除，修复效应未测量）。
- 归一化跳变（max|Δ|/std）由 3.281 收窄到 2.440（-25.7%）；单帧最大位移从 1.349 降到 0.9972，已回到阈值以内。
- 超过 `|Δ|∞ > 1.000` 的帧：5 → 0（涉及 5 → 0 个 episode）。
- 均值漂移 0.0111（0.0270 个 std，可忽略，动作中心未被移动）。

### 11.5 边界（这段不能删）

- **没有训练模型。** 本节给的是代理指标：异常跳变帧减少、归一化跳变幅度收窄、对应梯度被放大的通道变少。这不等于「精度提升」，也不等于「loss 曲线更平滑」；要那条结论必须做清洗前后的训练对照（同 seed、同 step、同评测集）。
- **方差下降不等于数据变好。** 剔除高方差 episode 必然降低整体方差——若这些 episode 是真实的高动态任务（而非碰撞/断连），降方差反而是信息损失。判断依据只能是 §11.3 的剔除原因，而不是方差这个数字本身。
- 逐维方差对量纲敏感；跨机器人/跨任务混采的数据集不能直接和本表比较。
- 跳变阈值取配置 `abs_floor`（按 fps 折算），不做量纲自适应：像素动作（如 pusht 的 0–512）上该阈值没有物理意义，重跑时用 `--jump-threshold` 显式指定。
- 修复阶段只裁剪边界帧与重建时间戳，不动动作幅值，因此「修复效应」理论上应接近 0；若它明显非 0，说明清洗改写了动作内容，需要单独解释。
- 跳变指标排除了 3 个离散维（dim6、dim14、dim22，取值种数 ≤ 3）。这一条不是可选项：不排除时夹爪一次开合就是 |Δ|=2，「超阈帧数」会退化成「夹爪动作次数」，和规则侧的命中完全对不上。
- **「清洗后」是代理值，不是产物。** 本节未生成清洗后的数据集：报告证明本次清洗只做整集剔除（`trim_frames` / `repair_frames` 均为 0），故以「原始仅保留集」等价代替。若报告里的这两个计数非 0，工具会直接拒绝该模式（见 `_require_drop_only`）——等价关系不成立时不允许出数。

<!-- ACTION_DIST_BEHAVIOR1K:END -->

### 11.6 口径校验：同一份数据，两套答案

这一节第一次跑出来的数字是：`max|Δ|∞ = 2.000`（ep0）、每集最大跳变的中位数也是 2.000、超过阈值的帧 1,763、覆盖全部 200 个 episode。

照这个读数，结论应该是「这台机器人 200 条轨迹全都有跳变，平均每条 8.8 次」，而质检规则对同一份数据、同一个阈值只报了 5 个 episode。两个数差 300 倍。

差在动作向量的构成：这个数据集的 23 维动作里，dim14 / dim22 是二值夹爪（取值 {-1, +1}），dim6 恒为 0。夹爪一次开合就是 |Δ|=2，是正常控制指令，不是异常；把它的 L∞ 直接和 1.0 比阈值，等于在数「夹爪开关了多少次」。

规则侧早就处理了这件事——`check_action_jump` 里 `discrete_max_unique: 3`：先按每集取值种数判定离散维、把它置零，再比阈值和邻域尖峰比。对比脚本第一版没有这一步，于是把「夹爪动作次数」写成了「跳变次数」。

修法是把同一套判据写进工具默认路径（抽样 20 万行判取值种数），结果与规则逐条对上：

| 口径 | max\|Δ\|∞ | 超阈帧数 | 命中 episode | 与规则对照 |
|---|---|---|---|---|
| 含离散维（`--discrete-max-unique 0`） | 2.000 | 1,763 | 200 / 200 | 与规则的 5 个差 300 倍，且「每条轨迹都有」 |
| 排除离散维（默认） | 1.349 | 5 | 5 / 200（11、34、40、106、179） | 与规则命中逐条一致 |

规则按 `(帧, 维)` 计数得 6，脚本按「帧」计数得 5——ep40 的两处命中共用同一帧。这个差异是两种计数单位，不是判据不一致。

记这一条的理由是代理指标必须和规则同口径。两边各用各的口径时，同一份数据能给出相差 300 倍的结论，而错的那一版在文档里长得完全正常——表格整齐、数字自洽，只有结论是错的。

### 11.7 这组数字说明了什么

把 §10（demo，36 集，注入了一处 ±18 的碰撞尖峰）和本节（真实数据集，1.28 M 帧，5 条边缘命中）放在一起看，会得到一个不太舒服但重要的结论：

| | demo_dataset（§10） | behavior1k（本节） |
|---|---|---|
| 剔除 episode | 8 / 36（22.3% 帧） | 5 / 200（2.2% 帧） |
| 被剔除集的跳变幅度 | 34.0（阈值的 34 倍） | 1.02–1.35（阈值的 1.0–1.35 倍） |
| 逐维方差变化 | **−10.0%** | **−1.2%**（全部来自删样本，选择效应） |
| max\|Δ\|∞ | 34.018 → 0.2121（−99.4%） | 1.349 → 0.9972（−26.1%） |
| 超阈帧数 | 6 → 0 | 5 → 0 |

两边的**跳变指标都是干净归零**的：清洗之后，超过阈值的单帧位移一处不剩。但**方差几乎没有动**（−1.2%），而且这 1.2% 完全来自「删掉了 2.2% 的帧」这一件事，不是清洗让数据变纯。

所以「剔除 N 个跳变 episode，整体方差降低 X%，消除模型震荡风险」这句话不能通用：它在 demo 上成立（−10.0%）是因为 demo 里注入的尖峰是阈值的 34 倍、且集中在 8 个集里；在真实规模上，方差这个统计量对 5 个边缘命中的集几乎不敏感，能被稳定观测到的是**跳变指标**（超阈帧数、归一化跳变峰值），而不是方差。

要验证「清洗是否值得」，得看的是那 5 条 review 在规则里的原始定位：它们的 `exceed_ratio` 只有 1.02–1.35，本来就落在「快速但连续」与「真实尖峰」之间——这正是需要人裁决的区间，也是复查回灌这一步的价值所在：工具负责把它们挑出来，人负责决定删不删，删完的收益要用对指标去量。

## 12. 光捕模块泛化验证：chingmu/古典舞 vs LAFAN1 校准表

2026-11-21。目的：把论文 §3.4 的「chingmu 20 集 + 零重叠古典舞 18 集交叉验证，规则没有对特定分布过拟合」从一句声明落成可复现数字，并回答一个悬置问题——**mad_jump 的 k 在 120Hz 厂商重定向数据上要不要折算**。

> 2026-12-06 更新：本节与 §12.5 的数字出自 12-03 两次修复之前的规则（mad_jump 为整集 MAD，且没有 MAD 下限）。规则换版后已按同一口径重算，现行数字见 §12.6；下文保留作当时的记录。

### 12.1 口径

- 数据：`chingmu_subset`（20 集 / 119,805 帧 / 120Hz）与 `chingmu_classical_dance`（18 集 / 16,975 帧），均为 MotionDecode 重定向后的 G1 29-DOF 关节角 LeRobot 容器
- 规则：`rule_mad_jump` 在 k = 6/8/10/12 各跑一遍全集；报警率 = flagged/(T×J)×1000，与 `lafan1_calibration.json` 完全同口径
- 通道组：dof-only 29 通道为主口径（与 LAFAN1 骨骼角同质），全 36 通道（含 root pos/quat）仅作参考
- episode ↔ 源 CSV 的类别映射：复现 `convert_chingmu_subset.pick_csvs` 的确定性采样（Standing_High_Jump 优先 + seed0 洗牌），按源路径的两级分类段映射到 LAFAN1 类别（Dance→dance、High_Dynamic→jumps、Gait/Weight_Carrying→walk、Crawling→ground、Action_Sequences→multipleActions；Daily_Life / Special_Population / Special_Occupation 等无 LAFAN1 对应类别的只报实测值不判读）
- 判读（预注册）：实测落在对应类别 k 值 ±50% 带内 = in_band；高于 = out_above（逐集归因）；低于 = out_below（校准表适用边界）

### 12.2 结果

| 数据集 / 类别 | k=6 | k=8 | k=10 | k=12 | LAFAN1 同类（k=6→12） | 判读 |
|---|---|---|---|---|---|---|
| subset / jumps（10 集 Standing_High_Jump） | 3.28 | 0.92 | 0.32 | 0.05 | 45.29 → 38.59 | **out_below（全部 k）** |
| subset / dance（2 集 Dance 源） | 33.63 | 24.37 | 23.10 | 22.14 | 33.52 → 24.22 | in_band（全部 k） |
| classical_dance / dance（18 集） | 36.75 | 26.71 | 21.39 | 18.35 | 33.52 → 24.22 | in_band（全部 k） |

无 LAFAN1 对应类别的实测值（k=6，dof 口径）：Special_Population 65.5、Daily_Life 44.7、Action_Sequences 135.4、Weight_Carrying 4.2、Crawling 1.9、Special_Occupation 0.6——记录备查，不判读。

### 12.3 三个发现

发现 1：泛化按类别分化，不是全有全无。dance 类别两个域的报警率几乎重合（33.5 vs 33.6/36.8），平滑类动作的本底报警率对表征域不敏感；jumps 类别呈现 14 倍系统性偏差（3.28 vs 45.29），且随 k 增大差距拉大（k=12 时 770 倍）。含义：LAFAN1 校准表的低动态类别带可以跨域复用，高动态类别的带被原始动捕噪声/冲击动态主导，不能直接套在厂商平滑后的重定向数据上——校准需要分域。这也回答了悬置问题：k 本身不用折算（120Hz 下 dance 落带内），要折算的是高动态类别的本底参考值。

发现 2：out_below 的方向本身是好消息。chingmu 跳类集报警率远低于 LAFAN1 jumps 本底，说明厂商重定向管线把原始动捕的冲击抖动平滑掉了——这些集按现行规则几乎零告警，不存在「厂商数据被误杀」的风险。代价是：LAFAN1 校准表对这类数据的 jump 级缺陷检出灵敏度待实验一的全量注入基准回答。

发现 3：报警率的逐集方差由「双峰通道」驱动，这是 mad_jump 的语义盲区。实测最高集（ep17，135.4‰，Action_Sequences 仓储搬运）归因：该集大部分时间静止，dof 通道 MAD 被压到 5e-4（≈0.03°），搬运段 70° 的正常运动在全集口径下 z 高达 1700、43% 帧被标为「跳变」。原始通道最大帧差仅 0.063 rad（3.6°/帧），不是数据缺陷。mad_jump 的守卫只挡 MAD=0 精确零，「静态为主 + 局部运动」的双峰分布会让正常运动段被整段标为跳变——改进候选（与 joint_limit 170° 边界并列入规则改进清单）：滑动窗口 MAD 或对长 run 降级为「持续运动」标注。

### 12.4 产物与复现

- 原始逐集数据：`reports/gait/cross_dataset_generalization.json`（episode ↔ 源 CSV 映射、逐 k 报警率、判读清单）
- 方法：映射重建公式与判读规则见本节 §12.1；全部本地 CPU，运行 <5 min

## 13. 光捕注入基准全量化：LAFAN1 77 段 × k 扫描

2026-11-21。目的：把基准从 8 段 × 5 试次扩到全库 77 段，并回答「k 的选择到底影响什么」。预注册四条假设与判读，跑前写死。

> 2026-12-06 更新：本节数字同样出自 12-03 之前的规则，换版后的重跑见 §13.6；§13.3 里 H2 的机制解释也在那里订正。下文保留作当时的记录。

### 13.1 口径

- 数据与规模：LAFAN1 全库 77 段 BVH × 5 trials = **385 次注入**（seed=0），四类缺陷随机注入（frame_drop / duplicate_stamp / joint_limit / drift），每次注入的地面真值逐条匹配
- k 扫描：`run_benchmark(mad_ks=(6, 8, 10, 12))`——一次注入、mad_jump 按 4 个 k 各评一轮；四类缺陷中只有 drift 的检出依赖 k（mad_jump 是它的检出规则），其余三类在各 k 下重复记录以保持矩阵形状
- 误报：未命中真值 **且** 底片基线解释不了的 finding（基线机制 = 同规则/同目标/帧距 ≤10 的底片自有 findings）
- 类别：文件名前导字母段（与校准表同口径），15 类全部覆盖
- 真值数（每个 k 相同）：frame_drop 77、duplicate_stamp 107、joint_limit 101、drift 100

### 13.2 结果

| 缺陷类型 | k=6 | k=8 | k=10 | k=12 | 旧 8 段口径 |
|---|---|---|---|---|---|
| duplicate_stamp | **1.000** | 1.000 | 1.000 | 1.000 | 1.0 |
| frame_drop | 0.9481 | 0.9481 | 0.9481 | 0.9481 | 1.0 |
| drift | 0.900 | 0.900 | 0.900 | 0.900 | 1.0 |
| joint_limit | **0.4158** | 0.3564 | 0.3069 | 0.3069 | 0.667 |
| precision（全部 k） | **1.000** | 1.000 | 1.000 | 1.000 | 1.0 |
| 误报（全部 k / 全 15 类） | 0 | 0 | 0 | 0 | 0 |

按类别分化（k=6，节选）：joint_limit 从 fight 0.667、jumps 0.625 一路降到 sprint / fightAndSports **0.0**、pushAndStumble 0.2、ground 0.33；drift 在 fightAndSports 0.5、fallAndGetUp 0.75，其余 0.8-1.0。

### 13.3 四条假设的判读

H1（块级缺陷查全 ≥95%）部分成立。duplicate_stamp 全类别 1.0；frame_drop 94.81%，差 0.2 个百分点的漏检**全部集中在 n=2 的最小注入**（2 帧漏检 4/12，n≥3 逐档 100%）——这是规则粒度的诚实边界：60Hz 下 2 帧 = 33ms，落在 timestamp_gaps 的容差边缘。这是缺陷幅度问题，与类别分化无关。

H2（drift 查全随 k 单调下降）拒绝。drift recall 在全部 k 下恒为 0.9：累积漂移（每帧 0.02-0.06 rad）终会越过任何 k 的阈值，检出与 k 无关。10 例漏检全部是后半段起始的长尾漂移，机制假设是：角度指标（2·acos(w)）有界且缠绕，大幅累积漂移会摊开全集分布、稀释 z（可由单集复注验证）。**这条拒绝修正了「k=6 查全优先」的表述**：在注入幅度（0.02-0.06 rad）范围内，查全与 k 无关；k 的真实权衡是基线 findings 体积（校准表已量化）对**更小幅度漂移**的灵敏度——本次注入未覆盖小漂移区间，留待 v2 注入幅度下探。

H3（joint_limit 按类别分化）确认。全库 0.4158，类别间 0.0-0.667：高动态类别（sprint、fightAndSports 0.0）里关节天然大角度，170° 粗探针的边界实锤，与 8 段口径的 0.667 相比，全库暴露了更完整的类别分化面。附带发现：joint_limit 的 recall 随 k 下降（0.4158→0.3069）——k=6 时 mad_jump 会在被注入关节的通道上交叉援助检出，k 升高后这层援助消失，只剩 170° 探针本身。

H4（FP 与校准表本底正相关）以最强形式成立。全部 385 次 × 4 个 k、15 个类别（含本底报警率最高的 fight 38‰/ground 46‰）——**误报为零**。基线解释机制在规模上成立：真实底片的自有动态全部被底片基线 findings 吸收，没有一个"无法解释"的告警。

### 13.4 对校准设计的净结论

实验二（§12）证明校准表需分域（高动态类别跨域偏差 14 倍），本节证明在 LAFAN1 域内，k 的选择不影响查全与误报——k 的实际作用是控制基线 findings 的产量（进入复核排序的量），而非检出能力。两条合并后的校准方法论：域内按类别排序（校准表），跨域需重建（分域），k 按复核容量选择而非查全选择。joint_limit 的类别分化（0.0-0.667）维持为 Tier2 限位表改进的立项依据。

### 13.5 产物

- 全量结果：`reports/gait/lafan1_benchmark_full.json`（385 trials，逐 trial 逐 k 的检出/FP/按段证据；FP 明细仅保留非零项）
- harness 改造：`benchmark_on_clip` 拆出 `_benchmark_on_clip_multi`（一次注入多 k 评测，单 k 行为不变）；`run_benchmark(mad_ks=...)` + 按类别聚合
- 复现：`run_benchmark(files, trials_per_file=5, seed=0, mad_ks=(6, 8, 10, 12))`，全量本地 CPU 32 min

### 13.6 换规则后重跑（2026-12-06）

规则在 12-03 修了三处（四元数双覆盖、根关节豁免、MAD 下限，45ec1fc）并换成滑动窗口局部 MAD（f66a9ad）之后，用 §13.5 的同一个调用重跑了一遍。385 次注入与 §13 逐条相同（同文件、同试次、同真值），下面的新旧数字可以逐例配对。§13.5 提到的同名 JSON 现在是这次的结果，`_provenance` 里有生成日期与规则版本，文件路径改成了仓库相对路径；11-21 的版本留在提交 deeb29d 里。

| 缺陷类型 | k=6 | k=8 | k=10 | k=12 | §13.2 的 k=6 → k=12 |
|---|---|---|---|---|---|
| duplicate_stamp | 1.000（107/107） | 1.000 | 1.000 | 1.000 | 1.000 |
| frame_drop | 0.948（73/77） | 0.948 | 0.948 | 0.948 | 0.948 |
| drift | 0.900（90/100） | 0.900 | 0.900 | 0.900 | 0.900 |
| joint_limit | 0.495（50/101） | 0.436（44/101） | 0.406（41/101） | 0.366（37/101） | 0.416 → 0.307 |
| precision | 0.989 | 0.999 | 1.000 | 1.000 | 1.000 |
| 误报（基线解释不了的 finding） | 8 | 1 | 0 | 0 | 0 |

时间戳两类和 drift 的查全与旧结果逐例相同，变的只有 joint_limit 和误报。四条假设按新结果重新判读如下。

H1 不变。frame_drop 的 4 例漏检都是只丢 2 帧的注入，n≥3 的 65 例全部检出。

H2 仍然拒绝，但 §13.3 给的机制解释要订正。drift 在四个 k 下都是 0.9，新旧漏检的是同一批 10 例。检出靠的是 `rule_bone_length_drift`：位置漂移把子树的骨长拉长，这条规则没有 k 参数；mad_jump 的输入是关节角通道，不参与。§13.3 说「角度指标有界且缠绕，大幅累积漂移会摊开全集分布、稀释 z」，把两条规则混在了一起。旁证是 3 个 LAFAN1 文件 36 例注入的对照：只用骨架规则命中 33 例，全规则也是 33 例。

这 10 例漏检来自基准自身的一个口径问题，与长尾漂移无关：10 例全部注入在 End Site 关节上。一部分末端骨段在 LAFAN1 里长度为 0（aiming2_subject2 的 32 根末端骨段里有 24 根），注入后前半段仍是 0，整段的中位长度就是 0，骨长规则按相对偏差算不了，跳过了这根骨。直接复现：对 aiming2_subject2 的 `LeftUpLegEnd` 注入漂移，该骨段片尾偏移 12 m，规则没有报它。起始位置早于一半的 End Site 漂移能检出（17/17），因为那时中位数已经是漂移后的长度。普通关节上的 66 例全部检出。

还要说明注入的幅度。偏移按「从片头算起的时间」线性增长，不是从注入起点算起，所以起始位置越靠后、片子越长，跳变越大：上面那例按 0.04 m/s 复现，在起始帧（全片 56% 处）一步就是 6.8 m。drift 的查全因此只说明大跳变能检出，小幅慢漂移没有被这次基准覆盖，这一点 §13.3 已经留给了 v2。

H3 仍然成立，数字变了，但 joint_limit 的查全要打折看。50/101（k=6）到 37/101（k=12）这组数字里混着自动命中：匹配规则是「finding 的目标等于注入关节就算命中」，不区分这条 finding 是不是干净底片本来就有的。逐例核对 101 例，k=6 的 50 例检出里有 27 例，注入关节的通道在干净底片上就被 mad_jump 报过，这条报警本身就足以构成命中；注入之后才出现的只有 23 例。四个 k 下自动命中是 27 / 24 / 18 / 14，注入导致的检出是 23 / 20 / 23 / 23。所以查全随 k 下降（50 → 37）来自自动命中随 k 减少（k 越高，底片上的 mad_jump 报警越少），不是 §13.3 说的「mad_jump 在被注入关节的通道上交叉援助检出」；注入导致的检出在这个基准上分辨不出 k 的差别。170° 探针在 101 个注入关节的干净底片上一帧都没报。按类别（k=6）从 dance 8/13、fallAndGetUp 3/4 到 fightAndSports 0/2、pushAndStumble 1/5，多数类别只有 2–13 例，类别之间的差别不宜过度解读。

与旧结果逐例配对，k=6 新增检出 16 例（手指 10、足部 5、肩 1），丢失 8 例。丢失的检出来自已修掉的缺陷，逐例核对过：

- 1 例（multipleActions1_subject1 的 LeftArm）：干净底片里就有 1 帧 w<0，旧规则把它算成 256.6° 的超限。给这个关节叠加 60°–120° 的 61 档旋转，旧口径的探针 61 档全报，现行探针只报 16 档。
- 2 例手指关节（LeftHandRing3、RightHandIndex2）：170° 探针在新旧口径下对 61 档叠加都不报，旧规则的检出只能来自没有下限的 mad_jump。
- 其余 5 例只在个别 k 下丢失。连同其他 k 下丢失的共 7 例，这些关节的通道在干净底片上本来就被旧版 mad_jump 报过，旧规则的「检出」是这条底片报警带出来的。

H4 要改写。k=10 和 k=12 误报为零；k=6 有 8 条，k=8 有 1 条，全部出现在丢帧注入的接缝处。k=6 的 8 条来自同一次注入（walk1_subject1 第 5 次试次，丢帧位置 4828–4834）：丢帧让相邻帧的角度出现突变，滑动窗口版的 mad_jump 对这种局部突变敏感，在 Spine 和手指通道上报了出来。但丢帧真值是片段级的（target=None），通道级的 finding 匹配不上；干净底片在同一位置也没有这些报警，基线解释不了，于是计为误报。按基准的定义它们确实是误报，但不是规则无中生有。旧规则没有这 9 条，是因为整集 MAD 对几帧的局部突变不敏感。

对校准设计的含义：在这个基准上，k 不影响时间戳类和 drift 的查全，也分辨不出 joint_limit 注入导致的检出（23 / 20 / 23 / 23）。k 能改变的是两样：底片上 mad_jump 报警的密度（校准表，15 类中位数从 k=6 的 2.66 降到 k=12 的 1.55/千），以及丢帧接缝处的连带误报（8 → 0）。所以「k=6 查全更高」的说法不成立，k 的取值应该按复核容量和可接受的连带误报来定，这与 §13.4「k 按复核容量选择而不是查全」的结论一致。匹配规则把底片固有的 finding 也算作命中，是基准 v2 要改的第四处。

### 12.5 补充：全库 69 集验证与两条分析错误订正（2026-11-21 同日）

§12.2 的 dance 判读基于随集发布的 18 episode。同日补做了**全库 69 集**（`1.14.Dance_and_Performance` 全部源 CSV）的验证：池化报警率 k=6/8/10/12 = **35.77 / 25.23 / 20.47 / 17.31——全部 k 落带内**（LAFAN1 dance 33.52→24.22）。逐集 k=6 分布 0-132.6‰（中位 30.66）：Stationary/Sadness 类近零，Curtain_Call/Medium_Jump 类超百。dance 的泛化结论从「随集 18 集样本」升级为「全库验证」。

provenance 核验：18 个容器 episode 与源 CSV 做了逐行值匹配（18/18 唯一子序列、零删行、float32 逐位一致）——容器是原始透传，未经清洗；18/69 的筛选标准未知（与 seed0 随机重建不符），不影响值级结论。jumps 对照组（subset）同样为 converter 直转原始数据。

两条被抓住的分析错误（记下防止复发）：①第一版全库统计把逐集「报警率」累加进了 flagged 桶（量纲错误），得出假象 1.34‰，池化必须 Σflagged/Σ(T×J)×1000；②归因时按自造通道名查错了列（dof9 = 索引 16 而非 9），差点把「双峰 MAD 放大」误判成「数据巨刺」。两条都是脱离 main.py 的临时脚本犯错——**实验脚本与主代码同等需要口径审查**。

### 12.6 换规则后重算（2026-12-06）

规则在 12-03 换成滑动窗口局部 MAD（f66a9ad）之后，按 §12.1 的同一口径重算了一遍，LAFAN1 带取同日重跑的校准表。计算脚本这次进了仓库：[tools/gait_cross_dataset.py](../tools/gait_cross_dataset.py)，复现命令写在它的模块说明里。重算前的 JSON（提交 26e83ac）留在 git 历史里。

先核实了两件事，再谈结果。

旧数字出自哪版规则：把脚本里的规则换回 12-03 之前的版本，旧 JSON 的 38 集逐集、逐 k 命中数全部一致，§12.5 的 35.77 / 25.23 / 20.47 / 17.31 也全部一致。所以本节和 §12.5 的数字产自没有 MAD 下限、也没有滑动窗口的那版规则；只加 MAD 下限（45ec1fc）时这些值最多动了两点五，变化几乎全部来自滑动窗口。

旧 JSON 的来源标注不可靠：§12.1 按采样脚本重建的 episode ↔ CSV 映射，在古典舞 18 集上与容器对不上，例如 ep0 是 1051 帧，所标 CSV 有 1495 帧。现在改为逐行值匹配（float32 逐位相等的连续子序列），38 集都匹配到唯一来源。18 集的真实来源都在 `1.14.6.Classical_Dance` 下，类别仍是 dance，§12.2 的池化值不受影响。

| 数据集 / 类别 | 集数 | k=6 | k=8 | k=10 | k=12 | LAFAN1 同类（k=6→12） | 判读 |
|---|---:|---:|---:|---:|---:|---|---|
| subset / dance | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 4.37 → 2.53 | out_below（全部 k） |
| classical_dance / dance | 18 | 0.06 | 0.04 | 0.03 | 0.02 | 4.37 → 2.53 | out_below（全部 k） |
| 舞蹈全库 / dance | 69 | 0.08 | 0.06 | 0.05 | 0.04 | 4.37 → 2.53 | out_below（全部 k） |
| subset / jumps | 10 | 0.45 | 0.23 | 0.14 | 0.08 | 2.75 → 1.55 | out_below（全部 k） |

subset 里其余类别（k=6）：Crawling 0.67、Weight_Carrying 0.00、Action_Sequences 0.00，对 LAFAN1 同类带同样全部 out_below；没有 LAFAN1 对应类别的 Daily_Life 0.19、Special_Population 0.01、Special_Occupation 0.02 只记不判。连同上表，28 项判读全部是 out_below。

逐集看，古典舞 18 集里 13 集在 k=6 零命中，舞蹈全库 69 集里 47 集零命中。命中最多的集是 Standing_High_Jump_00001（k=6 时 190 帧×关节，全集 4740 帧）。

结论变了。§12.3 发现 1 说 dance 在两个域的报警率几乎重合，LAFAN1 校准带可以跨域复用；重算后不成立：dance 从 in_band 变为 out_below，0.06 对带 [2.19, 6.56]，四个 k 都一样。两个域的报警率都降了，但降幅不同，LAFAN1 dance 降到原来的约 1/8（33.52 → 4.37），厂商数据降到接近零（36.75 → 0.06）。

这和发现 3 是一回事。旧规则的大部分报警来自「静态为主 + 局部运动」的双峰假象，两个域都被它抬高，于是在数值上凑到了一起。滑动窗口去掉这个假象之后（ep17 所在的 Action_Sequences 类从 135.4‰ 降到 0），剩下的是各域真实的逐帧本底：LAFAN1 是原始光捕，各类还有 0.66 到 4.37/千的本底；厂商管线做过平滑，几乎挑不出离群点。

对校准设计的含义有两条。

1. LAFAN1 校准带不能套到厂商重定向数据上，方向是带偏高：不会误杀厂商数据，但拿它衡量厂商数据没有分辨力，要用就得在目标域重新标定。
2. 本节开头的问题「120Hz 下 k 要不要折算」现在没有答案。发现 1 里「k 本身不用折算」的依据是 dance 落在带内，这个依据已经不成立；要回答它，得在厂商数据上做缺陷注入基准，这份数据目前没有。

---

## 14. B+ 等量对照：数据量 vs 数据内容（2026-11-29）

问题：A（最小修复，157 块 / 81,229 帧）比 B′（完整清洗，106 集 / 55,632 帧）多 45.9% 的帧。A 胜不能直接归因到「脏数据有信号」。

B+ 臂：106 个好集 + 51 块好集重复采样 = 157 块 / 81,229 帧，与 A 完全等量；唯一变量是那 51 块是「重复的好数据」而非「脏块」。构建用硬链接，零视频拷贝（`evaluation/kaggle_ab/build_bplus.py`）；训练 10000 步 ≈0.99 epoch（`train_bplus.py`），与 A 同参同 seed。

| 对比 | 差值 | SE | t | 判读 |
|---|---:|---:|---:|---|
| A − B′（完整清洗） | −0.0215 | 0.0033 | −6.57 | A 显著更低 |
| A − B+（等量对照） | −0.0207 | 0.0050 | −4.17 | A 显著更低 |
| B+ − B′（纯数据量） | −0.0009 | 0.0045 | −0.19 | 不可分辨 |
| 集级 A − B+（n=15） | −0.0210 | — | −2.24 | 仍显著，余量小 |

> 口径说明：上表为 B+ 同批三臂评测（320 窗）的结果；主实验里 A 与 B′ 单独配对为 −0.02094（t=−5.45，§4.4 论文口径），两者差异来自评测批次/配对口径，结论方向一致。

结论：B+ ≈ B′，数据量解释不成立；A 的优势约 95.9% 来自那 29 个「脏」集携带的独有信息。集级 cluster-robust 口径仍显著但余量变小，引用时需主动说明。复现产物：`artifacts/exports/bplus_out/eval_bplus_results.json`，出图 `make_bplus_figures.py`（5 张）。

---

## 15. 空间规则跨域实测：foot_skating 在真实 LAFAN1 上阈值迁移失败（2026-11-30）

问题：Tier 3 的三条空间规则（`compute_foot_contact` / `rule_foot_skating` / `rule_flight_phase`）此前只在合成干净 clip 与手工夹具上验证过，从未在真实底片上量过误报；§13 的注入基准把空间规则排除在外，而这个排除一直缺一个数字依据。

口径：LAFAN1 原始 BVH（`data/external/lafan1_resolved/extracted/bvh`），`scale=0.01`、`up_axis=y`、60fps（实测 59.9988）；足端锚点 `LeftToeBase/RightToeBase`；`rule_foot_skating` 其余参数取默认（`speed_max=0.4`）；walk 取 subject1 的 4 段（合计 54,600 帧），run/sprint 各 1 段作对照。

结果（告警帧占比 / 告警段数）：

| 底片 | 帧数 | h_max=0.05（现行默认） | h_max=0.03 | h_max=0.02 |
|---|---|---|---|---|
| walk1_subject1 | 15,679 | 28.01% / 572 | 5.20% / 202 | 0.41% / 28 |
| walk2_subject1 | 14,291 | 19.24% / 654 | 4.97% / 352 | 1.43% / 117 |
| walk3_subject1 | 14,795 | 21.37% / 600 | 5.35% / 309 | 0.62% / 57 |
| walk4_subject1 | 9,835 | 33.83% / 449 | 10.45% / 326 | 2.54% / 108 |
| run1_subject2 | 14,269 | 17.94% / 1,031 | — | — |
| sprint1_subject2 | 16,387 | 20.99% / 879 | — | — |

根因（两条，均可复现）：

1. 接触掩码把摆动相吞进来了。walk1_subject1 左脚在 `h_max=0.05` 下判「着地」12,744 帧，其水平速度 p90 = 1.364 m/s；同一只脚在 `|h| < 0.02` 的帧里速度 p50 = 0.006 m/s——真正踩地的帧很干净，问题出在 0.02~0.05 这段窗口里脚已经抬起来。
2. 地面参考取全片逐足最小值，而这段底片 261 秒、含多个 take，脚尖离地高度 p50 = 0.029 m；`h_max=0.05` 相当于把中位高度以上的整个摆动期都算成地面。

对照：`|h| < 0.01` 时 `speed > 0.4` 的帧占比 0.0% / 0.4%（左/右），`|h| < 0.02` 为 0.2% / 1.4%，`|h| < 0.05` 为 15.6% / 18.5%——误报几乎全部来自 0.02→0.05 这一段。

判读：

- 现行默认 `h_max=0.05` 是按 30fps 合成 clip 调的，跨到 60fps 真实底片上误报 19–34%，**不可用**；
- 收紧到 0.02 后降到 0.4–2.5%，但在 160–260 秒的长 take 上仍是每 2–10 秒一段告警，剩余部分未逐段核验，**不能当 precision 引用**；
- 这为 §13「空间规则不进基准」补上了理由：在错误的接触掩码上做接触类注入基准，得到的 recall 是自证——合成 clip 注入 0.6 m 横滑必然检出，而真实底片同时有 20% 帧误报；
- 锚点同样影响结论：用 `LeftFoot/RightFoot`（踝原点，离地约 0.06 m）时 `h_max=0.05` 反而判出 75%+ 接触率，踝原点不适合做接触锚点，应使用 toe。

边界（这段不能删）：本节只做测量与归因，规则未改：`h_max` 默认值仍是 0.05，tier3 测试与断言未动，`benchmark.py` 口径未动。修法候选（未实施）：接触检测改为局部滚动窗口地面参考（或按步态分段取地面）、`h_max` 按 fps 与动作类别分档；改动会触及 `test_gait_unit_tier3.py` 的断言，需要单独一轮 + 前后对比数字。

复现（无仓库改动）：

```python
from verticals.gait_unit.adapters import parse_bvh
from verticals.gait_unit.qc_rules.spatial_rules import rule_foot_skating

clip = parse_bvh("data/external/lafan1_resolved/extracted/bvh/walk1_subject1.bvh",
                 scale=0.01, up_axis="y")
for h in (0.02, 0.03, 0.05):
    f = rule_foot_skating(clip, ("LeftToeBase", "RightToeBase"), h_max=h, speed_max=0.4)
    print(h, sum(x["n_frames"] for x in f), sum(len(x["runs"]) for x in f))
```

---

## 16. 清洗修复验证：外部数据集补测（2026-12-07）

目的：用三份没参与调参的外部数据验证「v3.0 格式 / 点云 / 光捕」三条链路，并回归清洗器的子集视图与视频窗口逻辑。全部为只读质检，源数据未改动。

环境与 §0 相同：Windows 11 / Python 3.11.7 / 纯 CPU。

### 16.1 LeRobot v3.0：lerobot/aloha_mobile_cabinet

85 ep / 127,500 帧 / 50 fps / 3 相机，额外带旧数据没有的 `observation.effort`、`next.done` 字段。

| 项 | 结果 |
|---|---|
| 加载与数据集级审计 | 正常，数据集级问题 0 |
| episode 质检 | 85/85 keep，error / warning / info 全 0，health=clean |
| 点云阶段 | 未声明 `[N, D]` 特征，正确跳过 |
| 报告 | `outputs/verify_aloha_mobile/quality_report.json` |

本节暴露并修复了一个清洗缺陷：`--max_episodes 5` 搭配清洗时，`copy_untouched` 整份复制源目录，`info/stats` 却按子集重写，产物变成「info 5 集 / parquet 85 集 / 视频 127,500 帧」。修复后同一命令的产物为 5 集 / 7,500 行 / 7,500 帧 × 3 相机，四源一致。

### 16.2 点云：rishabhrj11/gym-xarm-pointcloud-v0

53 ep / 21,167 帧 / `observation.environment_state [512, 6]`，与 §2 的 50 集版本是不同分片。

| 项 | 结果 |
|---|---|
| episode 质检 | 39 keep / 14 review（`state_jump`，软规则）/ 0 drop |
| 点云质检 | 21,167 / 21,167 帧有效，8 条规则 0 命中，health=clean |
| 自动标定 | 工作空间 [-0.51, 0.09, 0.06] ~ [0.48, 0.64, 1.09]，离群半径 0.0629 m，场景尺度 1.146 m |
| 点云清洗 | noop，0 帧修复；parquet 仍为 `list<list<float>>`，schema 未破坏 |

产物：`outputs/verify_pc_v0/quality_report.json`、`pointcloud_report.json`。

### 16.3 光捕 BVH：EntVista/metrixel-cmu-mocap-clean

96 段 / 110,700 帧 / 38 关节 / 60 与 120 fps 混合，官方说明做过防滑处理。

| 规则 | 命中段数 | 涉及文件 | 最大证据 |
|---|---:|---:|---|
| joint_rotation_limit | 32 | 21 / 96 | 180°（cartwheel / jump 类） |
| foot_skating | 123 | 66 / 96 | 0.893 m/s（阈值 0.4） |
| flight_phase | 27 | 27 / 96 | 信息留痕，跳/跑腾空属动作本身 |
| timestamp_gaps / duplicates / bone_length_drift | 0 | 0 | — |
| 解析失败 | 0 | — | 退出码 6（有 findings，符合设计） |

报告：`reports/gait/metrixel_cmu_bvh_report.json`。足滑命中与「官方已防滑」的声明冲突，可能是接触相口径差异，也可能是残留；**本节不做定性结论**，需人工抽 2 段回放确认。

### 16.4 真实 v2.1：kuavo4_hotel_services 的 100% 缺视频

484 ep / 95,188 帧 / 声称 3 路相机。实测 `video_missing` 命中 484 / 484：两路腕部一个 mp4 都没有，前视也只有 156 个（应为 484）。按证据分流后走人工 override：

| 类别 | 集数 | 帧数 | 处置 |
|---|---:|---:|---|
| 三路相机全无视频 | 328 | 65,459 | drop |
| 仅缺腕部、前视存在 | 156 | 29,729 | keep，腕部声明由 cleaner 剔除 |

产物：156 ep / 29,729 帧 / 156 个前视 mp4，`verify ok=True`。报告 `outputs/verify_kuavo4/quality_report.json`，产物 `outputs/verify_kuavo4_keep156/cleaned_dataset`。

本节暴露并修复了第二个清洗缺陷：v2.x 的 meta 没有视频时间戳时 `video_location` 返回 `(0, -1)`，整文件物化把 `to_timestamp=-1` 原样写回，156 集全部 `video_span_mismatch`（跨度 -30 帧）。修复后窗口为 `0 ~ length / fps`，裁帧场景同步收窄。

### 16.5 结论与边界

- 三条链路在三份新数据上都按预期工作：v3.0 新字段不误报、点云干净、光捕能出 findings；
- 两个清洗缺陷均由补测暴露（全量视图假设、缺失时间戳），已修复并补 9 个回归测试，全量 514 passed；
- 边界：kuavo4 的 328 集被 drop 是「零视频」事实判断，不代表其动作质量；metrixel 的足滑命中未定性，不能当缺陷率引用。

---

## 17. MotionDecode 全量回放：G1 限位复核与滑移 / 穿透阈值实测（2026-12-15）

问题：Tier 2 的限位表是派生资产（`config/g1_29dof_limits.json`），从未与独立物理引擎对过账；Tier 3 的接触类规则依赖 URDF FK，而 §15 已证明接触锚点与 `h_max` 对 fps、锚点非常敏感。MotionDecode 导出只有 29 个关节角与根位姿、没有骨骼点，所以这次用 MuJoCo 独立算运动学，一次回答三件事：限位表对不对、数据撞不撞限位、滑移与穿透该定在哪。

口径：

- 模型：`tests/assets/g1_description/g1_29dof.urdf` 转 MJCF，只保留运动学树与一个自由基座，不带 STL、不带碰撞体；
- 脚底高度 = 踝关节原点 z − `sole_offset`（0.035 m，经验值，见边界）；
- 地面参考 `ground_ref` = 该片段脚底最低值的 1% 分位，每片段单独估计，不用固定 `z=0`；
- 接触判定：脚底高度 ≤ `ground_ref` + 0.02 m；滑移只在连续三帧都接触的中点计算，落地与离地那一帧不算（那一帧踝点本身在快速移动）；
- 样本：`data/chingmu_motiondecode/samples` 全部 521 条、2,050,355 帧、21 个顶层动作类别，8 进程回放。

结果（穿透为相对本片段地面的值，mm；滑移为接触期水平速度 m/s；"片段 p95" 指该片段内滑移的 95 分位）：

| 类别 | 片段 | 帧 | 穿透 p50 / max | 接触占比 p50 | 滑移中位 p50 | 片段 p95 中位 / p95 | 腾空 p50 |
|---|---:|---:|---|---:|---:|---|---:|
| 1.1 基础动作 | 22 | 73,140 | 1.0 / 8.7 | 74.8% | 0.015 | 0.124 / 0.281 | 24.5% |
| 1.2 状态转换 | 3 | 7,205 | 1.3 / 9.1 | 58.3% | 0.014 | 0.149 / 0.222 | 15.2% |
| 1.3 基本步态 | 8 | 12,522 | 1.6 / 8.4 | 56.5% | 0.012 | 0.228 / 0.398 | 30.0% |
| 1.4 受限步态 | 12 | 36,347 | 1.1 / 3.9 | 66.0% | 0.016 | 0.210 / 0.611 | 3.2% |
| 1.5 平衡控制 | 7 | 27,403 | 0.2 / 1.3 | 59.4% | 0.005 | 0.032 / 0.059 | 26.8% |
| 1.6 爬行 | 4 | 16,223 | 1.4 / 6.5 | 22.5% | 0.012 | 0.141 / 0.253 | 75.4% |
| 1.7 日常生活 | 55 | 212,321 | 0.4 / 4.5 | 89.4% | 0.005 | 0.040 / 0.629 | 0.0% |
| 1.8 社交互动 | 25 | 66,540 | 0.3 / 9.2 | 87.7% | 0.004 | 0.039 / 0.141 | 0.0% |
| 1.9 特殊职业 | 46 | 334,153 | 0.8 / 10.4 | 92.1% | 0.007 | 0.046 / 0.250 | 0.0% |
| 1.10 情绪与社交 | 46 | 185,738 | 0.6 / 6.3 | 95.6% | 0.005 | 0.040 / 0.227 | 0.0% |
| 1.11 特殊人群 | 39 | 263,429 | 1.0 / 10.7 | 72.2% | 0.010 | 0.066 / 0.348 | 2.3% |
| 1.12 动作序列 | 63 | 478,724 | 1.0 / 12.1 | 78.5% | 0.009 | 0.065 / 0.217 | 0.8% |
| 1.13 物体操作 | 23 | 77,413 | 0.3 / 22.1 | 85.0% | 0.007 | 0.047 / 0.129 | 2.3% |
| 1.14 舞蹈 | 69 | 66,414 | 0.2 / 25.7 | 90.0% | 0.007 | 0.149 / 0.512 | 0.0% |
| 2.1 环境交互 | 14 | 28,614 | 0.5 / 3.3 | 91.8% | 0.004 | 0.081 / 0.159 | 1.2% |
| 2.2 复杂地形 | 4 | 10,407 | 2.1 / 5.6 | 51.5% | 0.007 | 0.120 / 0.299 | 32.9% |
| 2.3 极端环境 | 20 | 29,163 | 0.8 / 41.9 | 73.4% | 0.005 | 0.098 / 0.579 | 19.5% |
| 2.4 对抗 | 12 | 26,186 | 0.2 / 9.7 | 76.8% | 0.010 | 0.145 / 0.403 | 5.0% |
| 3.1 负重搬运 | 4 | 13,781 | 2.4 / 6.4 | 64.3% | 0.013 | 0.336 / 0.870 | 5.4% |
| 3.2 环境操作 | 15 | 33,653 | 0.7 / 1.7 | 89.9% | 0.005 | 0.030 / 0.284 | 0.0% |
| 3.3 球类 | 29 | 50,030 | 0.6 / 15.8 | 84.1% | 0.008 | 0.148 / 0.532 | 4.8% |
| 4 武术 | 1 | 949 | 0.4 / 0.4 | 92.1% | 0.013 | 0.115 / 0.115 | 0.0% |
| 合计 | 521 | 2,050,355 | 0.6 / 41.9 | 81.0% | 0.007 | 0.071 / 0.443 | 0.6% |

判读一：限位表没问题，数据也不撞限位。

MuJoCo 编译出的 29 个铰链 range 与 `config/g1_29dof_limits.json` 逐项一致（|Δ| < 1e-6），521 条轨迹里 0 个通道越限。也就是说 Tier 2 的 `joint_limit` 在这个数据源上触发率接近 0，此前记录的 37–50% 召回短板不是表错、也不是规则漏判，而是"数据本身几乎不撞限位"——这条规则对恢复类动作的判别力需要另找证据，不能靠 MotionDecode 这批评测。

判读二：穿透阈值取 10 mm，预警取 6 mm。

片段级相对穿透 p50 = 0.6 mm、p90 = 3.3、p95 = 6.4、p99 = 11.8；超过 10 mm 的只有 10 条（1.9%），超过 20 mm 的 3 条，最大 41.9 mm 是后空翻（`EEI_Forward_Flip_With_Backflip`），其次是踢地 25.7 mm、拧螺丝 22.1 mm——都是真实动作，不是数据损坏。所以帧级 10 mm 报警（≈p99）不会大面积误杀，6 mm 留给 warning 抽查。

判读三：滑移阈值取 0.3 m/s，且要求持续帧数。

按"片段内滑移 p95 超过阈值"统计命中比例：

| 阈值 (m/s) | 命中片段 | 占比 |
|---:|---:|---:|
| 0.1 | 203 / 521 | 39.0% |
| 0.2 | 100 / 521 | 19.2% |
| 0.3 | 55 / 521 | 10.6% |
| 0.5 | 19 / 521 | 3.6% |

0.1 m/s 这种常见取值在这个数据源上会命中 39% 的片段，等于没有筛选力。取 0.3 并把要求改成"连续 ≥3 帧或占接触帧 ≥1%"，命中降到 10% 左右，剩下的确实都是问题项（带球 1.50、前空翻接后空翻 1.36、基本步态 1.11）。与 §15 的结论一致：接触类规则的阈值必须同时按 fps、动作类别和接触掩码一起定，单看速度阈值没有意义。

判读四：腾空必须按动作类别。

整体腾空占比 p50 只有 0.6%，但 111/521 片段腾空 >20%：爬行 75.4%、基本步态 30.0%、平衡控制 26.8%、复杂地形 32.9%。爬行时脚不着地是动作本身，`rule_flight_phase` 在这些类别上会成片误报。这条把"阈值按源重标"从数据源层面推进到动作类别层面。

判读五：世界原点系统性高出脚底 1–3 cm。

`ground_ref` 在 521 条里 517 条为负，中位 −16.9 mm（p5 −32.9、p95 −10.7），164 条超过 20 mm 且方向一致——是系统偏置不是噪声。两个来源：`sole_offset = 0.035` 给大了，或重定向产物里踝到脚底的距离本来就偏小。因此穿透规则不要用固定 `z=0`，按片段估计地面（或把 `sole_offset` 校准到约 0.018）后再比较。

边界：

- 只做运动学。模型没有碰撞体，穿透是"脚底高度与地面参考之差"，不是 MuJoCo 的接触求解结果；要接触力或接触深度得补 STL 或基本体。
- `sole_offset` 是假设值，整体偏大 17 mm 左右（判读五），换 G1 完整网格后应重新标定。
- 单片段滑移最大值含落地瞬间的剩余误差，判读只看中位与 p95，最大值仅用于挑样本回放。

复现（约 6 分钟，8 进程）：

```bash
python tools/mujoco_check_urdf.py --check-limits
python tools/mujoco_check_urdf.py --sweep data/chingmu_motiondecode/samples --workers 8 --json sweep.json
```
