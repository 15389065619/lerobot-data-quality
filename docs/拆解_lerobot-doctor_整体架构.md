# lerobot-doctor 整体架构拆解

> 拆解对象：PyPI `lerobot-doctor 0.2.0`（作者 jashshah999）
> 本机源码位置：`G:\pipeline-lab\.venv\Lib\site-packages\lerobot_doctor\`
> 规模：约 4100 行 Python，22 个文件（含 2 个空 `__init__.py`）
> 本文面向：想复用它的检查结论、或想在自己的质检流水线里对齐它的人

---

## 0. 先说结论

`lerobot-doctor` 是一个**数据集体检命令行工具**，不是训练工具，也不是数据管理平台。

它只做五件事：

| 它做什么 | 对应命令 |
|---|---|
| 检查数据集结构、数值、视频是否健康 | `check`（默认） |
| 自动修一些能从元数据推断出来的问题 | `fix` |
| 裁掉开头结尾机器人不动的空转帧 | `trim` |
| 给每一集打质量分，推荐删哪几集 | `score` |
| 判断这份数据能不能喂给某个策略训练 | `gate` |
| 判断几个数据集能不能合并、合并后有没有坏 | `merge-check` |

它**不回答**的问题：这段操作是不是成功、这条轨迹有没有学习价值、清洗后模型能涨多少点。这些属于语义判断，超出它的边界。

---

## 1. 用大白话理解它

把数据集想成一个刚做完采集体检的"人"：

- `check` 是**体检报告**：量身高体重（帧数、集数）、验血（NaN/Inf）、拍片（视频能不能解码）、问诊（关节是不是卡住了），最后给结论 PASS / WARN / FAIL。
- `fix` 是**小手术**：发现时间戳乱了就按帧率重排，索引断了就重新编号。所有手术都在原文件上直接动刀。
- `trim` 是**剪掉废话**：遥操作录像经常开头几秒人还没动、结尾几秒已经收手，这些"空转帧"会教模型学会"发呆"，所以裁掉。
- `score` 是**打分排名**：按动作平滑度、动作幅度覆盖、与其他集的相似度、长度是否合理，给每集 0-100 分，低分建议删。
- `gate` 是**入职体检**：不是"数据健不健康"，而是"这份数据能不能胜任 ACT / Diffusion / SmolVLA / Pi0 这份工作"。
- `merge-check` 是**婚前检查**：两个数据集要合并前，先看帧率、特征、shape、机器人型号对不对得上。

一句话记忆：**check 是诊断，其余五个是动作**。

---

## 2. 整体结构

### 2.1 一张图看懂

```mermaid
flowchart TD
    subgraph IN[输入层]
        A1[本地目录]
        A2[本地 .zip]
        A3[HF repo_id]
    end

    subgraph LOAD[dataset_loader.py 数据加载]
        L1[info.json 解析<br/>格式识别 v2/v3]
        L2[episode 元数据<br/>meta/episodes 或 episodes.jsonl]
        L3[逐帧数据<br/>data/*.parquet]
        L4[任务表 tasks]
    end

    DS[(LoadedDataset<br/>一次加载，全部检查共享)]

    subgraph CHECK[runner.py 调度]
        C1[11 个 check 函数<br/>每个返回 CheckResult]
    end

    subgraph OUT[report.py 输出]
        O1[终端 rich 报告]
        O2[JSON]
        O3[Markdown]
        O4[退出码 0/1]
    end

    subgraph ACT[动作类子命令]
        P1[fix 原地修复]
        P2[trim 裁空转帧]
        P3[score 打分删除建议]
        P4[gate 训练门禁]
        P5[merge-check 合并校验]
    end

    A1 --> LOAD
    A2 --> LOAD
    A3 --> LOAD
    LOAD --> DS
    DS --> C1 --> OUT
    DS --> ACT
```

### 2.2 文件地图

| 层 | 文件 | 职责 |
|---|---|---|
| 入口 | `cli.py` | 解析子命令，分发到各动作 |
| 加载 | `dataset_loader.py` | 三种输入统一读成 `LoadedDataset` |
| 调度 | `runner.py` | 检查注册表、严重度模型、结果聚合 |
| 规则 | `checks/` 下 11 个文件 | 每个文件一项检查 |
| 输出 | `report.py` | 终端 / JSON / Markdown 三种格式 |
| 动作 | `fix.py`、`trim.py`、`score.py`、`gate.py`、`merge_check.py` | 直接读写 parquet |
| 元信息 | `__init__.py` | 只有一行版本号 `0.2.0` |

注意：**动作类命令和 `check` 之间没有强依赖**。`fix` / `trim` / `score` 各自重新读一遍 parquet，不读 `check` 的报告。这意味着"检查完再修"不是同一次运行里的闭环，而是两条独立路径。

---

## 3. 一次 `check` 的完整执行流程

### 3.1 六步链路

```text
第 1 步  cli.main
         argparse 解析；如果不带子命令，就把第一个参数当数据集路径，自动补 "check"
         例：lerobot-doctor ./demo_dataset  等价于  lerobot-doctor check ./demo_dataset

第 2 步  _load_dataset_or_exit
         调 load_dataset()，失败直接 exit 1

第 3 步  load_dataset
         本地目录 → load_local
         本地文件 → load_archive（只支持 .zip）
         其他     → 当成 HF repo_id 去下载

第 4 步  load_local
         meta/info.json      → DatasetInfo
         meta/episodes/**    → 每集的长度等元数据
         data/**/*.parquet   → 每一集的全部帧（重点：一次性全读进内存）
         meta/tasks.*        → 任务表

第 5 步  run_checks
         按固定顺序遍历 11 个检查函数，每个函数接收同一个 LoadedDataset，
         返回自己的 CheckResult（包含多条消息）

第 6 步  输出
         普通模式：rich 彩色终端报告（装了 rich 才彩色）
         --json：打印 JSON 到 stdout
         --markdown PATH：额外写一份 Markdown 文件
         --ci：打印 JSON + 摘要到 stderr，并按 --fail-on 决定退出码
```

### 3.2 一个容易忽略的细节

`--ci` 模式和非 `--ci` 模式下，**退出码语义不同**：

| 场景 | 退出码 |
|---|---|
| 普通模式，总体 FAIL | 1 |
| 普通模式，总体 WARN | 0 |
| `--ci --fail-on=fail`，总体 FAIL | 1 |
| `--ci --fail-on=warn`，总体 WARN 或 FAIL | 1 |
| `--ci`，总体 PASS | 0 |

也就是说，只有带 `--ci` 时才能把"警告"当成失败拦住流水线。不带 `--ci` 时 WARN 不会让 CI 红。

---

## 4. 数据加载层：`LoadedDataset` 里到底有什么

### 4.1 四个核心字段

| 字段 | 大白话 | 谁在用 |
|---|---|---|
| `info` | info.json 解析后的对象：帧率、总集数、总帧数、特征列表、文件路径模板 | 几乎所有检查 |
| `episodes_meta` | 每集的"户口本"：episode_index、长度 length，以及原始一行所有列 | 视频检查、集数核对 |
| `episodes_data` | 每一集的**全部帧数据**，按列存成 numpy 数组 | 数值类检查 |
| `tasks` | 任务描述表（一句话指令 → 编号） | 元数据检查 |

### 4.2 v2 和 v3 怎么区分

先看 `info.json` 里的 `codebase_version` 是不是以 `v3` / `v2` 开头；看不出来就靠目录结构猜：

- 有 `meta/episodes/` 目录 → v3
- 有 `meta/episodes.jsonl` → v2
- 有 `data/**/file-*.parquet` → v3
- 有 `data/**/episode_*.parquet` → v2

为什么这么判断：v3 把多个 episode 合并存进同一个 `file-xxx.parquet`，元数据也合并成 parquet 分片；v2.1 是"一集一个文件"。

### 4.3 远程数据集怎么只下一部分

带 `--max-episodes N` 时，它不整仓下载，而是分三步：

1. 先拉所有小的 meta 文件（info.json、stats.json、tasks）；
2. 逐个读 `meta/episodes` 分片，找出前 N 集分别落在哪个 `data/chunk-x/file-y.parquet`，够了就停；
3. 只下载这些 parquet。

这是它唯一像"工程优化"的地方，目的是避免拉 `lerobot/droid_1.0.1` 这种几百 GB 的仓库。

### 4.4 zip 输入的安全处理

解压前会检查每个成员路径：拒绝绝对路径、拒绝包含 `..` 的路径，防止"压缩包路径穿越"（恶意 zip 把文件写到系统目录）。只提取最浅层的 `meta/info.json` 所在的那个根目录，避免压缩包里带一堆无关文件。

### 4.5 必须知道的代价

`load_episode_data` 对每个 parquet 都执行 `pyarrow.parquet.read_table(整文件)`，然后把所有 episode 的所有列留在内存里。`--max-episodes` 只是"少收集几集"，**文件本身还是整个读进来**。所以单分片特别大的 v3 数据集，内存压力并不会因为抽样而下降。

---

## 5. 检查框架：三档严重度和"只能升不能降"

### 5.1 三档语义

| 级别 | 含义 | 使用者的动作 |
|---|---|---|
| PASS | 这一项没问题 | 不用管 |
| WARN | 可能有问题，但不足以判死 | 人看一眼 |
| FAIL | 明确坏了，或者无法判断 | 必须修 |

### 5.2 结果是怎么升级的

每个检查返回一个 `CheckResult`，里面有一个总体级别 + 一串消息。加消息时级别只会变坏、不会变好：

- 调 `pass_()`：只追加消息，不改级别；
- 调 `warn()`：**只有当前还是 PASS 时才升到 WARN**（已经是 FAIL 就不会被降回来）；
- 调 `fail()`：直接设为 FAIL。

这个设计的含义：一个检查里只要出现一条 FAIL，整项就是 FAIL；后面再补多少条"其实没问题"也翻不了案。

### 5.3 整份报告怎么汇总

`overall_severity`：任一检查 FAIL → 整体 FAIL；否则任一 WARN → 整体 WARN；否则 PASS。

### 5.4 为什么用"消息累加"而不是"抛异常"

因为一次体检要把问题**尽量全地报出来**，而不是遇到第一个问题就中断。所以每个检查内部都是"发现问题 → 记一条消息 → 继续查"。代价是：检查函数里不会因为某个字段缺失就提前退出，导致很多分支需要自己判断"数据够不够查"。

---

## 6. 11 项检查逐个拆

> 统一格式：**看什么 → 怎么判 → 报什么级别 → 容易误报的地方**

### 6.1 Metadata & Format Compliance（元数据与格式）

- **看什么**：info.json 能不能读、格式版本、必需字段、data 目录、episode 元数据、任务表、总帧数/总集数与实际是否一致、声明的特征列在数据里存不存在。
- **怎么判**：缺必需字段、缺 data、总集数对不上 → FAIL；版本不是 v2/v3 → WARN；视频特征不在 parquet 里属于正常现象，跳过。
- **关键细节**：只有**没抽样且加载了全部 episode** 时，才核对总帧数。抽样模式下"总集数核对"被跳过，并记一条 PASS 消息。
- **误报点**：抽样时报告看起来是 `[PASS] Metadata`，其实这一项没真正查。

### 6.2 Temporal Consistency（时间轴）

- **看什么**：每集 timestamp 是否递增、相邻间隔是否约等于 1/fps、`frame_index` 是否从 0 连续、episode 编号有没有缺口、全局 `index` 是否连续。
- **怎么判**：间隔超过 1.5 倍帧间隔算"丢帧"；平均间隔偏离超过 10% 算帧率不符；`frame_index` 不是 0..n-1 就算错位。全部 WARN。
- **误报点**：真实采集里偶尔丢一两帧是常态，它会把每个 gap 都数出来但只给 WARN，不会 FAIL。

### 6.3 Action Quality（动作质量）

- **看什么**：action 列（没有显式 action 列时，除索引列外的所有数值列）的 NaN/Inf、贴边、冻结、跳变。
- **怎么判**：
  - NaN/Inf → FAIL；
  - 某一维 >99% 的值等于最小值或最大值 → 判"裁剪"FAIL；>50% → WARN；
  - 一集里连续相同的动作帧占比 ≥5% → WARN（"冻结"）；
  - 跳变：用**全体 episode 的差分标准差**做基准，某帧在各维平均 z 分数 >8 → WARN。
- **设计亮点**：跳变阈值是唯一"自适应"的地方——先算整个数据集的差分波动，再用它当尺子，避免不同机器人量纲不同导致固定阈值失效。
- **误报点**：夹爪长时间保持一个值会被算成"冻结"；快速换向的动作会被算成"跳变"。

### 6.4 Video Integrity（视频完整性）

- **看什么**：info.json 里声明为 `video` 的特征、视频文件是否存在、首帧能否解码、fps、分辨率、物理文件帧数与它承载的 episode 帧数之和是否对得上。
- **怎么判**：文件缺失或解码失败 → FAIL；fps 差 >1、分辨率不符、帧数差 >2 → WARN。
- **性能取舍**：最多只深查前 20 个物理视频文件；帧数优先读容器元数据，元数据为 0 才逐帧解码数一遍。
- **误报点**：v3 一个 mp4 里拼了多集，代码会把该文件承载的所有 episode 长度**相加**再比，这个算法是对的；但如果 meta 长度本身是错的，会连累视频检查报错。

### 6.5 Data Distribution（数据分布）

- **看什么**：每列每维的方差、极端离群值、stats.json 里的特征名是否覆盖数据列。
- **怎么判**：零方差 → WARN；单值偏离均值 >10σ → WARN；data 里有但 stats.json 没有的特征 → WARN；没有 stats.json → WARN。
- **误报点**：二值信号（`next.done` 这类）被显式排除，但其他稀疏列仍可能报离群。

### 6.6 Episode Health（每集健康度）

- **看什么**：长度分布（最小/最大/均值/中位数/标准差）、过短集、单帧集、空集、长度方差、长度离群、chunk_size 兼容性、与 meta 的 length 是否一致、任务分布是否失衡。
- **怎么判**：单帧或空集 → FAIL；data 实际长度 ≠ meta length → FAIL；短于 1 秒 → WARN；长度标准差/均值 >1 → WARN；某任务集数是另一任务的 10 倍以上 → WARN。
- **误报点**："短于 1 秒"对某些快速操作任务并不算问题。

### 6.7 Feature Consistency（跨集特征一致性）

- **看什么**：以第 0 集为基准，比较其他集的列集合、每列的形状、dtype；同一集内部各帧形状是否一致。
- **怎么判**：缺列或形状不一致 → FAIL；多列或 dtype 不一致 → WARN。
- **误报点**：如果第 0 集本身就是脏的，整项基准就是错的。这个检查假设"第一集代表正确格式"。

### 6.8 Training Readiness（训练可用性）

- **看什么**：有没有 action、state、图像特征；stats.json 是否可用于归一化；action 维数是否异常；最短集能否支持常见预测窗口。
- **怎么判**：没有 action → FAIL 并直接返回；stats.json 缺失或没有 action 统计 → WARN；某维 std 为 0（归一化会除零）→ WARN；action 维数 >20 → WARN；最短集撑不起常见预测窗口 → WARN（实际只对 1/10/16 步这类短窗口告警，更长窗口不报）。
- **误报点**：只做"配置级"检查，不真的加载模型，也不检查图像尺寸是否匹配网络输入。

### 6.9 Anomaly Detection（异常检测）

- **看什么**：四类——
  1. **卡死执行器**：某集某维 >80% 的帧值不变化，且在 >80% 的集上都这样；
  2. **近重复集**：用"首尾各最多 10 帧展平后的前 20 个数值 + 总长度"做指纹，两两比对是否完全相同；
  3. **分布漂移**：前 1/4 集 vs 后 1/4 集的均值差 >3σ（至少 10 集才查）；
  4. **恒定观测**：某维在所有集上都不变（传感器坏了）。
- **怎么判**：全部 WARN。
- **误报点**：夹爪在某些任务里本来就长期不动；指纹只取首尾，中间完全不同也会被当成重复（不过它只做"完全相同"判断，方向偏保守）。

### 6.10 Portability（可移植性）

- **看什么**：数据集体积、`data_path` / `video_path` 是不是绝对路径、有没有符号链接、文件是否可读、`data/` 里有没有非 parquet 文件、单文件是否 >5GB、路径是不是模板。
- **怎么判**：绝对路径或不可读 → FAIL；体积大、有符号链接、单文件过大、路径不是模板 → WARN。
- **性能代价**：为了统计体积、链接、权限、大文件，对整个目录递归遍历了四遍。大集上这一项可能比规则计算还慢。

### 6.11 Per-Episode Summary（逐集汇总）

- **看什么**：把短集、时间戳乱、丢帧、NaN/Inf、动作冻结、动作跳变按集汇总，每集给一句"为什么可疑"。
- **怎么判**：全部 WARN；最多打印 20 集。
- **用途**：这是最接近"可执行的删除清单"的检查，但它只给理由，不给最终处置。

### 6.12 一张总表

| 检查 | 级别上限 | 核心输入 | 有人味的短板 |
|---|---|---|---|
| Metadata | FAIL | info.json + 行数 | 抽样时假通过 |
| Temporal | WARN | timestamp / frame_index | 只报不修 |
| Action Quality | FAIL | action 列 | 冻结/跳变靠经验阈值 |
| Video | FAIL | mp4 容器 | 只深查前 20 个 |
| Distribution | WARN | 所有数值列 | 固定 σ 阈值 |
| Episode Health | FAIL | 长度统计 | 短集阈值单一 |
| Consistency | FAIL | 第 0 集做基准 | 基准脏则全错 |
| Training | FAIL | features + stats.json | 不看图像尺寸/模型 |
| Anomaly | WARN | 动作/状态序列 | 恒定维在正常任务里也常见 |
| Portability | FAIL | 文件系统 | 四遍全目录遍历，慢 |
| Per-Episode | WARN | 汇总前几项 | 只给理由不给结论 |

---

## 7. 五个动作类子命令

### 7.1 `fix` —— 原地修复

| 修复项 | 做什么 | 风险 |
|---|---|---|
| `metadata` | 按 data 实际行数重算 `total_episodes` / `total_frames` | 只在 info.json 层面改，不碰数据 |
| `reindex` | 把每个 episode 的 `frame_index` 重建为 0..n-1 | 直接重写 parquet |
| `timestamps` | 按 `第几帧 × 1/fps` 重生成 timestamp | 会抹掉真实的采集抖动信息 |
| `nan` | 对 NaN/Inf 做线性插值，全 NaN 则填 0 | 只处理一维列，v3 的多维 action 会被静默跳过 |
| `episodes` | 按 data 实际长度重写 `meta/episodes` | 会覆盖原有的视频时间窗等附加列 |

三个必须知道的事实：

1. **所有修改都是原地写回** `data/*.parquet` 或 `meta/*`，没有"输出到新目录"的选项。
2. **`backup` 只备份 `meta/`**，被改动的 `data/` 不在备份里。误用后无法回滚数值。
3. `--dry-run` 只打印"将要改什么"，不改文件，建议第一次必开。

### 7.2 `trim` —— 裁空转帧

逻辑：算每帧动作变化幅度，低于阈值算"不活跃"；找到第一个和最后一个活跃帧，中间的保留，两头的裁掉；如果活跃帧少于 `--min-active`（默认 10），整集删掉。

三个限制：

- 只处理**一维** action 列。v3 里 action 通常是定长列表，转换后是二维，会被整列跳过 → **`actions` 为空 → 整集原样保留**，表面上"成功"，实际什么都没裁。
- 直接 `take` 行再写回，视频文件不会跟着裁，所以裁完的 parquet 和视频窗口可能不再对齐。
- 裁完会调用 `fix` 内部的元数据更新函数，但不是完整的一致性修复。

### 7.3 `score` —— 打分与删除建议

四个维度：

| 维度 | 算法 | 直觉 |
|---|---|---|
| 平滑度 | 动作二阶差分均值（jerk），`100 × e^(-30×jerk)` | 越抖越低分 |
| 覆盖度 | 各维标准差的均值 × 200，再扣零方差维 | 动作幅度越丰富越高分 |
| 一致性 | 与全体平均动作的 z 距离，`100 × e^(-z)` | 越像同类越高分 |
| 长度 | 与中位长度的比值，过短/过长都扣 | 太短没用，太长多半有空转 |

总分 = 0.3×平滑 + 0.25×覆盖 + 0.25×一致性 + 0.2×长度；低于 `--drop-threshold`（默认 30）或比平均低 2 个标准差以上 → 标记 `is_outlier`，进 `recommended_drops`。

**三个使用限制**：

1. 结果只打到终端（`--json` 也是打到屏幕），没有输出文件参数，需要自己重定向。
2. 多 parquet 分片的数据集上，内部按文件循环时行号会串，分数不可靠。v3 多分片是常态，所以这个推荐列表只能当弱信号。
3. 没有处置状态，也不问人工，纯一次性建议。

### 7.4 `gate` —— 训练门禁

按策略读一份内置配置（chunk_size、是否需要图像/动作/语言、最少集数、最短长度），然后检查：

- 有没有图像特征（靠特征名里是否含 `image` / `pixel` 判断，**不看 dtype**）；
- 有没有 action；
- 集数是否达到推荐下限；
- 短集比例是否过高（>50% 直接 BLOCK，>10% 警告）；
- action 是否有 NaN/Inf、是否大量贴边；
- stats.json 里有没有零 std 维（会导致归一化产生 NaN）。

退出码：有 blocker 就 1，适合放在训练脚本前面当闸门。

### 7.5 `merge-check` —— 合并校验

合并前：比 fps（不同直接 FAIL）、比特征集合、比同名字段的 shape（不同 FAIL）和 dtype（不同 WARN）、比机器人型号和 codebase 版本。

合并后（`--post-merge`）：检查 episode 编号有没有断档、info.json 声明的总集数/总帧数与实际是否一致、每集 meta length 与 data 行数是否一致，并给出"用 `fix --fixes reindex` / `fix --fixes metadata` 修"的建议。

---

## 8. 关键设计取舍

### 8.1 为什么用规则引擎，不上模型

三个原因：**确定性**（同数据同配置，结论逐字可复现，方便 diff 和追责）、**成本**（纯 CPU，分钟级，能塞进每次采集后的日常流程）、**零冷启动**（换机器人不用重新训练检测器）。

代价是：规则只能判断"数据是否健全"，判断不了"这段操作是否成功"。这就是它需要人工看 WARN 的原因。

### 8.2 为什么大多数阈值写死

只有 action 跳变用了"全体数据集的差分标准差"做自适应。其余如 8σ、10σ、3σ、1.5 倍帧间隔、99% 贴边全是固定值。好处是简单可解释，坏处是换采样率、换机型就会集体误报。这也解释了为什么社区里的同类工具都在往"按机器人型号覆盖阈值"走。

### 8.3 为什么抽样时把检查记成 PASS

`--max-episodes` 是用户主动要求抽样的。如果抽样时"总集数对不上"也报 FAIL，CI 里每次抽样都会红。它的定位是 CI gate，所以选择"抽样下无法判断的项算通过"。这对 gate 合理；但如果把报告当最终结论用，就会高估数据质量。

### 8.4 为什么修复是原地写

作者的目标场景是"这份数据就是我的，改完继续用"，所以 `fix` / `trim` 直接改源文件，配一个只含 `meta/` 的备份。如果你需要"源数据只读、产物独立、事后能回答原始长什么样"，这套模型不适用。

### 8.5 为什么没有状态

整个包没有 episode 级处置状态、没有人工裁决回灌、没有增量缓存。每次运行都是无状态的"看一眼"。这让它容易接 CI，也让它无法承担"治理闭环"的角色。

---

## 9. 已知缺陷与坑（基于 0.2.0 源码核实）

| # | 问题 | 位置 | 影响 | 建议 |
|---|---|---|---|---|
| 1 | 加载是全量读，抽样不省内存 | `dataset_loader.load_episode_data` | 单个超大分片可能 OOM | 大集先按分片拆小，或改用流式工具 |
| 2 | 抽样时总集数检查记 PASS | `checks/metadata.py` | 报告显示 Metadata 通过，实际没查 | 看报告时要确认是否带了 `--max-episodes` |
| 3 | `fix --fixes nan` 只处理一维列 | `fix.py` 的 `_fix_nan_values` | v3 的多维 action 里的 NaN 不会被修 | 多维列需自己写修复 |
| 4 | `trim` 只处理一维 action | `trim.py` 的 action 提取 | 多维时静默不裁任何帧 | 若输出 "trimmed 0" 属预期缺陷 |
| 5 | `score` 多文件时行号串位 | `score.py` 的 `_load_episodes` | 多分片数据集的推荐删除不可信 | 只对单文件数据集采信 `score` |
| 6 | 备份只含 `meta/` | `fix.py` 备份逻辑 | 改坏 `data/` 无法回滚 | 自己先全量备份或先 `--dry-run` |
| 7 | `gate` 靠列名判断图像 | `gate.py` 的 `has_images` | 特征命名不规范会误判 | 用前先确认 info.json 里的特征名 |
| 8 | 视频只深查前 20 个文件 | `checks/videos.py` | 第 21 个之后的坏视频不报 | 大集需分批或自己补查 |
| 9 | Portability 四遍全目录遍历 | `checks/portability.py` | 大集上这项可能最慢 | 大集加 `--checks` 排除该项 |
| 10 | 无处置状态、无回灌、无增量 | 全仓 | 无法做治理闭环 | 交给下游处置系统 |

---

## 10. 它和"处置闭环"型工具的分工

| 维度 | lerobot-doctor | 处置闭环型（如本仓 lerobot-data-quality） |
|---|---|---|
| 角色 | 巡检 + CI gate | 诊断 → 复核 → 回灌 → 导出 |
| 严重度 | PASS / WARN / FAIL 三档 | keep / repair / review / drop 四档 |
| 判不准的样本 | 归入 WARN，交给使用者看 | 进复核队列 CSV，带证据回灌 |
| 人工裁决 | 无持久化 | `--overrides` 回灌，结论可复用 |
| 修复 | 原地改，备份只有 meta | 源只读，产物独立，全程留痕 |
| 增量 | 无 | manifest 复用 |
| 输出 | 终端 / JSON / Markdown | JSON + CSV + 清洗产物 + 图表 |

**对接方式**：把它的 `check` 当"第一道巡检"，把它的 `FAIL` 当"必须处理"，把 `WARN` 当"待复核"。它的 `score` 输出的 `recommended_drops` 只能当弱信号，**必须经过本地护栏（例如角度卷绕类的软规则白名单）才能执行删除**，不要直接删。

---

## 11. 上手速查

### 11.1 安装与运行

```powershell
# 已装在 G:\pipeline-lab\.venv，直接用该环境
G:\pipeline-lab\.venv\Scripts\lerobot-doctor.exe check g:\Lerobot\demo_dataset -v

# 只看某几项
G:\pipeline-lab\.venv\Scripts\lerobot-doctor.exe check g:\Lerobot\demo_dataset `
    --checks metadata,temporal,actions

# 只查前 20 集并输出 Markdown
G:\pipeline-lab\.venv\Scripts\lerobot-doctor.exe check demo_dataset `
    --max-episodes 20 --markdown report.md

# CI 模式：警告也拦
G:\pipeline-lab\.venv\Scripts\lerobot-doctor.exe check demo_dataset --ci --fail-on=warn
```

### 11.2 动作命令的安全用法

```powershell
# 先看会改什么，不改文件
lerobot-doctor fix demo_dataset --dry-run
lerobot-doctor trim demo_dataset --dry-run

# 打分（结果在屏幕，自己重定向）
lerobot-doctor score demo_dataset --json > scores.json

# 训练门禁
lerobot-doctor gate demo_dataset --policy act

# 合并前检查
lerobot-doctor merge-check ds1 ds2

# 合并后体检
lerobot-doctor merge-check merged --post-merge
```

### 11.3 报告怎么读

1. 先看 Summary 的 FAIL 数量，再看每条 FAIL 具体属于哪一项；
2. WARN 最多的是哪几类，判断是"数据问题"还是"阈值不适合这台机器人"；
3. 如果带了 `--max-episodes`，要意识到 Metadata / Episode Health 的结论可能不完整；
4. 末尾的 "Suggested fixes" 是代码片段，不是自动执行的建议，复制前要看清它改哪个文件。

---

## 12. 术语速查

| 术语 | 大白话 |
|---|---|
| parquet | 一种列式存储文件，机器人数据集把每一帧存成一行 |
| episode | 一条完整的操作演示（从开始到结束） |
| chunk / file | v3 把很多集拼进一个文件，chunk 是大目录，file 是具体分片 |
| stats.json | 预先算好的每个特征的均值/标准差，训练时做归一化用 |
| 归一化 | 把不同量纲的数值缩放到同一尺度；std=0 时会除零 |
| z-score | 偏离均值多少个标准差，越大越异常 |
| jerk | 加速度的变化率，越大动作越"顿" |
| HF repo_id | HuggingFace 上的数据集标识，形如 `用户名/数据集名` |
| gate | 训练前的闸门，不通过就不让开始训练 |

---

*本文依据 0.2.0 源码核实，行号与实现细节以安装目录下的实际文件为准。*
