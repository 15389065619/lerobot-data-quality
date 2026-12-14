# 先读这一页

如果你只读一篇文档，读这篇。它只讲主干：**输入是什么、中间谁做了决定、输出是什么**。
其余文档是参考书——用到再查，不需要通读。

> 范围：本项目做机器人数据的**质检、处置、清洗与回流记账**，不含训练、仿真和真机控制。

---

## 1. 一句话

把「一堆刚采回来、可能有坏帧/断轨/时间戳错乱的数据集」，变成「能直接喂给训练的干净数据集 + 一份可追溯的处置账」。

## 2. 只有五个概念

| 概念 | 含义 | 落在哪 |
|---|---|---|
| 数据集 | 一个 LeRobot 格式目录，含 `meta/`、`data/`、`videos/` | 输入路径 `--dataset_path` |
| 检查 | 一组只读规则，按 episode 找出具体问题码 | `pipeline/validator/` |
| 处置 | 给每个 episode 一个结论：keep / repair / review / drop | `pipeline/policy.py` |
| 清洗 | 只有这一步会写盘，产出新的干净数据集 | `pipeline/cleaner/` |
| 记账 | 报告、复核队列、数据卡片、版本快照、回流 ledger | `reporter.py` / `card.py` / `versions.py` / `ingest.py` |

记住一句话：**前面全都只读，只有 cleaner 有写权限。**

## 3. 一次运行发生了什么

`python main.py --dataset_path <数据集> --output_dir <输出目录>` 的固定顺序：

| 步 | 模块 | 做什么 | 你去哪看结果 |
|---|---|---|---|
| 1 | `loader.py` | 读 `meta/info.json`、episodes 表、parquet、视频；对齐 episode 编号 | 日志里的 episode/帧数 |
| 2 | `validator/` | 跑规则，给每个 episode 记 `reasons`（问题码）和 `severity` | `intermediate/` 中间结果 |
| 3 | `policy.py` | 按七级瀑布把问题码翻译成四档处置 | `intermediate/03_dispositions.json` |
| 4 | `reporter.py` | 汇总成报告 + 复核队列 + 图表 | `quality_report.json`、`review_queue.csv` |
| 5 | `cleaner/`（可选） | 按处置真正裁剪/拆分/重建，写出干净数据集 | `cleaned_dataset/` |
| 6 | `card.py`（可选） | 从报告生成人类可读的数据卡片 | `DATASET_CARD.md` |
| 7 | `versions.py`（可选） | 给数据集拍内容寻址快照，可 diff、可回滚 | `.lrdq/` |
| 8 | `ingest.py`（可选） | 批量接入新采集数据，写 ledger 与飞轮报告 | `ingest_ledger.jsonl` |

## 4. 唯一的判断逻辑：七级瀑布

`policy.py` 的 `_decide_one` 不是打分，是**按顺序逐条短路**，命中即返回：

1. 没有任何问题码 → **keep**
2. 只有首尾的 NaN 帧且都能裁 → **repair**（裁帧）
3. 命中硬损坏码且 severity=error → **drop**
   - 例外：meta 多段、段长与物理断帧点逐段吻合 → 改判 **repair**（按 meta 拆分）
4. 纯结构损坏：按 meta 拆分 → 收窄视频窗口 → 用 frame_index/fps 重建时间轴 → **repair**
5. 只有 info 级问题 → **keep**（仅记录，不影响可用性）
6. 只命中「软规则」→ **review**（软规则即使被配置成 error 也绝不自动删）
7. 剩余情况：error → **drop**；warning → **review**（`--on-review drop` 时改判 drop）

人工结论不是瀑布的一级：`--overrides` 在决策**之后**覆盖结果，并把该条的 `source` 标成 `override`。

四档语义：

| 处置 | 能不能直接用 | 谁来决定 |
|---|---|---|
| keep | 能 | 规则 |
| repair | 清洗后能 | 规则（自动修复） |
| review | 不确定 | 人，回填 `reviewer_disposition` |
| drop | 不能 | 规则（硬损坏） |

## 5. 最重要的三个产物

| 文件 | 用途 | 先看什么 |
|---|---|---|
| `quality_report.json` | 全量结论 | `summary.disposition` 四档数量、`summary.severity`、`recommendations` |
| `review_queue.csv` | 待人工裁决的清单 | `episode_index`、`reasons`、`recommended_action`；回填 `reviewer_disposition` 后当 `--overrides` 传回 |
| `intermediate/03_dispositions.json` | 每个 episode 的最终处置与来源 | `disposition`、`reasons`、`note` |

## 6. 三条不变量（出错时先查这里）

1. **源数据只读**：任何模块都不改 `--dataset_path` 指向的目录。
2. **清洗产物自洽**：`info` 的 episode/帧数、`data` 的行数、`videos` 的窗口、`stats` 的统计必须互相对得上。
3. **缺失就剔除，不静默补**：整路缺失的视频特征会从 info/episodes/stats 同步剔除，而不是留一个空壳。

## 7. 五分钟上手

```bash
pip install -e .                              # 或 pip install .
python tools/make_demo_dataset.py --output demo_dataset   # 造一份带脏数据的演示集
python main.py --dataset_path demo_dataset --output_dir outputs/demo --no-cli
```

手边有真实数据时，把 `--dataset_path` 换成任意 LeRobot 目录即可（如 `data/external/droid_100`）。

然后按顺序打开三个文件：`outputs/demo/quality_report.json` → `outputs/demo/review_queue.csv` → `outputs/demo/intermediate/03_dispositions.json`。
看懂「某条 review 是哪个问题码触发的」，就算入门了。

## 8. 卡住时查哪里（不要通读）

| 症状 | 只读这一段 |
|---|---|
| 不知道某条规则为什么报警 | `pipeline/validator/rules.py` 里对应函数 |
| 不知道某条为什么是 review 而不是 drop | `policy.py` 的 `_decide_one` + `HARD_DROP_CODES` |
| 清洗后数字对不上 | 本页第 6 节不变量，再看 `cleaner/meta.py` |
| 报告字段不认识 | `reporter.py` 里 `report["summary"]` 的构造 |
| 批量接入/回流不懂 | [FLYWHEEL.md](FLYWHEEL.md) |
| 想看设计权衡 | [ARCHITECTURE.md](ARCHITECTURE.md)，按需跳读 |

## 9. 自测：能答出来就算真懂了

1. 哪一步会修改源数据？（答案：都不会）
2. `repair` 和 `drop` 的分界线是什么？（硬损坏 vs 可修复；见第 4 节第 3、4 条）
3. `review` 的数据最后怎么进训练集？（人工回填 `reviewer_disposition` → `--overrides` → 重新处置）
4. 清洗产物对不上时，最可能是哪几个文件不一致？（info / data / videos / stats）
5. 为什么报告里会有「未执行的检查」一节？（数据集没有对应特征，检查被跳过）

## 10. 读完这一页之后

- 要动手：回到 README 的快速开始，跑一遍，只观察第 5 节的三个文件。
- 要讲解：读 [SOURCE_WALKTHROUGH.md](SOURCE_WALKTHROUGH.md) 文末速查表。
- 要改代码：读 [CODE_MAP.md](CODE_MAP.md) 找入口，再看 [ARCHITECTURE.md](ARCHITECTURE.md) §7 的规则契约。
- [TUTORIAL.md](TUTORIAL.md)、[项目教学文档.md](项目教学文档.md)、[项目知识库.md](项目知识库.md) 与本文内容重叠，降级为参考，不需要从头读到尾。