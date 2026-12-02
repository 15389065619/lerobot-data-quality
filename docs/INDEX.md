# 教学文档导航

全部讲解类文档都在 `docs/`。本文只做导航，不重复内容。

## 按目的路由

| 我要…… | 去哪 | 说明 |
|---|---|---|
| 第一次接触这个项目 | [TUTORIAL.md](TUTORIAL.md) | 三层递进教程（洗衣厂类比 + 检验题），只会 Python 基础也能读 |
| 不读全量代码，只认主干 | [CODE_MAP.md](CODE_MAP.md) | 一次运行经过的 8 个模块 + 行数 + 改哪找哪 |
| 装 / 跑 / 调参 / 排错 | [项目教学文档.md](项目教学文档.md) §1 | 使用手册：安装、参数全表、五种典型场景、配置键速查、排错 |
| 看懂某行源码为什么这么写 | [SOURCE_WALKTHROUGH.md](SOURCE_WALKTHROUGH.md) | 源码级全集，按 main.py 执行顺序；文末附两张速查表 |
| 看架构与设计权衡 | [ARCHITECTURE.md](ARCHITECTURE.md) | 设计决策书；§7 附全部规则与 Schema 契约 |
| 给项目加规则 / 修复动作 | [项目教学文档.md](项目教学文档.md) §4 | 二次开发 checklist |
| 查实验数字与已知边界 | [EVAL.md](EVAL.md) | 全量实测档案；含 B+ 等量对照 |
| 复盘翻车史 | [POSTMORTEM.md](POSTMORTEM.md) | 四次「测试全绿但结论错了」的完整记录 |
| 讲清每条规则保护模型什么 | [RULES_TO_MODEL_RISK.md](RULES_TO_MODEL_RISK.md) | 规则 → 训练失效模式映射；证据分级与面试口径 |
| 选型对比 | [COMPARISON.md](COMPARISON.md) | 与 LeRobot 官方工具链 / lerobot-doctor / DataDoctor 的对照 |
| 查 A/B 实验结论与决策过程 | [项目知识库.md](项目知识库.md) §4 | Kaggle 实验完整档案（A/B′/B+ 三臂 + 预注册判读规则） |
| 看真实数据集实操记录 | [RUN_OMX_SENTRY_1.md](RUN_OMX_SENTRY_1.md) | omx_sentry_1 从导入到验收的完整现场 |
| 面试冲刺 | [面试通关秘籍.md](面试通关秘籍.md) | 高频问题、话术、A/B/B+ 数字口径 |
| 论文成稿 | [论文.md](论文.md) | 系统 + 光捕 + 多 seed + B+ 等量对照 |
| 验收清单 | [项目拆解与验收.md](项目拆解与验收.md) | 快速/完整验收步骤、不变量、已知漂移 |
| 看 lerobot-doctor 拆解 | [拆解_lerobot-doctor_整体架构.md](拆解_lerobot-doctor_整体架构.md) | 外部工具对照拆解 |
| 看光捕与点云专题 | [拆解_光捕与点云.md](拆解_光捕与点云.md) / [SOURCE_WALKTHROUGH.md](SOURCE_WALKTHROUGH.md) §9/§16 | 点云 8 条规则、两级 IR、三层 Tier |
| 术语表 / 蒙圈自救 | [项目知识库.md](项目知识库.md) §5–6 | 三文件定位法、七条纪律、术语表 |
| 跨领域方法论 | [CRAWLER_VS_ROBOT_CLEANING.md](CRAWLER_VS_ROBOT_CLEANING.md) | 爬虫清洗 vs 机器人清洗的差异与互相借鉴 |

## 文档总表

| 文档 | 定位 |
|---|---|
| [TUTORIAL.md](TUTORIAL.md) | 入门教程（全局地图 → 模块拆解 → 代码精讲） |
| [CODE_MAP.md](CODE_MAP.md) | 源码导航图（8 个主干模块 + 行数 + 修改入口） |
| [项目教学文档.md](项目教学文档.md) | 使用手册 + 测试组织 + 面试话术底稿 + 二次开发 |
| [项目知识库.md](项目知识库.md) | 活文档：地图、逐函数精讲、A/B/B+ 决策档案、gait_unit 专题 |
| [SOURCE_WALKTHROUGH.md](SOURCE_WALKTHROUGH.md) | 源码级拆解全集（loader 到 cleaner 到点云到光捕） |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 架构设计说明书 |
| [EVAL.md](EVAL.md) | 实测数字档案 |
| [POSTMORTEM.md](POSTMORTEM.md) | 判定错误复盘 |
| [RULES_TO_MODEL_RISK.md](RULES_TO_MODEL_RISK.md) | 规则与模型训练脆弱点的映射 |
| [COMPARISON.md](COMPARISON.md) | 选型对比 |
| [RUN_OMX_SENTRY_1.md](RUN_OMX_SENTRY_1.md) | 真实数据集端到端实操记录 |
| [面试通关秘籍.md](面试通关秘籍.md) | 面试问题与话术底稿 |
| [论文.md](论文.md) | 论文成稿（含 B+ 等量对照） |
| [项目拆解与验收.md](项目拆解与验收.md) | 验收清单与不变量 |
| [拆解_lerobot-doctor_整体架构.md](拆解_lerobot-doctor_整体架构.md) | 外部工具架构拆解 |
| [拆解_光捕与点云.md](拆解_光捕与点云.md) | 光捕 / 点云专题拆解 |
| [REVIEW_FIXLIST.md](REVIEW_FIXLIST.md) | 六轮审查修复清单（内部跟踪） |
| [CRAWLER_VS_ROBOT_CLEANING.md](CRAWLER_VS_ROBOT_CLEANING.md) | 跨领域方法论对比 |

## 建议阅读路径

- **新人**：TUTORIAL → 跑一遍 demo（README 快速开始）→ 项目教学文档 §1 → SOURCE_WALKTHROUGH（按需查）
- **面试前**：SOURCE_WALKTHROUGH 文末速查表 → POSTMORTEM（诚实边界素材）→ 知识库 §4（A/B 决策档案）
- **二次开发**：项目教学文档 §4 → ARCHITECTURE §7（规则契约）→ 知识库 §11（测试设计）
