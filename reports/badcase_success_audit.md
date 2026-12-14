# Bad Case × 成功标签审计

> 生成于 2026-12-08T10:17:48+08:00；处置来自质检流水线的 `03_dispositions.json`，标签直接读数据集原始列，不改任何判定规则。

## 标签口径与质量

| 数据集 | 标签列 | 判定规则 | episodes | 成功 episode | 阳性率 | 结论 |
|---|---|---|---|---|---|---|
| data/public/pusht | `next.success` | bool 列：episode 内任意一帧为 True 记成功 | 206 | 0 | 0.0% | 标签退化，无法计算成功率 |
| data/external/droid_100 | `next.reward` | 数值列：末帧 > 0 记成功（稀疏终止奖励） | 100 | 81 | 81.0% | 可用 |

标签稀疏度（帧级）：
- data/public/pusht：阳性帧 0/25650（0.0%）
- data/external/droid_100：阳性帧 81/32212（0.3%）

## 处置 × 成功

### pusht

- 标签列全部为阴性（退化），成功率不可计算；这本身是回流数据的问题，需先修标签

处置分布（与标签无关）：keep 203 · repair 0 · review 3 · drop 0

### droid_100

| 处置 | episodes | 有标签 | 成功 | 成功率 | 占全部成功 |
|---|---|---|---|---|---|
| keep | 45 | 45 | 45 | 100.0% | 55.6% |
| repair | 0 | 0 | 0 | - | 0.0% |
| review | 54 | 54 | 36 | 66.7% | 44.4% |
| drop | 1 | 1 | 0 | 0.0% | 0.0% |

- 全量成功率：81.0%（81/100）
- 保留档成功率：100.0%；剔除档里的成功轨迹（潜在误删）：0 条
- review 触发原因：`missing_task` 53、`frame_count_abnormal` 1、`state_jump` 1
- drop 触发原因：`missing_task` 1、`static_episode` 1

## 边界说明

- 这里的「成功」是离线标签，不等于策略在线成功；它只能证明数据里存在成功轨迹，不能证明这份数据对训练有正收益。
- `next.success` 全 False 的导出（如本次 pusht）不能用成功率解释处置质量，应先修标签再谈数据飞轮。
- reward 末帧 > 0 是稀疏终止奖励的近似判定；若原始导出把奖励写在别的列（如 `next.done`），结论不适用。
- 该审计只做交叉统计，不修改 policy / validator 的任何阈值。
