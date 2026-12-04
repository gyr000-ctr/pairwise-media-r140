# hazardzone

## 题面（可直接粘贴）

危险区（扩散 + 伤害累积 + 安全区收缩）。约束：必须按中心与半径维护危险区并随时间扩散，半径与解析式 ≤1e-9；区内实体必须按停留时长累积伤害且伤害单调不减（可测）；重叠危险区必须按最大值而非累加（可测）；安全区收缩必须单调且不与危险区重叠（可测）；10 万格 × 100 帧不超过 600 ms；非法半径与非法扩散速率可区分报错。 工作目录为仓库内的 hazardzone/。 验收：cd hazardzone && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd hazardzone && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
