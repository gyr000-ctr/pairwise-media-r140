# interestsim

## 题面（可直接粘贴）

兴趣管理（九宫格 + 优先级带宽 + 增量订阅）。约束：必须按九宫格计算兴趣集合并按优先级裁剪带宽，兴趣集合与逐格暴力距离判定一致（≤1e-12）；带宽裁剪必须按优先级降序且同级按加入序（可测）；实体跨格移动时必须增量更新订阅（增删数少于全量重建，可测）；空网格必须订阅为空；10 万次更新不超过 600 ms；非法格尺寸与非法带宽可区分报错。 工作目录为仓库内的 interestsim/。 验收：cd interestsim && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd interestsim && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
