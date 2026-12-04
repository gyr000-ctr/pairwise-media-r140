# predictreplay

## 题面（可直接粘贴）

预测回放（输入预测 + 状态回滚 + 校正平滑）。约束：必须缓存本地预测输入并在服务器确认后回滚重放到当前帧，重放状态与直接模拟逐字段一致（≤1e-12）；预测错误必须按校正量平滑回插（相邻帧校正差有上界，可测）；回滚帧数超过缓存深度必须拒绝并报错；确认后旧输入必须被清理且不得再回滚（可测）；10 万帧不超过 600 ms；非法帧号与非法缓存深度可区分报错。 工作目录为仓库内的 predictreplay/。 验收：cd predictreplay && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd predictreplay && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
