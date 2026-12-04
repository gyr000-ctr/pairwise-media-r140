"""squadorder 核心 API（初始未实现，仅标准库）。"""


class SquadOrder:
    def __init__(self, members):
        """构造"""
        raise NotImplementedError

    def push(self, name, prio):
        """下达指令"""
        raise NotImplementedError

    def step(self):
        """执行一步"""
        raise NotImplementedError
