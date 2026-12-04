"""lagcomp 核心 API（初始未实现，仅标准库）。"""


class LagComp:
    def __init__(self, window):
        """构造"""
        raise NotImplementedError

    def record(self, t, state):
        """记录"""
        raise NotImplementedError

    def rewind(self, t):
        """回溯"""
        raise NotImplementedError
