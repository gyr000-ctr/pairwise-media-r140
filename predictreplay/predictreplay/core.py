"""predictreplay 核心 API（初始未实现，仅标准库）。"""


class PredictReplay:
    def __init__(self, depth):
        """构造"""
        raise NotImplementedError

    def predict(self, frame, inp):
        """预测"""
        raise NotImplementedError

    def reconcile(self, frame, state):
        """对账"""
        raise NotImplementedError
