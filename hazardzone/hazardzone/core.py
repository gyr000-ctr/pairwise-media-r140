"""hazardzone 核心 API（初始未实现，仅标准库）。"""


class HazardZone:
    def __init__(self, growth):
        """构造"""
        raise NotImplementedError

    def add(self, c, r):
        """加危险区"""
        raise NotImplementedError

    def damage(self, p, dt):
        """结算伤害"""
        raise NotImplementedError
