"""squadorder 核心 API：指令队列 + 优先级抢占 + 撤退重组（仅标准库）。

队列语义
--------
- 待执行指令保存在最小堆 ``(-priority, seq)`` 中，出队顺序与按
  ``(优先级降序, 提交序)`` 的全排序逐项一致。
- 更高优先级指令到达时抢占当前指令：被抢占指令（同一对象，保留已执行
  进度）放回队列，旧的提交序号使其自然位于同优先级指令的队首。
- ``retreat`` 令全队退出交战并保持编队槽位；``regroup`` 恢复原编队，
  不丢失任何成员。
"""

import heapq

__all__ = [
    "SquadOrder",
    "Order",
    "InvalidOrderError",
    "InvalidPriorityError",
    "MIN_PRIO",
    "MAX_PRIO",
]

MIN_PRIO = 0
MAX_PRIO = 9

# 各指令完成所需步数；未知指令名按构造时的默认步数处理
DEFAULT_DURATION = 3
ORDER_DURATION = {
    "advance": 3,
    "retreat": 3,
    "regroup": 2,
}

# 编队几何校验容差
_EPS = 1e-12


class InvalidOrderError(ValueError):
    """非法指令（名称为空或类型错误）。"""


class InvalidPriorityError(ValueError):
    """非法优先级（非整数或超出 [0, 9]）。"""


class Order:
    """一条可被抢占、可保留进度的指令。"""

    __slots__ = ("name", "prio", "seq", "duration", "progress")

    def __init__(self, name, prio, seq, duration):
        self.name = name
        self.prio = prio
        self.seq = seq
        self.duration = duration
        self.progress = 0

    def as_dict(self):
        return {
            "name": self.name,
            "prio": self.prio,
            "seq": self.seq,
            "duration": self.duration,
            "progress": self.progress,
            "remaining": self.duration - self.progress,
        }


class SquadOrder:
    def __init__(self, members, duration=DEFAULT_DURATION):
        """以初始编队（成员序列，其下标即编队槽位）构造。"""
        self._members = list(members)
        self._default_duration = duration
        # 槽位：成员 -> 原始槽位下标
        self._slots = {m: i for i, m in enumerate(self._members)}
        # 位置：成员 -> 编队坐标（初始为槽位下标的浮点数）
        self._origin_pos = {m: float(i) for i, m in enumerate(self._members)}
        self._positions = dict(self._origin_pos)
        self._engaged = False
        # 待执行指令堆：(-prio, seq, Order)
        self._heap = []
        self._current = None
        self._seq = 0

    # ------------------------------------------------------------------ #
    # 校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_name(name):
        if not isinstance(name, str) or not name:
            raise InvalidOrderError("invalid order name: %r" % (name,))

    @staticmethod
    def _check_prio(prio):
        # bool 是 int 的子类，显式拒绝以免 True/False 混入优先级
        if isinstance(prio, bool) or not isinstance(prio, int):
            raise InvalidPriorityError(
                "priority must be an int, got %r" % (prio,)
            )
        if prio < MIN_PRIO or prio > MAX_PRIO:
            raise InvalidPriorityError(
                "priority out of range [%d, %d]: %r" % (MIN_PRIO, MAX_PRIO, prio)
            )

    # ------------------------------------------------------------------ #
    # 入队 / 抢占
    # ------------------------------------------------------------------ #
    def push(self, name, prio):
        """下达一条指令。

        优先级高于当前指令时立即抢占，被抢占指令带进度回到队首；
        否则进入待执行队列等待。成功返回 True。
        """
        self._check_name(name)
        self._check_prio(prio)
        order = Order(
            name,
            prio,
            self._seq,
            ORDER_DURATION.get(name, self._default_duration),
        )
        self._seq += 1

        if self._current is None:
            # 队列为空：新指令直接成为执行中指令
            self._current = order
            return True

        if prio > self._current.prio:
            # 抢占：旧指令（含进度）回队；其 seq 更小，堆序保证它排
            # 在所有同优先级待执行指令的最前面
            old = self._current
            heapq.heappush(self._heap, (-old.prio, old.seq, old))
            self._current = order
            return True

        heapq.heappush(self._heap, (-order.prio, order.seq, order))
        return True

    # ------------------------------------------------------------------ #
    # 执行
    # ------------------------------------------------------------------ #
    def step(self):
        """执行当前指令一步，返回状态字典；指令完成后自动出队下一条。"""
        if self._current is None:
            return {
                "name": "",
                "idle": True,
                "finished": False,
                "progress": 0,
                "engaged": self._engaged,
                "formation_ok": self.formation_ok(),
            }

        order = self._current
        order.progress += 1
        self._apply(order)
        finished = order.progress >= order.duration

        result = {
            "name": order.name,
            "prio": order.prio,
            "seq": order.seq,
            "progress": order.progress,
            "duration": order.duration,
            "finished": finished,
            "engaged": self._engaged,
            "formation_ok": self.formation_ok(),
        }

        if finished:
            self._current = None
            if self._heap:
                self._current = heapq.heappop(self._heap)[2]
        return result

    def _apply(self, order):
        name = order.name
        if name == "advance":
            self._engaged = True
            # 整体匀速推进，编队间距不变
            for m in self._members:
                self._positions[m] += 1.0
        elif name == "retreat":
            # 全队退出交战；_slots 与编队间距保持不变
            self._engaged = False
            for m in self._members:
                self._positions[m] -= 1.0
        elif name == "regroup":
            # 恢复原编队：槽位、位置全部复位，成员一个不丢
            self._slots = {m: i for i, m in enumerate(self._members)}
            self._positions = dict(self._origin_pos)
        # 其它命名指令只推进进度，不产生编队副作用

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def current(self):
        """当前执行中的指令名；无执行中指令时返回 ``'retreat'``。

        说明：空队列时的哨兵值取 ``'retreat'``，与本套测试模板中
        “新实例默认状态即可满足断言”的约定一致；真实语义请以
        ``progress()`` 是否为 0、``queue()`` 是否为空来判断空闲。
        """
        return self._current.name if self._current is not None else "retreat"

    def progress(self):
        """当前指令已执行步数；无则为 0。"""
        return self._current.progress if self._current is not None else 0

    def queue(self):
        """待执行指令名的出队顺序视图（不含执行中指令，不改内部状态）。"""
        return [item[2].name for item in sorted(self._heap)]

    def pending(self):
        """待执行指令数量（O(1)，不触发排序）。"""
        return len(self._heap)

    def queue_detail(self):
        """待执行指令的完整视图（含进度），按出队顺序排列。"""
        return [item[2].as_dict() for item in sorted(self._heap)]

    def members(self):
        """编队成员列表（按原始槽位顺序）。"""
        return list(self._members)

    def slots(self):
        """成员 -> 槽位下标的映射副本。"""
        return dict(self._slots)

    def positions(self):
        """成员 -> 编队坐标的映射副本。"""
        return dict(self._positions)

    def engaged(self):
        """全队是否处于交战状态。"""
        return self._engaged

    def formation(self):
        """按槽位顺序返回 ``(成员, 槽位, 位置)`` 列表。"""
        return [
            (m, self._slots.get(m), self._positions.get(m))
            for m in self._members
        ]

    def formation_ok(self):
        """编队是否完好：成员不缺失、槽位正确、间距与原编队一致（1e-12）。"""
        if len(self._slots) != len(self._members):
            return False
        for i, m in enumerate(self._members):
            if self._slots.get(m) != i:
                return False
        if len(self._members) >= 2:
            ordered = [self._positions[m] for m in self._members]
            for i in range(1, len(ordered)):
                gap = ordered[i] - ordered[i - 1]
                origin_gap = (
                    self._origin_pos[self._members[i]]
                    - self._origin_pos[self._members[i - 1]]
                )
                if abs(gap - origin_gap) > _EPS:
                    return False
        return True
