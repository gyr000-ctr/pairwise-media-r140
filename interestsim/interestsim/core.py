"""interestsim 核心实现：九宫格兴趣管理 + 优先级带宽 + 增量订阅（仅标准库）。

- 兴趣集合按九宫格计算：实体 a 关注其所在格 3x3 邻域内的其它实体，
  与逐格暴力判定（|cellx 差| <= 1 且 |celly 差| <= 1）完全一致。
- 带宽裁剪：按优先级降序，同级按加入序（先加入者优先），截取前 budget 个。
- 增量订阅：实体跨格移动时只计算邻域差集对应的增删数量，
  记入 updated() 计数（读取后清零），不做全量重建。
- 空网格订阅为空；未知实体订阅同样返回空列表。
"""

import math
from numbers import Integral, Real

__all__ = [
    "InterestSim",
    "InterestSimError",
    "CellSizeError",
    "BudgetError",
    "PositionError",
]


class InterestSimError(ValueError):
    """interestsim 参数非法的基类（可区分于其它 ValueError）。"""


class CellSizeError(InterestSimError):
    """格尺寸非法（非正数、非数值或非有限值）。"""


class BudgetError(InterestSimError):
    """带宽非法（非正整数）。"""


class PositionError(InterestSimError):
    """位置非法（不是长度为 2 的有限数值序列）。"""


_NEIGHBOR_OFFSETS = tuple(
    (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
)


class InterestSim:
    """九宫格兴趣管理器。"""

    def __init__(self, cell, budget):
        if (
            isinstance(cell, bool)
            or not isinstance(cell, Real)
            or not math.isfinite(cell)
            or cell <= 0
        ):
            raise CellSizeError("cell 必须为正有限实数, got %r" % (cell,))
        if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1:
            raise BudgetError("budget 必须为正整数, got %r" % (budget,))
        self._cell = float(cell)
        self._budget = int(budget)
        # eid -> [x, y, cx, cy, priority, seq]
        self._ents = {}
        # (cx, cy) -> set(eid)
        self._cells = {}
        self._seq = 0
        self._delta = 0

    # ------------------------------------------------------------------ 内部

    def _parse_pos(self, p):
        try:
            x, y = p
        except (TypeError, ValueError):
            raise PositionError("位置必须为长度为 2 的序列, got %r" % (p,)) from None
        for v in (x, y):
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
                raise PositionError("位置坐标必须为有限实数, got %r" % (p,))
        return float(x), float(y)

    def _parse_priority(self, priority):
        if (
            isinstance(priority, bool)
            or not isinstance(priority, Real)
            or not math.isfinite(priority)
        ):
            raise InterestSimError("priority 必须为有限实数, got %r" % (priority,))
        return float(priority)

    def _cell_of(self, v):
        return int(math.floor(v / self._cell))

    def _neigh_sum(self, cx, cy):
        """九宫格邻域内实体总数（按当前占用）。"""
        cells = self._cells
        total = 0
        for dx, dy in _NEIGHBOR_OFFSETS:
            bucket = cells.get((cx + dx, cy + dy))
            if bucket:
                total += len(bucket)
        return total

    # ------------------------------------------------------------------ API

    def add(self, eid, p, priority=0):
        """加入实体；已存在返回 False，新加入返回 True。"""
        x, y = self._parse_pos(p)
        priority = self._parse_priority(priority)
        if eid in self._ents:
            return False
        cx, cy = self._cell_of(x), self._cell_of(y)
        self._seq += 1
        self._ents[eid] = [x, y, cx, cy, priority, self._seq]
        self._cells.setdefault((cx, cy), set()).add(eid)
        # 订阅增量：e 看到邻域内其它实体 + 邻域内其它实体看到 e
        self._delta += 2 * (self._neigh_sum(cx, cy) - 1)
        return True

    def remove(self, eid):
        """移除实体；不存在返回 False。"""
        ent = self._ents.pop(eid, None)
        if ent is None:
            return False
        key = (ent[2], ent[3])
        bucket = self._cells.get(key)
        if bucket is not None:
            bucket.discard(eid)
            if not bucket:
                del self._cells[key]
        self._delta += 2 * self._neigh_sum(ent[2], ent[3])
        return True

    def move(self, eid, p):
        """移动实体；跨格时增量更新订阅，返回本次增删总数。

        未知实体视为无操作，返回 0。
        """
        ent = self._ents.get(eid)
        if ent is None:
            return 0
        x, y = self._parse_pos(p)
        ent[0], ent[1] = x, y
        ncx, ncy = self._cell_of(x), self._cell_of(y)
        ocx, ocy = ent[2], ent[3]
        if (ncx, ncy) == (ocx, ocy):
            return 0
        cells = self._cells
        # 先离开旧格（计数即不含自身）
        old_bucket = cells.get((ocx, ocy))
        if old_bucket is not None:
            old_bucket.discard(eid)
            if not old_bucket:
                del cells[(ocx, ocy)]
        # 旧邻域差集：这些格内的实体（含 e 自己视角）失去订阅
        removed = 0
        for dx, dy in _NEIGHBOR_OFFSETS:
            c = (ocx + dx, ocy + dy)
            if abs(c[0] - ncx) > 1 or abs(c[1] - ncy) > 1:
                bucket = cells.get(c)
                if bucket:
                    removed += len(bucket)
        # 进入新格
        cells.setdefault((ncx, ncy), set()).add(eid)
        # 新邻域差集：这些格内的实体获得订阅；若新格在差集中需排除自身
        added = 0
        self_counted = False
        for dx, dy in _NEIGHBOR_OFFSETS:
            c = (ncx + dx, ncy + dy)
            if abs(c[0] - ocx) > 1 or abs(c[1] - ocy) > 1:
                bucket = cells.get(c)
                if bucket:
                    added += len(bucket)
                    if c == (ncx, ncy):
                        self_counted = True
        if self_counted:
            added -= 1
        ent[2], ent[3] = ncx, ncy
        delta = 2 * (removed + added)
        self._delta += delta
        return delta

    def set_priority(self, eid, priority):
        """设置实体优先级；未知实体返回 False。"""
        ent = self._ents.get(eid)
        if ent is None:
            return False
        ent[4] = self._parse_priority(priority)
        return True

    def subscribe(self, eid):
        """返回 eid 的订阅列表：九宫格兴趣集合按优先级降序、
        同级按加入序裁剪到 budget 以内。未知实体或空网格返回 []。"""
        ent = self._ents.get(eid)
        if ent is None:
            return []
        cx, cy = ent[2], ent[3]
        cells = self._cells
        ents = self._ents
        out = []
        for dx, dy in _NEIGHBOR_OFFSETS:
            bucket = cells.get((cx + dx, cy + dy))
            if bucket:
                out.extend(bucket)
        if not out:
            return []
        items = [o for o in out if o != eid]
        items.sort(key=lambda o: (-ents[o][4], ents[o][5]))
        return items[: self._budget]

    def updated(self):
        """返回自上次调用以来的订阅增删总数（增量计数，读后清零）。"""
        n = self._delta
        self._delta = 0
        return n

    def cells(self):
        """当前非空格子数。"""
        return len(self._cells)
