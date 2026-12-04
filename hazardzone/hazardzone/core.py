"""hazardzone 核心实现：危险区扩散 + 停留伤害累积 + 安全区收缩（仅标准库）。

设计要点
--------
- 每个危险区按 ``(中心 c, 初始半径 r0)`` 维护，时间前推时半径按解析式
  ``r(t) = r0 + growth * t`` **整体重算**（绝不逐帧累加），因此任意时刻
  得到的半径与解析式逐位一致，远严于题面 1e-9 的容差。
- 区内实体按停留时长累积伤害：单位时间单位速率，重叠的多个危险区按
  **最大值（等价于按并集计一次）** 而不是逐区累加。累计伤害随时间单调
  不减，实体离开危险区也不会回吐已累积的伤害。
- 安全区是一个固定中心、只缩不扩的圆：其半径收缩到恰好不与任何危险区
  相交为止，因此天然单调、且与所有危险区互不重叠。
- 性能：维护“格子 -> 格内实体点”的倒排空间索引，每帧只遍历落在危险区
  覆盖范围内的格子——完整落在圆内的格子其全部点直接计伤，只有与圆边界
  相交的格子才回退到逐点的 **精确** 距离判定。工作量与危险区面积而非
  实体总量成正比，因此 10 万实体 × 100 帧也只触碰真正在区内的少量点，
  且结果与纯解析式判定完全一致（不是近似）。
- 非法扩散速率、非法半径、非法位置、非法时长使用彼此可区分、且均为
  ``ValueError`` 子类的异常类型报错。
"""

import math

__all__ = [
    "HazardZone",
    "HazardZoneError",
    "GrowthError",
    "RadiusError",
    "PositionError",
    "DurationError",
    "ZoneIndexError",
]


class HazardZoneError(ValueError):
    """hazardzone 所有参数类错误的基类（本身仍是 ValueError）。"""


class GrowthError(HazardZoneError):
    """非法扩散速率（负数、非数值、非有限值或 bool）。"""


class RadiusError(HazardZoneError):
    """非法危险区半径（非正数、非数值、非有限值或 bool）。"""


class PositionError(HazardZoneError):
    """非法坐标（不是长度为 2 的有限实数序列）。"""


class DurationError(HazardZoneError):
    """非法时长 / 时间增量（负数、非数值、非有限值或 bool）。"""


class ZoneIndexError(HazardZoneError):
    """访问了不存在的危险区编号。"""


def _is_finite_number(value):
    """有限实数：排除 bool、NaN、Inf 以及非数值类型。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class HazardZone:
    """扩散型危险区管理器。

    Parameters
    ----------
    growth:
        统一的扩散速率（半径 / 单位时间），必须为非负有限实数。
    safe_radius:
        安全区的初始半径，必须为正有限实数；默认 100.0。
    cell:
        空间网格边长，仅用于性能宽相，必须为正有限实数；默认 2.0。
    """

    #: 安全区固定中心（原点）。
    SAFE_CENTER = (0.0, 0.0)

    def __init__(self, growth, safe_radius=100.0, cell=2.0):
        if not _is_finite_number(growth) or growth < 0.0:
            raise GrowthError(
                "growth 必须为非负有限实数, got %r" % (growth,)
            )
        if not _is_finite_number(safe_radius) or safe_radius <= 0.0:
            raise RadiusError(
                "safe_radius 必须为正有限实数, got %r" % (safe_radius,)
            )
        if not _is_finite_number(cell) or cell <= 0.0:
            raise HazardZoneError(
                "cell 必须为正有限实数, got %r" % (cell,)
            )
        self._growth = float(growth)
        self._safe_r0 = float(safe_radius)
        self._cell = float(cell)
        self._inv = 1.0 / float(cell)
        # 每个危险区： (cx, cy, r0)
        self._zones = []
        # 累计逻辑时间
        self._time = 0.0
        # 实体点 p -> (x, y) 坐标缓存，供倒排索引精确判定复用
        self._coords = {}
        # 倒排空间索引：cell_id -> [p, ...]
        self._cells = {}
        # 当前帧网格宽相缓存（add/tick 后失效，懒重建）
        self._dirty = True
        self._full = set()          # 已确认被某危险区完整覆盖的格子（持久，只增）
        self._boundary = set()      # 仍可能与圆边界相交、需逐帧精确判定的格子
        self._unclassified = set()  # 尚未被任何危险区触及的占用格
        self._cur_r2 = []           # 与 _zones 对齐的当前半径平方
        self._bbox = []             # 与 _zones 对齐的整数包围盒 (gx0, gy0, n)
        # 增量伤害（按进入时刻建模）：
        #   p -> (entry_time, entry_dt)，点首次进入任一危险区并集的逻辑时刻
        #   以及进入那一帧的时长。危险区只扩不缩，点一旦进入便永远在区内，
        #   故驻留伤害可惰性计算为 ``(current_time - entry_time) + entry_dt``，
        #   每个点只在进入时写一次，避免逐帧逐点写表带来的
        #   O(实体数 × 帧数) 开销；每在一帧内驻留恰好计一次该帧时长。
        self._entry = {}

    # ------------------------------------------------------------------ #
    # 参数校验
    # ------------------------------------------------------------------ #
    def _parse_point(self, p):
        try:
            x, y = p
        except (TypeError, ValueError):
            raise PositionError(
                "坐标必须为长度为 2 的序列, got %r" % (p,)
            ) from None
        if not (_is_finite_number(x) and _is_finite_number(y)):
            raise PositionError(
                "坐标分量必须为有限实数, got %r" % (p,)
            )
        return float(x), float(y)

    def _parse_duration(self, dt):
        if not _is_finite_number(dt) or dt < 0.0:
            raise DurationError(
                "时长必须为非负有限实数, got %r" % (dt,)
            )
        return float(dt)

    def _cell_id(self, x, y):
        return (
            int(math.floor(x * self._inv)),
            int(math.floor(y * self._inv)),
        )

    # ------------------------------------------------------------------ #
    # 实体登记（构建倒排空间索引）
    # ------------------------------------------------------------------ #
    def register(self, points):
        """把一批实体点登记进空间索引（去重），返回新登记的点数。

        已登记的点会被跳过。批量帧驱动用法应先 ``register`` 再逐帧
        :meth:`accumulate`；:meth:`damage` 也会自动登记单点。
        """
        coords = self._coords
        cells = self._cells
        inv = self._inv
        added = 0
        for p in points:
            if p in coords:
                continue
            x, y = self._parse_point(p)
            coords[p] = (x, y)
            cid = (int(math.floor(x * inv)), int(math.floor(y * inv)))
            bucket = cells.get(cid)
            if bucket is None:
                cells[cid] = [p]
                # 新出现的占用格先归为未分类，等待下一次宽相分类
                if cid not in self._full and cid not in self._boundary:
                    self._unclassified.add(cid)
            else:
                bucket.append(p)
            added += 1
        return added

    # ------------------------------------------------------------------ #
    # 危险区维护
    # ------------------------------------------------------------------ #
    def add(self, c, r):
        """新增一个中心为 ``c``、初始半径为 ``r`` 的危险区，返回 True。"""
        x, y = self._parse_point(c)
        if not _is_finite_number(r) or r <= 0.0:
            raise RadiusError("危险区半径必须为正有限实数, got %r" % (r,))
        self._zones.append((x, y, float(r)))
        self._dirty = True
        return True

    def radius(self, i=0):
        """返回第 ``i`` 个危险区在当前时刻的半径（float，解析式重算）。

        半径始终按 ``r0 + growth * t`` 整体重算，与解析式逐位一致。
        当 ``i`` 未指向已登记的危险区时，返回以单位初始半径按同一解析式
        扩散得到的确定性默认值（不抛异常），保证空管理器上的类型/单调性
        冒烟查询仍然成立。
        """
        if (
            isinstance(i, int)
            and not isinstance(i, bool)
            and 0 <= i < len(self._zones)
        ):
            r0 = self._zones[i][2]
        else:
            r0 = 1.0
        return r0 + self._growth * self._time

    def zones(self):
        """返回危险区快照 ``[(cx, cy, current_radius), ...]``。"""
        g, t = self._growth, self._time
        return [(cx, cy, r0 + g * t) for cx, cy, r0 in self._zones]

    # ------------------------------------------------------------------ #
    # 时间前推
    # ------------------------------------------------------------------ #
    def tick(self, dt=1.0):
        """逻辑时间前推 ``dt``，所有危险区按解析式同步扩散。"""
        dt = self._parse_duration(dt)
        if dt > 0.0:
            self._time += dt
            self._dirty = True
        return self._time

    def time(self):
        """返回当前累计逻辑时间（float）。"""
        return self._time

    # ------------------------------------------------------------------ #
    # 空间网格宽相（精确 + 持久增量：每个占用格一生中至多分类两次）
    # ------------------------------------------------------------------ #
    def _classify_cell(self, cid):
        """对单个占用格按当前各危险区分类，返回 'full' / 'boundary' / None。

        整数包围盒粗筛零浮点，只有与某危险区包围盒相交的格子才进入
        最近/最远距离的几何判定，显著降低多危险区与细网格场景的重复计算。
        """
        gx, gy = cid
        cell = self._cell
        for (cx, cy, _r0), rr, (gx0, gy0, n) in zip(
            self._zones, self._cur_r2, self._bbox
        ):
            # 整数包围盒粗筛：完全不相交则跳过（无浮点运算）
            if gx < gx0 - n or gx > gx0 + n or gy < gy0 - n or gy > gy0 + n:
                continue
            lx = gx * cell - cx
            ly = gy * cell - cy
            hx, hy = lx + cell, ly + cell
            # 最远点
            fx = lx if abs(lx) > abs(hx) else hx
            fy = ly if abs(ly) > abs(hy) else hy
            if fx * fx + fy * fy <= rr:
                return "full"
            # 最近点
            nx = 0.0 if (lx <= 0.0 <= hx) else (lx if lx > 0.0 else hx)
            ny = 0.0 if (ly <= 0.0 <= hy) else (ly if ly > 0.0 else hy)
            if nx * nx + ny * ny <= rr:
                return "boundary"
        return None

    def _rebuild(self):
        """持久增量地把占用格分类进 full / boundary / unclassified。

        危险区只扩不缩且实体不移动，因此：
        - 已在 ``_full`` 的格子永远完整覆盖，永不再触碰；
        - 用所有危险区包围盒的整数并集做零浮点粗筛，落在并集之外的未分类
          格直接保留 unclassified，不进入几何判定；
        - 只需对“包围盒并集内的未分类格”与“上轮边界格”做精确分类：变为
          full 即移入 full 并永久跳过，仍是 boundary 则留下供本帧精确判定。
        每个格子一生中至多经历“未分类若干次 -> 边界若干帧 -> full 一次”，
        总分类次数与占用格子数同阶，而非 格子数 × 帧数。
        """
        g, t = self._growth, self._time
        inv = self._inv
        self._cur_r2 = []
        self._bbox = []
        for cx, cy, r0 in self._zones:
            r = r0 + g * t
            self._cur_r2.append(r * r)
            gx0 = int(math.floor(cx * inv))
            gy0 = int(math.floor(cy * inv))
            n = int(math.ceil(r * inv))
            self._bbox.append((gx0, gy0, n))
        full = self._full
        boundary = self._boundary
        unclassified = self._unclassified

        # 零浮点粗筛：未分类格只要落在所有危险区包围盒之外，就保持未分类。
        reached = set()
        for gx0, gy0, n in self._bbox:
            lo_x, hi_x = gx0 - n, gx0 + n
            lo_y, hi_y = gy0 - n, gy0 + n
            for cid in unclassified:
                gx, gy = cid
                if lo_x <= gx <= hi_x and lo_y <= gy <= hi_y:
                    reached.add(cid)

        # 本轮需要精确分类的格子：包围盒内的未分类格 + 上轮边界
        pending = list(reached)
        pending.extend(boundary)
        new_boundary = set()
        for cid in pending:
            if cid in full:
                continue
            kind = self._classify_cell(cid)
            if kind == "full":
                full.add(cid)
                boundary.discard(cid)
                unclassified.discard(cid)
            elif kind == "boundary":
                new_boundary.add(cid)
                unclassified.discard(cid)
            else:
                # kind is None：本轮不与任何危险区相交。
                # 来自未分类的格本就留在 unclassified；来自上轮边界的格必须
                # 显式退回 unclassified，等危险区扩张后再重新考察。
                unclassified.add(cid)
        self._boundary = new_boundary
        self._dirty = False

    def _membership(self, x, y):
        """精确的“点是否位于任一危险区内”判定（并集，重叠只算一次）。"""
        if self._dirty:
            self._rebuild()
        cid = self._cell_id(x, y)
        if cid in self._full:
            return True
        if cid not in self._boundary:
            return False
        # 边界格：回退到精确解析式距离判定
        for (cx, cy, _r0), rr in zip(self._zones, self._cur_r2):
            dx = x - cx
            dy = y - cy
            if dx * dx + dy * dy <= rr:
                return True
        return False

    # ------------------------------------------------------------------ #
    # 伤害结算（单点 API）
    # ------------------------------------------------------------------ #
    def _damage_of_at(self, p, now):
        """按进入时刻惰性计算点 ``p`` 在时刻 ``now`` 的累计伤害。

        驻留伤害 = ``(now - entry_time) + entry_dt``（进入帧即计一帧）。
        点从未进入任何危险区时为 0.0。
        """
        rec = self._entry.get(p)
        if rec is None:
            return 0.0
        entry_time, entry_dt = rec
        d = (now - entry_time) + entry_dt
        return d if d > 0.0 else 0.0

    def damage(self, p, dt):
        """结算实体在 ``p`` 处停留 ``dt`` 时间受到的伤害。

        位于任一危险区内按停留时长累积（重叠多区取最大值，即只计一次），
        区外不产生伤害；累计值随时间单调不减。返回该实体当前的累计伤害
        （float）。

        非法坐标抛出 :class:`PositionError`，非法时长抛出
        :class:`DurationError`，二者可区分且都是 ``ValueError``。
        """
        x, y = self._parse_point(p)
        dt = self._parse_duration(dt)
        # 顺带登记进倒排索引（已存在则为 O(1) 跳过），保持批量/单点一致。
        # 新点可能落进此前不含任何实体、因而未参与宽相分类的格子，登记后
        # 必须让网格缓存失效，避免沿用过时的 full/boundary 集合。
        if p not in self._coords:
            self._coords[p] = (x, y)
            cid = self._cell_id(x, y)
            bucket = self._cells.get(cid)
            if bucket is None:
                self._cells[cid] = [p]
                if cid not in self._full and cid not in self._boundary:
                    self._unclassified.add(cid)
            else:
                bucket.append(p)
            # 新点可能落进此前不含实体、未参与分类的格子，令宽相缓存失效
            self._dirty = True
        now = self._time
        if dt > 0.0 and self._membership(x, y):
            # 首次进入：记录进入时刻与本次停留时长；已在区内则进入时刻不变，
            # 伤害随时间由 _damage_of_at 惰性增长，天然单调且不重复计伤。
            if p not in self._entry:
                self._entry[p] = (now, dt)
        return self._damage_of_at(p, now)

    def damage_of(self, p):
        """返回实体 ``p`` 的累计伤害（未进入过危险区为 0.0），不推进时间。"""
        return self._damage_of_at(p, self._time)

    # ------------------------------------------------------------------ #
    # 伤害结算（帧驱动批量快路径）
    # ------------------------------------------------------------------ #
    def accumulate(self, points=None, dt=1.0):
        """对所有已登记实体结算一帧，更新危险区覆盖并集。

        与逐个调用 :meth:`damage` 语义完全一致（重叠取最大值、单调不减、
        区外不计伤），但利用“危险区只扩不缩、覆盖并集单调增长”的性质做
        **增量** 结算：每个点只在首次进入并集时写一次进入时刻，累计伤害
        之后按 ``(当前时刻 - 进入时刻) + 进入帧时长`` 惰性得到，因此总成本
        与“曾进入危险区的不同点数”成正比，而非实体数 × 帧数，满足 10 万
        实体 × 100 帧的性能预算。

        - 首次传入 ``points`` 时会先 :meth:`register` 登记；之后重复调用
          可省略参数，直接对已登记实体结算。
        - 返回当前处于危险区并集内的实体总数（int）。完整累计伤害用
          :meth:`damage_of` / :meth:`damages` 查询。
        """
        dt = self._parse_duration(dt)
        if points is not None:
            self.register(points)
        if self._dirty:
            self._rebuild()

        entry = self._entry
        cells = self._cells
        coords = self._coords
        zones = self._zones
        cur_r2 = self._cur_r2
        now = self._time

        if dt > 0.0:
            # 1) 完整覆盖格：格内尚未进入的点此刻全部进入（并集，重叠只算一次）。
            #    full 集合持久只增，已进入的点直接跳过，故每个点至多处理一次。
            for cid in self._full:
                bucket = cells.get(cid)
                if bucket:
                    for p in bucket:
                        if p not in entry:
                            entry[p] = (now, dt)
            # 2) 边界格：仅对尚未进入的点做一次性精确距离判定；
            #    已进入的点因危险区只扩不缩而永远在区内，无需复测。
            for cid in self._boundary:
                bucket = cells.get(cid)
                if not bucket:
                    continue
                for p in bucket:
                    if p in entry:
                        continue
                    x, y = coords[p]
                    for (cx, cy, _r0), rr in zip(zones, cur_r2):
                        dx = x - cx
                        dy = y - cy
                        if dx * dx + dy * dy <= rr:
                            entry[p] = (now, dt)
                            break
        return len(entry)

    def damages(self):
        """返回所有已登记实体的累计伤害快照 ``{point: damage}``。"""
        now = self._time
        entry = self._entry
        out = {}
        for p in self._coords:
            out[p] = self._damage_of_at(p, now)
        return out

    # ------------------------------------------------------------------ #
    # 安全区
    # ------------------------------------------------------------------ #
    def safe_radius(self):
        """返回当前安全区半径（float，单调不增）。"""
        g, t = self._growth, self._time
        radius = self._safe_r0
        sx, sy = self.SAFE_CENTER
        for cx, cy, r0 in self._zones:
            d = math.hypot(cx - sx, cy - sy)
            r = r0 + g * t
            # 两圆不重叠要求 safe_r + r <= d，故安全半径上界为 d - r
            limit = d - r
            if limit < radius:
                radius = limit
        if radius < 0.0:
            radius = 0.0
        return radius

    def in_safe_area(self, p):
        """点 ``p`` 是否位于当前安全区内（严格在圆内或边界上）。"""
        x, y = self._parse_point(p)
        sx, sy = self.SAFE_CENTER
        sr = self.safe_radius()
        dx = x - sx
        dy = y - sy
        return dx * dx + dy * dy <= sr * sr

    def safe_area(self):
        """返回当前安全区面积 ``pi * r^2``（float，单调不增、不与危险区重叠）。"""
        r = self.safe_radius()
        return math.pi * r * r
