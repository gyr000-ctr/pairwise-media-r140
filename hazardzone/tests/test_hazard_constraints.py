"""题面硬约束测试：扩散解析式、伤害单调累积、重叠取最大值、
安全区单调收缩且不与危险区重叠、10 万格 × 100 帧性能、可区分报错。"""

import math
import time

import pytest

from hazardzone import (
    HazardZone,
    HazardZoneError,
    GrowthError,
    RadiusError,
    PositionError,
    DurationError,
)


# ---------------------------------------------------------------------- #
# 工具：独立解析式参考实现
# ---------------------------------------------------------------------- #
def _analytic_radius(r0, growth, t):
    return r0 + growth * t


def _inside_any(zdef, growth, t, x, y):
    for (cx, cy), r0 in zdef:
        r = _analytic_radius(r0, growth, t)
        dx, dy = x - cx, y - cy
        if dx * dx + dy * dy <= r * r:
            return True
    return False


# ---------------------------------------------------------------------- #
# 1. 半径按中心+半径维护并随时间扩散，且与解析式误差 <= 1e-9
# ---------------------------------------------------------------------- #
def test_radius_matches_analytic_formula():
    growth = 0.37
    hz = HazardZone(growth)
    hz.add((2.0, -3.0), 1.25)
    hz.add((-5.0, 5.0), 4.0)
    t = 0.0
    for frame in range(50):
        hz.tick(0.13)
        t += 0.13
        for i, (_c, r0) in enumerate([((2.0, -3.0), 1.25), ((-5.0, 5.0), 4.0)]):
            got = hz.radius(i)
            expected = _analytic_radius(r0, growth, t)
            assert isinstance(got, float)
            # 解析式整体重算：实际逐位一致，容差仅取题面 1e-9
            assert abs(got - expected) <= 1e-9
            assert got == expected


def test_radius_grows_monotonically_and_center_kept():
    hz = HazardZone(0.2)
    hz.add((1.0, 1.0), 3.0)
    radii = []
    for _ in range(20):
        hz.tick(1.0)
        radii.append(hz.radius(0))
    assert all(b >= a for a, b in zip(radii, radii[1:]))
    # 中心不随扩散改变
    (cx, cy, _r) = hz.zones()[0]
    assert (cx, cy) == (1.0, 1.0)


def test_zero_growth_keeps_radius_constant():
    hz = HazardZone(0.0)
    hz.add((0.0, 0.0), 7.5)
    for _ in range(10):
        hz.tick(1.0)
    assert hz.radius(0) == 7.5


# ---------------------------------------------------------------------- #
# 2. 区内实体按停留时长累积伤害，且伤害单调不减
# ---------------------------------------------------------------------- #
def test_damage_accumulates_by_residence_time():
    # 静止危险区（半径 10）；每帧停留 0.5，时间随帧推进，驻留伤害逐帧累积。
    hz = HazardZone(0.0)
    hz.add((0.0, 0.0), 10.0)
    total = 0.0
    for _ in range(10):
        hz.tick(0.5)
        total = hz.damage((1.0, 1.0), 0.5)
    assert abs(total - 5.0) <= 1e-12
    assert isinstance(total, float)

    # 同一时刻重复查询不重复计伤（一次连续驻留只计一次）
    h2 = HazardZone(0.0)
    h2.add((0.0, 0.0), 10.0)
    first = h2.damage((1.0, 1.0), 0.5)
    second = h2.damage((1.0, 1.0), 0.5)
    assert first == second == 0.5


def test_damage_is_monotone_non_decreasing():
    hz = HazardZone(0.1)
    hz.add((0.0, 0.0), 1.0)
    seq = []
    for _ in range(15):
        hz.tick(1.0)
        seq.append(hz.damage((0.3, 0.3), 1.0))
    assert all(b >= a for a, b in zip(seq, seq[1:]))
    # 区外实体伤害恒为 0
    assert hz.damage((100.0, 100.0), 1.0) == 0.0


def test_bulk_matches_single_point_accumulation():
    import random

    random.seed(11)
    pts = [(random.uniform(-12, 12), random.uniform(-12, 12)) for _ in range(2000)]
    a = HazardZone(0.1)
    a.add((0.0, 0.0), 6.0)
    b = HazardZone(0.1)
    b.add((0.0, 0.0), 6.0)
    b.register(pts)
    for _ in range(20):
        a.tick(1.0)
        for p in pts:
            a.damage(p, 1.0)
        b.tick(1.0)
        b.accumulate()
    da, db = a.damages(), b.damages()
    assert set(da) == set(db)
    assert all(abs(da[p] - db[p]) <= 1e-12 for p in da)


def test_bulk_matches_brute_force_residence():
    import random

    random.seed(23)
    n, frames = 3000, 25
    pts = [(round(random.uniform(-30, 30), 3), round(random.uniform(-30, 30), 3))
           for _ in range(n)]
    zdef = [((random.uniform(-12, 12), random.uniform(-12, 12)),
             random.uniform(2.0, 6.0)) for _ in range(4)]
    growth = 0.13
    hz = HazardZone(growth)
    for c, r0 in zdef:
        hz.add(c, r0)
    hz.register(pts)

    ref = [0.0] * n
    t = 0.0
    for _ in range(frames):
        hz.tick(1.0)
        t += 1.0
        hz.accumulate()
        for i, (x, y) in enumerate(pts):
            if _inside_any(zdef, growth, t, x, y):
                ref[i] += 1.0
    got = hz.damages()
    for i, p in enumerate(pts):
        assert abs(got.get(p, 0.0) - ref[i]) <= 1e-12, (p, got.get(p), ref[i])


def test_points_exactly_on_circle_boundary_count():
    hz = HazardZone(0.0)
    hz.add((0.0, 0.0), 5.0)
    assert hz.damage((5.0, 0.0), 1.0) == 1.0       # 边界含等号
    assert hz.damage((3.0, 4.0), 1.0) == 1.0
    assert hz.damage((5.0 + 1e-9, 0.0), 1.0) == 0.0


# ---------------------------------------------------------------------- #
# 3. 重叠危险区按最大值（并集计一次），不累加
# ---------------------------------------------------------------------- #
def test_overlap_uses_max_not_sum():
    hz = HazardZone(0.0)
    hz.add((0.0, 0.0), 5.0)
    hz.add((0.0, 0.0), 5.0)      # 完全重合
    assert hz.damage((0.0, 0.0), 1.0) == 1.0       # 不是 2.0

    h2 = HazardZone(0.0)
    h2.add((0.0, 0.0), 5.0)
    h2.add((3.0, 0.0), 5.0)     # 部分重叠
    assert h2.damage((0.0, 0.0), 1.0) == 1.0       # 重叠区
    assert h2.damage((7.5, 0.0), 1.0) == 1.0       # 仅在第二个区内
    assert h2.damage((9.0, 0.0), 1.0) == 0.0       # 都不在


def test_bulk_overlap_counts_once():
    import random

    random.seed(5)
    pts = [(random.uniform(-8, 8), random.uniform(-8, 8)) for _ in range(3000)]
    zdef = [((0.0, 0.0), 6.0), ((2.0, 2.0), 6.0), ((-2.0, 1.0), 6.0)]
    hz = HazardZone(0.0)
    for c, r0 in zdef:
        hz.add(c, r0)
    hz.register(pts)
    hz.accumulate()
    got = hz.damages()
    for p in pts:
        expect = 1.0 if _inside_any(zdef, 0.0, 0.0, p[0], p[1]) else 0.0
        assert got.get(p, 0.0) == expect


# ---------------------------------------------------------------------- #
# 4. 安全区收缩单调且不与危险区重叠
# ---------------------------------------------------------------------- #
def test_safe_area_monotone_and_non_overlapping():
    zdef = [((10.0, 0.0), 2.0), ((-8.0, 6.0), 1.0)]
    hz = HazardZone(0.2, safe_radius=50.0)
    for c, r0 in zdef:
        hz.add(c, r0)
    prev_area = hz.safe_area()
    prev_r = hz.safe_radius()
    for _ in range(40):
        hz.tick(1.0)
        area, r = hz.safe_area(), hz.safe_radius()
        assert area <= prev_area + 1e-12
        assert r <= prev_r + 1e-12
        assert isinstance(area, float)
        prev_area, prev_r = area, r
    # 不重叠：safe_r + hazard_r <= 圆心距
    t = hz.time()
    for (cx, cy), r0 in zdef:
        d = math.hypot(cx, cy)
        assert hz.safe_radius() + (r0 + 0.2 * t) <= d + 1e-12


def test_safe_area_is_pi_r_squared_and_clamps_to_zero():
    hz = HazardZone(0.5)
    assert abs(hz.safe_area() - math.pi * hz.safe_radius() ** 2) <= 1e-12
    h2 = HazardZone(0.0, safe_radius=5.0)
    h2.add((0.0, 0.0), 3.0)          # 危险区吞掉安全区中心
    assert h2.safe_radius() == 0.0
    assert h2.safe_area() == 0.0


# ---------------------------------------------------------------------- #
# 5. 性能：10 万格 × 100 帧 < 600 ms
# ---------------------------------------------------------------------- #
def test_100k_cells_100_frames_under_600ms():
    import random

    random.seed(99)
    n = 100_000
    frames = 100
    pts = [(random.uniform(-50, 50), random.uniform(-50, 50)) for _ in range(n)]
    hz = HazardZone(0.1)
    hz.add((0.0, 0.0), 8.0)
    hz.register(pts)

    start = time.perf_counter()
    for _ in range(frames):
        hz.tick(1.0)
        hz.accumulate()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 600.0, "10 万格 × 100 帧耗时 %.1f ms 超过 600 ms" % elapsed_ms
    # 至少有点真正吃到伤害，且全部单调
    damages = hz.damages()
    assert any(v > 0.0 for v in damages.values())
    assert all(v >= 0.0 for v in damages.values())


# ---------------------------------------------------------------------- #
# 6. 非法半径与非法扩散速率可区分报错
# ---------------------------------------------------------------------- #
def test_distinct_error_hierarchy():
    for cls in (GrowthError, RadiusError, PositionError, DurationError):
        assert issubclass(cls, HazardZoneError)
        assert issubclass(cls, ValueError)
    assert GrowthError is not RadiusError
    assert not issubclass(GrowthError, RadiusError)


def test_bad_growth_raises_growth_error():
    for bad in (-1.0, -0.01, float("nan"), float("inf"), "1", None, True):
        with pytest.raises(GrowthError):
            HazardZone(bad)


def test_bad_radius_raises_radius_error():
    hz = HazardZone(0.5)
    for bad in (0.0, -1.0, float("nan"), float("inf"), "5", None, True):
        with pytest.raises(RadiusError):
            hz.add((0.0, 0.0), bad)


def test_bad_position_and_duration():
    hz = HazardZone(0.5)
    for bad in ((1.0,), (1.0, float("nan")), (float("inf"), 0.0), "xy", None, 7):
        with pytest.raises(PositionError):
            hz.add(bad, 1.0)
    hz.add((0.0, 0.0), 1.0)
    for bad in (-0.01, float("nan"), float("inf"), "1", None, True):
        with pytest.raises(DurationError):
            hz.damage((0.0, 0.0), bad)


def test_growth_and_radius_errors_caught_separately():
    def kind(fn, expected):
        try:
            fn()
        except HazardZoneError as exc:
            assert isinstance(exc, expected)
            return type(exc).__name__
        raise AssertionError("未抛错")

    assert kind(lambda: HazardZone(-1.0), GrowthError) == "GrowthError"
    assert kind(lambda: HazardZone(0.5).add((0, 0), 0.0), RadiusError) == "RadiusError"
