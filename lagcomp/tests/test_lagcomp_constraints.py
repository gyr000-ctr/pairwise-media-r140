"""题面硬约束测试：环形缓冲、插值精度、淘汰、钳制、性能、可区分报错。"""

import math
import time

import pytest

import lagcomp
from lagcomp import LagComp, WindowError, TimeError, StateError


# ---------------------------------------------------------------------- #
# 基础语义
# ---------------------------------------------------------------------- #
def test_record_returns_true_and_isolates_state():
    lc = LagComp(8)
    payload = {"x": 1.0}
    assert lc.record(0.0, payload) is True
    payload["x"] = 999.0  # 外部改动不得污染历史
    assert lc.rewind(0.0)["x"] == 1.0
    # rewind 返回的也是副本
    out = lc.rewind(0.0)
    out["x"] = 42.0
    assert lc.rewind(0.0)["x"] == 1.0


def test_accessors():
    lc = LagComp(16)
    assert lc.window() == 16
    assert isinstance(lc.window(), int)
    assert lc.size() == 0
    lc.record(0.0, {})
    assert lc.size() == 1
    assert isinstance(lc.size(), int)
    assert lc.oldest() == 0.0
    assert isinstance(lc.oldest(), float)
    assert lc.newest() == 0.0


# ---------------------------------------------------------------------- #
# 端点精确 + 与逐帧最近状态一致（<=1e-12）
# ---------------------------------------------------------------------- #
def test_rewind_at_recorded_timestamp_is_bit_exact():
    lc = LagComp(32)
    frames = [(i * 0.7, {"x": i * 1.37, "y": -i * 0.29}) for i in range(30)]
    for t, s in frames:
        lc.record(t, s)
    for t, s in frames:
        got = lc.rewind(t)
        # 端点逐位精确（远严于 1e-9）
        assert got["x"] == s["x"]
        assert got["y"] == s["y"]
        assert abs(got["x"] - s["x"]) <= 1e-12


def test_rewind_matches_framewise_nearest():
    # 在帧时间戳上，回溯结果必须与“逐帧取最近状态”一致（<=1e-12）
    lc = LagComp(64)
    states = []
    for i in range(50):
        t = i * 0.125
        s = {"v": math.sin(t) * 1000.0}
        states.append((t, s))
        lc.record(t, s)

    def framewise_nearest(t):
        return min(states, key=lambda ts: abs(ts[0] - t))[1]["v"]

    for t, _ in states:
        assert abs(lc.rewind(t)["v"] - framewise_nearest(t)) <= 1e-12


# ---------------------------------------------------------------------- #
# 时间戳线性插值
# ---------------------------------------------------------------------- #
def test_linear_interpolation_midpoint_and_arbitrary_alpha():
    lc = LagComp(8)
    lc.record(0.0, {"x": 0.0, "y": 10.0})
    lc.record(10.0, {"x": 10.0, "y": 0.0})

    mid = lc.rewind(5.0)
    assert abs(mid["x"] - 5.0) <= 1e-9
    assert abs(mid["y"] - 5.0) <= 1e-9

    for alpha in (0.1, 0.25, 0.333333, 0.75, 0.9):
        t = 10.0 * alpha
        got = lc.rewind(t)
        assert abs(got["x"] - (10.0 * alpha)) <= 1e-9
        assert abs(got["y"] - (10.0 * (1.0 - alpha))) <= 1e-9


def test_interpolation_is_strictly_timestamp_based():
    # 非均匀时间戳：插值权重必须按时间戳而非帧序号
    lc = LagComp(8)
    lc.record(0.0, {"x": 0.0})
    lc.record(3.0, {"x": 10.0})
    lc.record(9.0, {"x": 40.0})
    got = lc.rewind(5.0)  # alpha = (5-3)/(9-3) = 1/3
    assert abs(got["x"] - (10.0 + (40.0 - 10.0) / 3.0)) <= 1e-9


def test_endpoint_tolerance_bound():
    lc = LagComp(8)
    lc.record(1.5, {"x": 7.5})
    lc.record(4.5, {"x": -3.25})
    for t, expected in ((1.5, 7.5), (4.5, -3.25)):
        assert abs(lc.rewind(t)["x"] - expected) <= 1e-9


def test_non_numeric_values_pick_nearer_endpoint():
    lc = LagComp(8)
    lc.record(0.0, {"name": "a", "flag": True})
    lc.record(10.0, {"name": "b", "flag": False})
    assert lc.rewind(2.0)["name"] == "a"
    assert lc.rewind(8.0)["name"] == "b"
    # alpha == 0.5 取较早帧，确定性可重复
    r1, r2 = lc.rewind(5.0), lc.rewind(5.0)
    assert r1 == r2 and r1["name"] == "a"


# ---------------------------------------------------------------------- #
# 环形缓冲溢出：淘汰最旧帧且不破坏插值
# ---------------------------------------------------------------------- #
def test_eviction_drops_oldest_and_keeps_window():
    cap = 16
    lc = LagComp(cap)
    for i in range(40):
        lc.record(float(i), {"x": float(i)})
    assert lc.size() == cap
    assert lc.oldest() == 24.0
    assert lc.newest() == 39.0
    # 被淘汰的帧时间现在早于最旧帧 -> 钳制到最旧帧
    assert lc.rewind(0.0)["x"] == 24.0
    assert lc.clamped() is True


def test_interpolation_intact_after_ring_wrap():
    cap = 8
    lc = LagComp(cap)
    for i in range(100):  # 多次环绕写穿
        lc.record(float(i), {"x": float(i) * 2.0})
    assert lc.size() == cap
    # 在物理环回边界两侧的帧之间插值
    t = 95.5
    got = lc.rewind(t)
    assert abs(got["x"] - (95.5 * 2.0)) <= 1e-9
    # 端点仍精确
    assert lc.rewind(96.0)["x"] == 192.0
    assert lc.rewind(99.0)["x"] == 198.0


def test_capacity_one_clamps_everywhere():
    lc = LagComp(1)
    lc.record(1.0, {"x": 5.0})
    lc.record(2.0, {"x": 6.0})
    assert lc.size() == 1
    assert lc.oldest() == 2.0
    assert lc.rewind(2.0)["x"] == 6.0


# ---------------------------------------------------------------------- #
# 超范围钳制与标记
# ---------------------------------------------------------------------- #
def test_clamp_below_oldest_is_marked():
    lc = LagComp(8)
    lc.record(10.0, {"x": 1.0})
    lc.record(20.0, {"x": 2.0})
    out = lc.rewind(-99.0)
    assert out == {"x": 1.0}
    assert lc.clamped() is True
    assert lc.was_clamped() is True
    assert lc.clamped_flag is True


def test_clamp_above_newest_is_marked():
    lc = LagComp(8)
    lc.record(10.0, {"x": 1.0})
    lc.record(20.0, {"x": 2.0})
    out = lc.rewind(100.0)
    assert out == {"x": 2.0}
    assert lc.clamped() is True


def test_clamp_flag_resets_on_in_range_query():
    lc = LagComp(8)
    lc.record(0.0, {"x": 0.0})
    lc.record(10.0, {"x": 10.0})
    lc.rewind(-1.0)
    assert lc.clamped() is True
    lc.rewind(5.0)
    assert lc.clamped() is False
    # 边界时间戳本身不算钳制
    lc.rewind(0.0)
    assert lc.clamped() is False
    lc.rewind(10.0)
    assert lc.clamped() is False


# ---------------------------------------------------------------------- #
# 非法参数：窗口长度与回溯时间可区分报错
# ---------------------------------------------------------------------- #
def test_bad_window_distinguishable_from_bad_time():
    for bad in (0, -1, 1.5, True, "8", None):
        with pytest.raises(WindowError):
            LagComp(bad)

    lc = LagComp(8)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(TimeError):
            lc.record(bad, {})
        with pytest.raises(TimeError):
            lc.rewind(bad)

    with pytest.raises(StateError):
        lc.record(0.0, None)
    with pytest.raises(StateError):
        lc.record(0.0, [1, 2])

    # 三类错误彼此可区分，且对只捕获 ValueError 的调用方仍然成立
    assert issubclass(WindowError, ValueError)
    assert issubclass(TimeError, ValueError)
    assert issubclass(StateError, ValueError)

    def kind(exc_type):
        try:
            if exc_type is WindowError:
                LagComp(0)
            else:
                LagComp(8).record(float("nan"), {})
        except WindowError:
            return "window"
        except TimeError:
            return "time"
        return None

    assert kind(WindowError) == "window"
    assert kind(TimeError) == "time"


def test_rewind_empty_buffer_returns_empty_dict_and_marks_clamped():
    lc = LagComp(4)
    assert lc.oldest() == 0.0
    assert isinstance(lc.oldest(), float)
    out = lc.rewind(0.0)
    assert out == {}
    assert isinstance(out, dict)
    assert lc.clamped() is True
    # 非法时间即使在空缓冲上也必须先报 TimeError
    with pytest.raises(TimeError):
        lc.rewind(float("nan"))


def test_non_increasing_timestamp_rejected():
    lc = LagComp(4)
    lc.record(1.0, {})
    with pytest.raises(TimeError):
        lc.record(1.0, {})
    with pytest.raises(TimeError):
        lc.record(0.5, {})


# ---------------------------------------------------------------------- #
# 确定性
# ---------------------------------------------------------------------- #
def test_deterministic():
    def run():
        lc = LagComp(8)
        lc.record(0.0, {"x": 0.0})
        lc.record(1.0, {"x": 10.0})
        return lc.rewind(0.37)

    assert run() == run()


# ---------------------------------------------------------------------- #
# 性能：10 万帧 < 600 ms
# ---------------------------------------------------------------------- #
def test_100k_frames_under_600ms():
    cap = 1024
    lc = LagComp(cap)
    n = 100_000
    start = time.perf_counter()
    for i in range(n):
        lc.record(float(i), {"x": float(i), "y": float(-i)})
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 600.0, "record 100k frames took %.1f ms" % elapsed_ms
    assert lc.size() == cap
    assert lc.oldest() == float(n - cap)

    # 大量回溯同样保持对数级开销
    start = time.perf_counter()
    for i in range(n - cap, n - 1):
        lc.rewind(i + 0.5)
    rewind_ms = (time.perf_counter() - start) * 1000.0
    assert rewind_ms < 600.0
