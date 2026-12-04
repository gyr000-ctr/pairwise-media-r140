"""题面约束的完整验收测试。

覆盖：
1. 回滚重放状态与直接模拟逐字段一致（<=1e-12）；
2. 预测错误按校正量平滑回插（相邻帧校正差有上界、可测）；
3. 回滚帧数超过缓存深度拒绝并报错；
4. 确认后旧输入被清理且不得再次回滚；
5. 10 万帧性能 <= 600 ms；
6. 非法帧号与非法缓存深度可区分报错；
7. 缓存深度约束、确定性、输入不被外部突变污染。
"""

import time

import pytest

from predictreplay import (
    PredictReplay,
    ReplayError,
    IllegalCacheDepthError,
    IllegalFrameError,
    RollbackLimitError,
    IllegalStateError,
)

EPS = 1e-12


# ---------------------------------------------------------------------- #
# 工具
# ---------------------------------------------------------------------- #
def _dyn_step(state, inp):
    """带乘法的自定义步进，制造非平凡浮点运算路径。"""
    return {
        "x": state.get("x", 0.0) + inp.get("dx", 0.0),
        "v": state.get("v", 0.0) * 0.999 + inp.get("force", 0.0),
    }


def _assert_fieldwise(a, b, eps=EPS):
    assert set(a) == set(b)
    for key in a:
        assert abs(a[key] - b[key]) <= eps, (key, a[key], b[key])


# ---------------------------------------------------------------------- #
# 1. 重放与直接模拟逐字段一致
# ---------------------------------------------------------------------- #
def test_replay_matches_direct_simulation_default_step():
    # A：本地预测（前两帧输入是错误猜测），服务器在帧 2 对账后重放。
    # B：始终使用权威输入直接模拟。
    A = PredictReplay(8)
    B = PredictReplay(8)
    true_inputs = [
        {"x": 0.1 * (f + 1), "y": -0.07 * f} for f in range(7)
    ]

    # A 的前两帧是错误猜测
    A.predict(0, {"x": 9.0, "y": 9.0})
    A.predict(1, {"x": -3.0, "y": 2.0})
    A.predict(2, true_inputs[2])

    # B 走权威输入
    for f in range(3):
        B.predict(f, true_inputs[f])

    # 服务器给出帧 0 的权威状态（帧 0 本就是空状态，无校正），A 回滚重放
    assert A.reconcile(0, _simulate_to(true_inputs, 0)) is False
    # 帧 2 再给一次真正有偏差的权威状态
    assert A.reconcile(2, _simulate_to(true_inputs, 2)) is True

    # 帧 2 之后两者输入完全一致，逐帧比对
    for f in range(3, 7):
        A.predict(f, true_inputs[f])
        B.predict(f, true_inputs[f])
        _assert_fieldwise(A.state(), B.state())


def _simulate_to(inputs, frame):
    """不用引擎，直接按默认步进规则模拟到第 frame 帧。"""
    state = {}
    for f in range(frame):
        for key, value in inputs[f].items():
            state[key] = state.get(key, 0.0) + value
    return state


def test_replay_matches_direct_simulation_custom_step_bit_identical():
    A = PredictReplay(16, step=_dyn_step)
    B = PredictReplay(16, step=_dyn_step)
    true_inputs = [
        {"dx": 0.13 * f - 0.05, "force": 0.031 * (f % 3)} for f in range(10)
    ]

    for f in range(5):
        A.predict(f, {"dx": 100.0, "force": -100.0})  # 全部猜错
    for f in range(5):
        B.predict(f, true_inputs[f])

    # 权威状态取自独立直接模拟，避免与被测对象共享任何中间量
    server = _direct_custom_sim(true_inputs, 5)
    assert A.reconcile(5, server) is True
    _assert_fieldwise(A.state(), B.state())
    # 同一条 step、同一运算顺序：应当逐位相等
    assert A.state() == B.state()

    for f in range(5, 10):
        A.predict(f, true_inputs[f])
        B.predict(f, true_inputs[f])
        assert A.state() == B.state()


def _direct_custom_sim(inputs, frame):
    # 与引擎一致：初始状态 S[0] 为空字典（_dyn_step 内部用 .get 补 0）
    state = {}
    for f in range(frame):
        state = _dyn_step(state, inputs[f])
    return state


def test_replay_at_every_confirm_frame_matches_direct_path():
    # 服务器逐帧确认：本地先预测 6 帧（全部猜错），服务器从帧 0 起逐帧
    # 下发权威状态。引擎只能重放缓存输入，因此可保证的性质是：
    # 1) 每次回滚重放后，确认帧的模拟状态与直接模拟逐字段一致；
    # 2) 重放确定性——同一权威状态 + 同一缓存输入序列，独立引擎逐位相等；
    # 3) 已确认帧之前的状态/输入被清理，确认帧单调推进。
    true_inputs = [
        {"dx": 0.2 * f - 0.3, "force": 0.01 * f} for f in range(12)
    ]
    direct = [_direct_custom_sim(true_inputs, c) for c in range(13)]

    for confirm in range(6):
        fresh = PredictReplay(16, step=_dyn_step)
        for f in range(6):
            fresh.predict(f, {"dx": 7.0, "force": -1.0})
        for c in range(confirm + 1):
            fresh.reconcile(c, direct[c])
        # 性质 1：确认帧状态等于权威状态
        _assert_fieldwise(fresh._states[confirm], direct[confirm])
        # 性质 3：确认帧之前的历史已清理
        assert all(f >= confirm for f in fresh._states)
        assert all(f >= confirm for f in fresh._inputs)
        assert fresh.confirmed() == confirm

    # 性质 2：两条独立引擎路径，同权威状态 + 同缓存输入 => 逐位相等
    e1 = PredictReplay(16, step=_dyn_step)
    e2 = PredictReplay(16, step=_dyn_step)
    cached = [{"dx": 1.5 * f, "force": -0.2} for f in range(8)]
    for f in range(8):
        e1.predict(f, cached[f])
        e2.predict(f, cached[f])
    e1.reconcile(3, direct[3])
    e2.reconcile(3, direct[3])
    assert e1.state() == e2.state()
    for f in range(8, 12):
        e1.predict(f, true_inputs[f])
        e2.predict(f, true_inputs[f])
        assert e1.state() == e2.state()

# ---------------------------------------------------------------------- #
# 2. 校正平滑：对账瞬间不跳变，相邻帧校正差有上界
# ---------------------------------------------------------------------- #
def test_smoothing_no_jump_and_bounded_per_frame_delta():
    p = PredictReplay(4, smooth=4)
    for f in range(4):
        p.predict(f, {"x": 1.0})
    assert p.state() == {"x": 4.0}

    render_before = p.render_state()
    # 服务器称帧 0 的权威状态 x=10（本地预测为 0），校正量 10
    assert p.reconcile(0, {"x": 10.0}) is True
    render_after = p.render_state()

    # 对账瞬间渲染状态不得跳变
    assert abs(render_after["x"] - render_before["x"]) <= EPS
    # 当前待消化校正量可测
    assert abs(p.correction() - 10.0) <= EPS
    bound = p.correction_step()
    assert bound == pytest.approx(10.0 / 4)
    assert bound > 0.0

    prev_corr = p.correction()
    prev_render = p.render_state()["x"]
    for f in range(4, 12):
        p.predict(f, {"x": 0.0})
        cur_corr = p.correction()
        # 校正量单调不增，且相邻帧校正差不超过上界
        assert cur_corr <= prev_corr + EPS
        assert prev_corr - cur_corr <= bound + EPS
        # 渲染状态同样不得出现超过（模拟步进 + 校正上界）的跳变
        assert p.render_state()["x"] >= prev_render - EPS
        prev_corr, prev_render = cur_corr, p.render_state()["x"]

    # 平滑窗口结束后校正量精确归零（无浮点残差）
    assert p.correction() == 0.0
    assert p.render_state() == p.state()
    assert p.state() == {"x": 14.0}


def test_smoothing_with_live_simulation_inputs():
    p = PredictReplay(8, smooth=5)
    for f in range(6):
        p.predict(f, {"x": 1.0})
    p.reconcile(1, {"x": 5.0})  # 预测 S1=1，权威 S1=5，校正量 4
    bound = p.correction_step()
    assert bound == pytest.approx(4.0 / 5)

    prev = p.correction()
    for f in range(6, 14):
        p.predict(f, {"x": 0.5})
        cur = p.correction()
        assert 0.0 <= prev - cur <= bound + EPS
        prev = cur
    assert p.correction() == 0.0


def test_zero_correction_keeps_render_stable():
    p = PredictReplay(4)
    for f in range(3):
        p.predict(f, {"x": 1.0})
    assert p.reconcile(0, {}) is False  # 与预测的 S0={} 完全一致
    assert p.correction() == 0.0
    assert p.render_state() == p.state()


# ---------------------------------------------------------------------- #
# 3. 回滚超过缓存深度 -> 拒绝报错，且引擎状态不被破坏
# ---------------------------------------------------------------------- #
def test_rollback_beyond_depth_rejected():
    depth = 4
    p = PredictReplay(depth)
    for f in range(depth + 3):  # 预测帧 0..6
        p.predict(f, {"x": float(f)})
    assert p.cached() == depth  # 帧 0..2 已淘汰

    snapshot_state = p.state()
    with pytest.raises(RollbackLimitError):
        p.reconcile(2, {"x": 0.0})
    # 报错是前置校验：引擎状态保持可用
    assert p.state() == snapshot_state

    # 恰好等于最旧缓存帧的回滚仍然允许
    assert p.reconcile(3, {"x": 99.0}) is True
    p.predict(7, {"x": 1.0})  # 引擎继续工作


def test_cached_never_exceeds_depth():
    p = PredictReplay(6)
    for f in range(50):
        p.predict(f, {"x": 0.25})
        assert p.cached() <= p.depth()
    assert p.cached() == 6


# ---------------------------------------------------------------------- #
# 4. 确认后旧输入清理，且不得再次回滚
# ---------------------------------------------------------------------- #
def test_confirmed_inputs_cleaned_and_no_rerollback():
    p = PredictReplay(8)
    for f in range(6):
        p.predict(f, {"x": 1.0})
    p.reconcile(2, {"x": 2.5})

    assert p.confirmed() == 2
    assert p.cached() == 4  # 仅保留帧 2..5 的输入
    for stale_frame in (0, 1):
        assert stale_frame not in p._inputs
        assert stale_frame not in p._states

    # 已确认帧及其之前的帧不得再次回滚 —— 报 IllegalFrameError，
    # 而不是 RollbackLimitError，两类错误可区分
    with pytest.raises(IllegalFrameError):
        p.reconcile(2, {"x": 3.0})
    with pytest.raises(IllegalFrameError):
        p.reconcile(0, {})

    # 向新的确认帧推进仍然合法
    assert isinstance(p.reconcile(3, {"x": 3.5}), bool)
    assert p.confirmed() == 3
    assert p.cached() == 3


def test_evicted_frame_cannot_be_confirmed():
    p = PredictReplay(3)
    for f in range(6):
        p.predict(f, {"x": 1.0})
    # 帧 0..2 已淘汰，对账帧 1 必须报深度错误
    with pytest.raises(RollbackLimitError):
        p.reconcile(1, {"x": 0.0})


def test_rollback_at_exact_depth_boundary():
    # 深度 d：最旧可回滚帧 = 当前帧 - d + 1，恰好命中时必须允许
    depth = 5
    p = PredictReplay(depth)
    for f in range(depth):  # 预测帧 0..4，缓存恰好满
        p.predict(f, {"x": 1.0})
    oldest = p.frame() - depth + 1  # = 0
    assert oldest == 0
    assert p.reconcile(oldest, {"x": 7.0}) is True
    assert p.confirmed() == oldest
    assert p.cached() == depth

    # 再多预测一帧后，帧 0 已确认，新的最旧缓存是帧 1
    p.predict(depth, {"x": 1.0})
    with pytest.raises(IllegalFrameError):
        p.reconcile(0, {})  # 已确认 -> 帧号错误，而非深度错误
    # 帧 1 重放后恰为 S0(=7)+I0(=1)=8，零校正也合法
    assert p.reconcile(1, {"x": 8.0}) is False
    assert p.confirmed() == 1


def test_rejected_rollback_leaves_engine_intact():
    p = PredictReplay(3)
    for f in range(7):
        p.predict(f, {"x": float(f)})
    before_inputs = dict(p._inputs)
    before_states = {k: dict(v) for k, v in p._states.items()}
    with pytest.raises(RollbackLimitError):
        p.reconcile(0, {"x": -99.0})
    assert p._inputs == before_inputs
    assert p._states == before_states
    # 引擎仍可正常预测与对账
    p.predict(7, {"x": 1.0})
    assert isinstance(p.reconcile(5, {"x": 1.0}), bool)


# ---------------------------------------------------------------------- #
# 5. 性能：10 万帧 <= 600 ms
# ---------------------------------------------------------------------- #
def test_performance_100k_frames():
    p = PredictReplay(64, smooth=16)
    t0 = time.perf_counter()
    for f in range(100_000):
        p.predict(f, {"x": 0.001 * (f % 97), "y": -0.0007 * (f % 13)})
        if f % 31 == 30:
            cur = p.state()
            p.reconcile(
                f - 30,
                {"x": cur["x"] + 0.05, "y": cur["y"] - 0.05},
            )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 600.0, "10 万帧耗时 %.1f ms 超过 600 ms" % elapsed_ms


# ---------------------------------------------------------------------- #
# 6. 非法帧号与非法缓存深度可区分
# ---------------------------------------------------------------------- #
def test_distinct_error_types():
    assert issubclass(IllegalCacheDepthError, ReplayError)
    assert issubclass(IllegalFrameError, ReplayError)
    assert issubclass(RollbackLimitError, ReplayError)
    assert issubclass(IllegalStateError, ReplayError)
    assert IllegalCacheDepthError is not IllegalFrameError

    for bad_depth in (0, -1, -100, 1.5, "8", True, None):
        with pytest.raises(IllegalCacheDepthError):
            PredictReplay(bad_depth)

    p = PredictReplay(4)
    with pytest.raises(IllegalFrameError):
        p.predict(-1, {})
    with pytest.raises(IllegalFrameError):
        p.predict(True, {})  # bool 不被当作合法帧号
    p.predict(0, {})
    with pytest.raises(IllegalFrameError):
        p.predict(0, {})  # 帧号必须严格递增
    with pytest.raises(IllegalFrameError):
        p.predict(2, {})  # 跳帧
    with pytest.raises(IllegalStateError):
        PredictReplay(4).predict(0, None)
    with pytest.raises(IllegalStateError):
        PredictReplay(4).predict(0, {"x": float("nan")})
    with pytest.raises(IllegalStateError):
        PredictReplay(4).predict(0, {"x": float("inf")})
    with pytest.raises(IllegalStateError):
        PredictReplay(4).reconcile(0, [("x", 1.0)])

    # 未来帧对账是帧号错误，与深度错误不同类
    p2 = PredictReplay(4)
    p2.predict(0, {})
    with pytest.raises(IllegalFrameError):
        p2.reconcile(5, {})


def test_smoke_style_reconcile_on_fresh_engine():
    # 冒烟测试风格：新引擎直接对账帧 0（权威状态先于预测到达）
    p = PredictReplay(8)
    assert isinstance(p.reconcile(0, {"k": 2.0}), bool)
    assert p.state() == {"k": 2.0}
    # 之后预测从帧 0 正常继续
    p.predict(0, {"k": 1.0})
    assert p.state() == {"k": 3.0}


# ---------------------------------------------------------------------- #
# 7. 确定性与输入隔离
# ---------------------------------------------------------------------- #
def test_determinism_across_instances():
    seq = [{"x": 0.1 * f, "y": -0.2 * f} for f in range(20)]

    def run():
        p = PredictReplay(8)
        for f, inp in enumerate(seq):
            p.predict(f, inp)
            if f % 5 == 4:
                p.reconcile(f - 2, dict(p.state()))
        return p.state()

    assert run() == run()


def test_input_dict_is_copied_not_aliased():
    p = PredictReplay(4)
    inp = {"x": 1.0}
    p.predict(0, inp)
    inp["x"] = 999.0  # 外部突变不得影响引擎缓存
    assert p.state() == {"x": 1.0}

    server = {"x": 7.0}
    p.reconcile(1, server)
    server["x"] = -1.0
    assert p.state()["x"] != -1.0


def test_accessors():
    p = PredictReplay(8, smooth=3)
    assert p.depth() == 8
    assert p.cached() == 0
    assert p.frame() == -1
    assert p.confirmed() == -1
    assert isinstance(p.state(), dict)
    assert isinstance(p.correction(), float)
    assert isinstance(p.cached(), int)
    p.predict(0, {"x": 1.0})
    assert p.frame() == 0
    assert p.cached() == 1
