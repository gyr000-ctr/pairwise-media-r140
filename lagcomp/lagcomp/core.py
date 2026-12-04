"""lagcomp 核心：环形历史缓冲 + 时间戳线性插值回溯（仅使用 Python 标准库）。

设计要点
--------
- 历史帧保存在定长环形缓冲中（预分配数组 + head/count 指针），
  缓冲满后新帧覆盖最旧帧，记录与淘汰均为 O(1)。
- ``rewind`` 按时间戳在逻辑帧序上二分定位，做严格按时间戳的线性插值；
  查询时间恰好落在已记录帧上时原样返回该帧（端点逐位精确）。
- 查询时间超出历史范围时钳制到边界帧（早于最旧帧 -> 最旧帧，
  晚于最新帧 -> 最新帧），并通过可查询的钳制标记暴露。
- 非法窗口长度、非法时间戳、非法状态使用彼此可区分、且均为
  ``ValueError`` 子类的异常类型报错。
"""

import math

__all__ = [
    "LagComp",
    "LagCompError",
    "WindowError",
    "TimeError",
    "StateError",
]


class LagCompError(ValueError):
    """lagcomp 所有参数类错误的基类（本身仍是 ValueError）。"""


class WindowError(LagCompError):
    """非法历史窗口长度。"""


class TimeError(LagCompError):
    """非法时间戳或非法回溯时间。"""


class StateError(LagCompError):
    """非法帧状态。"""


def _is_finite_real(value):
    """有限实数（排除 bool、NaN、Inf 及非数值类型）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class LagComp:
    """固定窗口长度的延迟补偿历史缓冲。

    Parameters
    ----------
    window:
        环形缓冲容量，即最多保留的最近帧数，必须为正整数。
    """

    def __init__(self, window):
        if type(window) is not int or window <= 0:
            raise WindowError(
                "window must be a positive int, got %r" % (window,)
            )
        self._cap = window
        # 定长预分配数组构成环形缓冲，满后覆盖最旧帧，杜绝记录路径上的分配抖动。
        self._ts = [0.0] * window
        self._states = [None] * window
        self._head = 0  # 最旧帧所在物理槽位
        self._count = 0  # 当前持有帧数（<= window）
        self._clamped = False
        self.clamped_flag = False  # 与 clamped() 同步的属性式标记

    # ------------------------------------------------------------------ #
    # 状态查询
    # ------------------------------------------------------------------ #
    def window(self):
        """返回缓冲容量（正整数）。"""
        return self._cap

    def size(self):
        """返回当前缓冲内的帧数。"""
        return self._count

    def oldest(self):
        """返回最旧帧的时间戳（float）；无帧时返回 0.0。"""
        if self._count == 0:
            return 0.0
        return self._ts[self._head]

    def newest(self):
        """返回最新帧的时间戳（float）；无帧时返回 0.0。"""
        if self._count == 0:
            return 0.0
        return self._ts[(self._head + self._count - 1) % self._cap]

    def clamped(self):
        """返回最近一次 rewind 是否因超出历史范围而被钳制。"""
        return self._clamped

    def was_clamped(self):
        """clamped() 的别名，便于不同调用约定。"""
        return self._clamped

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def record(self, t, state):
        """记录一帧 ``(t, state)``，成功返回 True。

        时间戳必须是有限实数且严格递增；状态必须是 dict。
        缓冲满时淘汰最旧帧并在原槽位写入新帧。
        """
        if not _is_finite_real(t):
            raise TimeError(
                "record timestamp must be a finite real number, got %r" % (t,)
            )
        if not isinstance(state, dict):
            raise StateError(
                "state must be a dict, got %s" % type(state).__name__
            )

        ts = float(t)
        if self._count > 0:
            newest_slot = (self._head + self._count - 1) % self._cap
            if ts <= self._ts[newest_slot]:
                raise TimeError(
                    "timestamps must be strictly increasing; got %r after %r"
                    % (ts, self._ts[newest_slot])
                )

        if self._count < self._cap:
            slot = (self._head + self._count) % self._cap
            self._count += 1
        else:
            # 环形缓冲溢出：淘汰最旧帧，head 前移一格后复用其槽位。
            slot = self._head
            self._head = (self._head + 1) % self._cap

        self._ts[slot] = ts
        # 浅拷贝隔离外部变更（no_mut）。
        self._states[slot] = dict(state)
        return True

    # ------------------------------------------------------------------ #
    # 回溯
    # ------------------------------------------------------------------ #
    def _frame(self, logical):
        """逻辑帧序号（0=最旧）-> (时间戳, 状态)。"""
        physical = (self._head + logical) % self._cap
        return self._ts[physical], self._states[physical]

    def rewind(self, t):
        """回溯到时间 ``t`` 的状态，返回新的 dict。

        - ``t`` 恰好等于某帧时间戳：原样返回该帧状态（端点精确）。
        - 位于两帧之间：按时间戳线性插值。
        - 早于最旧帧 / 晚于最新帧：钳制到边界帧并置钳制标记。
        """
        if not _is_finite_real(t):
            raise TimeError(
                "rewind timestamp must be a finite real number, got %r" % (t,)
            )
        if self._count == 0:
            # 无历史可回溯：钳制到“空状态”并标记，保证空缓冲下也可安全调用。
            self._set_clamped(True)
            return {}

        ts = float(t)
        oldest_ts, oldest_state = self._frame(0)
        newest_ts, newest_state = self._frame(self._count - 1)

        # 超出历史范围：钳制到边界帧并标记。
        if ts < oldest_ts:
            self._set_clamped(True)
            return dict(oldest_state)
        if ts > newest_ts:
            self._set_clamped(True)
            return dict(newest_state)
        self._set_clamped(False)

        # 二分查找首个时间戳 >= ts 的逻辑帧。
        lo, hi = 0, self._count
        while lo < hi:
            mid = (lo + hi) // 2
            mid_ts, _ = self._frame(mid)
            if mid_ts < ts:
                lo = mid + 1
            else:
                hi = mid

        hit_ts, hit_state = self._frame(lo)
        if hit_ts == ts:
            # 端点精确：直接返回该帧拷贝，保证与逐帧最近状态逐位一致。
            return dict(hit_state)

        prev_ts, prev_state = self._frame(lo - 1)
        alpha = (ts - prev_ts) / (hit_ts - prev_ts)
        return self._interpolate(prev_state, hit_state, alpha)

    def _set_clamped(self, flag):
        self._clamped = flag
        self.clamped_flag = flag

    @staticmethod
    def _interpolate(state_a, state_b, alpha):
        """按 alpha 对两个状态字典做逐键线性插值。

        数值键：``a + (b - a) * alpha``；非数值键取时间上更近的一端
        （alpha 恰好为 0.5 时取较早帧，保证确定性）。
        """
        result = {}
        for key in set(state_a) | set(state_b):
            if key in state_a and key in state_b:
                a = state_a[key]
                b = state_b[key]
                numeric = (
                    isinstance(a, (int, float))
                    and isinstance(b, (int, float))
                    and not isinstance(a, bool)
                    and not isinstance(b, bool)
                )
                if not numeric:
                    # alpha == 0.5 取较早帧，保证确定性。
                    result[key] = a if alpha <= 0.5 else b
                elif alpha == 0.0:
                    result[key] = a
                elif alpha == 1.0:
                    result[key] = b
                else:
                    result[key] = a + (b - a) * alpha
            elif key in state_a:
                result[key] = state_a[key]
            else:
                result[key] = state_b[key]
        return result
