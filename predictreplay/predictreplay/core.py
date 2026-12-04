"""predictreplay 核心实现：输入预测 + 状态回滚 + 校正平滑（仅标准库）。

帧约定
------
``S[f]`` 表示第 ``f`` 帧的世界状态，``S[0]`` 为初始状态（空字典）；
输入 ``I[f]`` 通过步进函数 ``step(S[f], I[f]) -> S[f+1]`` 把状态推进一帧。

- :meth:`PredictReplay.predict` 缓存本地输入并立即预测下一帧状态；
- :meth:`PredictReplay.reconcile` 收到服务器权威状态后回滚到确认帧，
  用缓存输入确定性重放到当前帧；
- 预测误差以渲染偏移的形式线性平滑回插，模拟状态本身保持确定性。
"""

import math

__all__ = [
    "PredictReplay",
    "ReplayError",
    "IllegalCacheDepthError",
    "IllegalFrameError",
    "RollbackLimitError",
    "IllegalStateError",
]


class ReplayError(ValueError):
    """所有 predictreplay 错误的基类（同时是 ``ValueError``）。"""


class IllegalCacheDepthError(ReplayError):
    """非法缓存深度（非正整数等）。"""


class IllegalFrameError(ReplayError):
    """非法帧号（负数、非整数、乱序、未来帧、已确认帧等）。"""


class RollbackLimitError(ReplayError):
    """请求回滚的帧数超过缓存深度，对应历史输入已被淘汰。"""


class IllegalStateError(ReplayError):
    """非法预测输入或服务器状态（非字典、非数值、NaN/Inf 等）。"""


def _is_int(value):
    """严格整数判断：显式拒绝 ``bool``。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return not (math.isnan(number) or math.isinf(number))


def _default_step(state, inp):
    """默认确定性步进：按字段累加输入量（缺失字段视为 0）。"""
    new_state = dict(state)
    for key, value in inp.items():
        new_state[key] = new_state.get(key, 0.0) + value
    return new_state


def _norm(mapping):
    total = 0.0
    for value in mapping.values():
        total += value * value
    return math.sqrt(total)


def _norm_diff(a, b):
    total = 0.0
    for key in set(a) | set(b):
        diff = a.get(key, 0.0) - b.get(key, 0.0)
        total += diff * diff
    return math.sqrt(total)


class PredictReplay:
    """输入预测 / 状态回滚 / 校正平滑引擎。

    Parameters
    ----------
    depth:
        输入缓存深度（正整数）。回滚帧数超过该深度时抛出
        :class:`RollbackLimitError`。
    step:
        可选的自定义确定性步进函数 ``step(state, inp) -> new_state``。
        默认为按字段累加。为保证重放逐字段一致，步进函数必须是纯函数，
        且不依赖调用次数以外的任何外部状态。
    smooth:
        校正平滑窗口（正整数，默认等于 ``depth``）。对账产生的渲染偏移
        在后续 ``smooth`` 个预测帧内线性衰减到 0。
    """

    def __init__(self, depth, step=None, smooth=None):
        if not _is_int(depth) or depth < 1:
            raise IllegalCacheDepthError(
                "缓存深度必须是正整数，收到: %r" % (depth,)
            )
        if smooth is None:
            smooth = depth
        if not _is_int(smooth) or smooth < 1:
            raise ReplayError("平滑窗口必须是正整数，收到: %r" % (smooth,))
        if step is not None and not callable(step):
            raise ReplayError("step 必须是可调用对象")

        self._depth = depth
        self._smooth = smooth
        self._step = step if step is not None else _default_step

        # 帧 -> 该帧输入 I[f]（仅保留未确认且未被淘汰的帧）
        self._inputs = {}
        # 帧 -> 该帧状态 S[f]
        self._states = {0: {}}
        self._confirmed = -1   # 已确认的最高帧
        self._frame = -1       # 已预测的最高帧（I 的帧号）

        # 校正平滑：渲染状态 = 模拟状态 + 偏移
        self._offset = {}        # 当前渲染偏移
        self._offset0 = {}       # 本次对账建立偏移时的初始值
        self._offset_left = 0    # 剩余平滑帧数
        self._correction_step = 0.0  # 相邻帧校正差的上界（可测）

    # ------------------------------------------------------------------ #
    # 输入预测
    # ------------------------------------------------------------------ #
    def predict(self, frame, inp):
        """缓存第 ``frame`` 帧的本地输入并预测下一帧状态。

        帧号必须从 0 开始严格递增；输入必须是字段名到有限数值的字典。
        成功返回 ``True``。
        """
        if not _is_int(frame) or frame < 0:
            raise IllegalFrameError("非法帧号: %r" % (frame,))
        if frame != self._frame + 1:
            raise IllegalFrameError(
                "帧号必须严格递增：期望 %d，收到 %d" % (self._frame + 1, frame)
            )
        self._validate_mapping(inp, "预测输入")
        stored = {key: float(value) for key, value in inp.items()}

        self._inputs[frame] = stored
        self._states[frame + 1] = self._step(
            self._states[self._frame + 1], stored
        )
        self._frame = frame

        self._advance_smoothing()
        self._evict()
        return True

    # ------------------------------------------------------------------ #
    # 服务器对账：回滚 + 重放 + 校正平滑
    # ------------------------------------------------------------------ #
    def reconcile(self, frame, state):
        """用服务器权威状态对账。

        回滚到第 ``frame`` 帧，替换为服务器状态后用缓存输入重放到当前帧。
        返回是否发生了非零校正（``bool``）。

        - 非法帧号（负数、未来帧、已确认帧）-> :class:`IllegalFrameError`
        - 回滚距离超过缓存深度 -> :class:`RollbackLimitError`
        - 非法状态 -> :class:`IllegalStateError`
        """
        if not _is_int(frame) or frame < 0:
            raise IllegalFrameError("非法帧号: %r" % (frame,))
        if frame > self._frame + 1:
            raise IllegalFrameError(
                "不能对账未预测的未来帧 %d（当前帧 %d）" % (frame, self._frame)
            )
        if frame <= self._confirmed:
            raise IllegalFrameError(
                "帧 %d 已确认（最高确认帧 %d），旧输入已清理，不得再次回滚"
                % (frame, self._confirmed)
            )
        # frame <= _frame 时需要历史状态才能回滚；若已被淘汰则超出深度。
        # frame == _frame + 1 时没有更晚的本地输入，直接安装权威状态即可。
        if frame <= self._frame and frame not in self._states:
            raise RollbackLimitError(
                "回滚到帧 %d 需要 %d 帧历史，超过缓存深度 %d"
                % (frame, self._frame - frame, self._depth)
            )

        self._validate_mapping(state, "服务器状态")
        server_state = {key: float(value) for key, value in state.items()}
        corrected = (
            _norm_diff(server_state, self._states.get(frame, {})) > 0.0
        )

        # 对账前的当前帧渲染值（含尚未消化完的旧偏移），对账瞬间必须保持不变
        rendered_before = self.render_state()

        # 回滚：替换权威状态，再用缓存输入确定性重放到当前帧 S[_frame+1]
        self._states[frame] = server_state
        current = server_state
        for f in range(frame, self._frame + 1):
            current = self._step(current, self._inputs[f])
            self._states[f + 1] = current
        new_sim = dict(current)

        # 确认：清理确认帧之前的旧输入与旧状态
        self._confirmed = frame
        for stale in [f for f in self._inputs if f < frame]:
            del self._inputs[stale]
        for stale in [f for f in self._states if f < frame]:
            del self._states[stale]

        # 新偏移 = 对账前渲染值 - 重放后的新模拟值（同一当前帧）。
        # 这样 render = new_sim + new_offset 与对账前逐字段相等，渲染不跳变；
        # 之后偏移在 smooth 个预测帧内线性衰减到 0。
        new_offset = {}
        for key in set(rendered_before) | set(new_sim):
            value = rendered_before.get(key, 0.0) - new_sim.get(key, 0.0)
            if value != 0.0:
                new_offset[key] = value

        # 建立新的平滑偏移，线性衰减到 0
        self._offset0 = new_offset
        self._offset = dict(new_offset)
        self._offset_left = self._smooth if new_offset else 0
        self._correction_step = (
            _norm(new_offset) / self._smooth if new_offset else 0.0
        )

        return corrected

    # ------------------------------------------------------------------ #
    # 状态与观测
    # ------------------------------------------------------------------ #
    def state(self):
        """当前帧的确定性模拟状态（字典副本）。"""
        return dict(self._states[self._frame + 1])

    def render_state(self):
        """当前帧的渲染状态 = 模拟状态 + 平滑校正偏移（字典副本）。"""
        rendered = self.state()
        for key, value in self._offset.items():
            rendered[key] = rendered.get(key, 0.0) + value
        return rendered

    def correction(self):
        """当前待消化的校正量（渲染偏移的 L2 模，``float``）。"""
        return float(_norm(self._offset))

    def correction_step(self):
        """相邻帧校正差的上界：初始偏移模 / 平滑窗口（``float``）。"""
        return float(self._correction_step)

    def cached(self):
        """当前缓存的输入帧数（``int``）。"""
        return len(self._inputs)

    def depth(self):
        """缓存深度（``int``）。"""
        return self._depth

    def frame(self):
        """已预测的最高帧号（未预测时为 -1）。"""
        return self._frame

    def confirmed(self):
        """已确认的最高帧号（未确认时为 -1）。"""
        return self._confirmed

    # ------------------------------------------------------------------ #
    # 内部实现
    # ------------------------------------------------------------------ #
    def _advance_smoothing(self):
        """每预测一帧，把渲染偏移向 0 线性推进一步。"""
        if self._offset_left <= 0:
            return
        self._offset_left -= 1
        if self._offset_left == 0:
            # 显式归零，避免浮点残差
            self._offset = {}
            self._offset0 = {}
            self._correction_step = 0.0
            return
        ratio = self._offset_left / self._smooth
        self._offset = {
            key: value * ratio for key, value in self._offset0.items()
        }

    def _evict(self):
        """缓存超出深度时淘汰最旧的输入及其对应状态。"""
        overflow = len(self._inputs) - self._depth
        if overflow <= 0:
            return
        oldest = self._frame - len(self._inputs) + 1
        for _ in range(overflow):
            del self._inputs[oldest]
            self._states.pop(oldest, None)
            oldest += 1

    @staticmethod
    def _validate_mapping(mapping, what):
        if not isinstance(mapping, dict):
            raise IllegalStateError("%s必须是字典，收到: %r" % (what, mapping))
        for key, value in mapping.items():
            if not _is_finite_number(value):
                raise IllegalStateError(
                    "%s字段 %r 的值必须是有限数值，收到: %r" % (what, key, value)
                )
