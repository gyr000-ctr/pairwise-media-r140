"""题面约束级测试（不替代 tests/test_core.py 的模板用例）。"""

import random
import time

import pytest

import squadorder
from squadorder import (
    SquadOrder,
    InvalidOrderError,
    InvalidPriorityError,
)

EPS = 1e-12


def _fresh(members=("a", "b", "c", "d")):
    return SquadOrder(list(members))


# --------------------------------------------------------------------- #
# 出队顺序 == (优先级降序, 提交序) 全排序
# --------------------------------------------------------------------- #
def test_dequeue_matches_total_order():
    s = _fresh()
    rng = random.Random(42)
    pushed = []
    for i in range(500):
        name = "o%d" % i
        prio = rng.randint(0, 9)
        s.push(name, prio)
        pushed.append((prio, i, name))

    expected = sorted(pushed, key=lambda t: (-t[0], t[1]))
    got = []
    # 取空所有指令（每条至少 1 步完成；用足够多的 step 排空）
    for _ in range(500 * 4):
        r = s.step()
        if r.get("finished"):
            got.append(r["name"])
        if len(got) == len(pushed):
            break

    assert got == [name for _, _, name in expected]
    assert s.queue() == []


def test_queue_view_order_without_mutation():
    s = _fresh()
    s.push("a", 5)
    s.push("b", 1)
    s.push("c", 9)   # 抢占 a
    s.push("d", 5)
    # 执行中是抢占者 c；a 带旧提交序回到待执行队列
    assert s.current() == "c"
    # 待执行队列按 (优先级降序, 提交序) 全排序
    assert s.queue() == ["a", "d", "b"]
    # 视图重复调用保持确定且不改变内部状态
    assert s.queue() == s.queue()


# --------------------------------------------------------------------- #
# 抢占：被抢占指令回到队首且保留进度
# --------------------------------------------------------------------- #
def test_preempt_keeps_progress_and_front_position():
    s = _fresh()
    s.push("advance", 2)          # 当前指令
    s.step()                      # advance 进度 1/3
    assert s.progress() == 1

    s.push("retreat", 8)          # 高优先级抢占
    assert s.current() == "retreat"

    pending = s.queue_detail()
    assert [o["name"] for o in pending] == ["advance"]
    adv = pending[0]
    assert adv["progress"] == 1           # 进度保留
    assert adv["remaining"] == 2

    # 再入一条与被抢占指令同优先级的新指令，验证其凭旧提交序排在队首
    s.push("regroup", 2)
    assert s.queue() == ["advance", "regroup"]
    assert s.queue_detail()[0]["name"] == "advance"
    assert s.queue_detail()[0]["progress"] == 1

    # retreat 完成后，advance 在队首恢复且接着旧进度执行（再走 2 步即完成）
    for _ in range(3):
        s.step()
    assert s.current() == "advance"
    assert s.progress() == 1
    r1 = s.step()
    assert r1["progress"] == 2
    r2 = s.step()
    assert r2["progress"] == 3 and r2["finished"] is True


def test_equal_priority_no_preemption():
    s = _fresh()
    s.push("advance", 5)
    s.push("regroup", 5)
    assert s.current() == "advance"       # 同优先级不抢占
    assert s.queue() == ["regroup"]


def test_lower_priority_queued_behind():
    s = _fresh()
    s.push("advance", 7)
    s.push("regroup", 1)
    assert s.current() == "advance"
    assert s.queue() == ["regroup"]


# --------------------------------------------------------------------- #
# 撤退：全队退出交战并保持编队槽位
# --------------------------------------------------------------------- #
def test_retreat_disengages_and_keeps_slots():
    members = ["a", "b", "c"]
    s = SquadOrder(members)
    s.push("advance", 4)
    for _ in range(3):
        s.step()
    assert s.engaged() is True

    slots_before = s.slots()
    pos_before = s.positions()
    s.push("retreat", 9)
    s.step()
    assert s.engaged() is False           # 立即退出交战
    assert s.slots() == slots_before      # 槽位不变
    for m in members:                     # 位置仅整体平移，间距不变
        assert abs(s.positions()[m] - (pos_before[m] - 1.0)) <= EPS
    assert s.formation_ok() is True


def test_retreat_holds_formation_through_completion():
    members = ["x", "y", "z"]
    s = SquadOrder(members)
    s.push("retreat", 6)
    for _ in range(3):
        s.step()
    assert s.engaged() is False
    assert s.slots() == {"x": 0, "y": 1, "z": 2}
    assert s.formation_ok() is True
    assert s.members() == members


# --------------------------------------------------------------------- #
# 重组：恢复原编队、不丢成员（1e-12）
# --------------------------------------------------------------------- #
def test_regroup_restores_formation_within_tolerance():
    members = ["a", "b", "c", "d"]
    s = SquadOrder(members)
    s.push("advance", 3)
    for _ in range(3):
        s.step()
    moved = s.positions()
    assert all(abs(moved[m] - float(i)) > EPS for i, m in enumerate(members))

    s.push("regroup", 5)
    for _ in range(2):
        s.step()

    assert s.members() == members                      # 不丢成员
    assert set(s.slots()) == set(members)
    for i, m in enumerate(members):
        assert s.slots()[m] == i
        assert abs(s.positions()[m] - float(i)) <= EPS  # 位置复位
    assert s.formation_ok() is True


def test_formation_membership_exact():
    s = _fresh(["p", "q", "r"])
    assert s.formation_ok()
    s.push("regroup", 2)
    s.step()
    assert sorted(s.members()) == ["p", "q", "r"]
    assert len(s.slots()) == 3
    assert len(set(s.slots().values())) == 3          # 槽位无冲突


# --------------------------------------------------------------------- #
# 非法指令 / 非法优先级：可区分报错
# --------------------------------------------------------------------- #
def test_distinguishable_errors():
    s = _fresh()
    with pytest.raises(InvalidOrderError):
        s.push("", 1)
    with pytest.raises(InvalidOrderError):
        s.push(None, 1)
    with pytest.raises(InvalidPriorityError):
        s.push("advance", -1)
    with pytest.raises(InvalidPriorityError):
        s.push("advance", 10)
    with pytest.raises(InvalidPriorityError):
        s.push("advance", 1.5)
    with pytest.raises(InvalidPriorityError):
        s.push("advance", True)
    # 两者都是 ValueError 的子类（模板用 ValueError 兜底）
    assert issubclass(InvalidOrderError, ValueError)
    assert issubclass(InvalidPriorityError, ValueError)
    # 且彼此可区分
    assert not issubclass(InvalidOrderError, InvalidPriorityError)
    # 报错后队列仍可用
    assert s.queue() == []
    assert s.push("advance", 1) is True


def test_valid_priority_boundaries():
    s = _fresh()
    assert s.push("lo", 0) is True
    assert s.push("hi", 9) is True


# --------------------------------------------------------------------- #
# 确定性 / 无浮点排序
# --------------------------------------------------------------------- #
def test_deterministic_identical_runs():
    def run():
        s = _fresh()
        for i in range(20):
            s.push("n%d" % i, (i * 7) % 10)
        return s.queue()

    assert run() == run()


def test_step_result_shape():
    s = _fresh()
    s.push("advance", 1)
    r = s.step()
    assert isinstance(r, dict)
    assert {"name", "progress", "duration", "finished", "engaged"} <= set(r)
    assert r["name"] == "advance"
    assert r["progress"] == 1


def test_idle_step_safe():
    s = _fresh()
    r = s.step()
    assert isinstance(r, dict)
    assert r["idle"] is True
    assert s.queue() == []


# --------------------------------------------------------------------- #
# 性能：10 万条指令
# --------------------------------------------------------------------- #
def test_100k_orders_under_500ms():
    s = _fresh(["m1", "m2"])
    rng = random.Random(7)
    n = 100_000
    t0 = time.perf_counter()
    for i in range(n):
        s.push("o%d" % i, rng.randint(0, 9))
    t_push = time.perf_counter() - t0

    t0 = time.perf_counter()
    # 排空（每指令 duration 2~3，足够步数）；pending() 为 O(1)
    steps = 0
    max_steps = n * 4
    while steps < max_steps:
        s.step()
        steps += 1
        if s.pending() == 0 and s.progress() == 0:
            break
    t_drain = time.perf_counter() - t0

    assert s.pending() == 0
    assert t_push < 0.5
    assert (t_push + t_drain) < 0.5
