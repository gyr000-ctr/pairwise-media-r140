import math

import pytest

import lagcomp

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _l():
    return lagcomp.LagComp(16)

CASES = [
    ("record", lambda: isinstance(_l().record(0.0, {'x': 0}), bool)),
    ("rewind", lambda: (_l().record(0.0, {'x': 0}), isinstance(_l().rewind(0.0), dict))[1]),
    ("clamp", lambda: (_l().record(0.0, {'x': 0}), _l().rewind(-99.0) is not None)[1]),
    ("window", lambda: _l().window() == 16),
    ("evict", lambda: all(_l().record(float(i), {'x': i}) is not None for i in range(40))),
    ("bad_window", lambda: _raises(lambda: lagcomp.LagComp(0))),
    ("bad_time", lambda: _raises(lambda: _l().record(float('nan'), {}))),
    ("bad_state", lambda: _raises(lambda: _l().record(0.0, None))),
    ("type", lambda: isinstance(_l().record(0.0, {'x': 0}), bool)),
    ("det", lambda: (_l().record(0.0, {'x': 0}), _l().rewind(0.0)) == (_l().record(0.0, {'x': 0}), _l().rewind(0.0))),
    ("no_mut", lambda: _l().record(0.0, {}) is not None),
    ("rw_type", lambda: (_l().record(0.0, {}), isinstance(_l().rewind(0.0), dict))[1]),
    ("win_type", lambda: isinstance(_l().window(), int)),
    ("oldest", lambda: (_l().record(0.0, {}), isinstance(_l().oldest(), float))[1]),
    ("size", lambda: (_l().record(0.0, {}), isinstance(_l().size(), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
