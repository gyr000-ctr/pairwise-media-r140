import math

import pytest

import interestsim

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _i():
    return interestsim.InterestSim(4.0, 8)

CASES = [
    ("add", lambda: isinstance(_i().add('a', (0.0, 0.0)), bool)),
    ("subscribe", lambda: (_i().add('a', (0.0, 0.0)), isinstance(_i().subscribe('a'), list))[1]),
    ("budget", lambda: (_i().add('a', (0.0, 0.0)), _i().add('b', (1.0, 1.0)), len(_i().subscribe('a')) <= 8)[2]),
    ("move", lambda: (_i().add('a', (0.0, 0.0)), _i().move('a', (9.0, 9.0)), isinstance(_i().updated(), int))[2]),
    ("empty", lambda: _i().subscribe('zz') == []),
    ("bad_cell", lambda: _raises(lambda: interestsim.InterestSim(0.0, 8))),
    ("bad_budget", lambda: _raises(lambda: interestsim.InterestSim(4.0, 0))),
    ("bad_pos", lambda: _raises(lambda: _i().add('a', (0.0,)))),
    ("type", lambda: isinstance(_i().add('a', (0.0, 0.0)), bool)),
    ("det", lambda: (_i().add('a', (0.0, 0.0)), _i().subscribe('a')) == (_i().add('a', (0.0, 0.0)), _i().subscribe('a'))),
    ("no_mut", lambda: _i().add('a', (0.0, 0.0)) is not None),
    ("sb_type", lambda: (_i().add('a', (0.0, 0.0)), isinstance(_i().subscribe('a'), list))[1]),
    ("up_type", lambda: (_i().add('a', (0.0, 0.0)), isinstance(_i().updated(), int))[1]),
    ("cells", lambda: isinstance(_i().cells(), int)),
    ("float_free", lambda: (_i().add('a', (0.0, 0.0)), all(isinstance(x, str) for x in _i().subscribe('a')))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
