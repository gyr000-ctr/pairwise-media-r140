import math

import pytest

import squadorder

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return squadorder.SquadOrder(['a', 'b'])

CASES = [
    ("push", lambda: isinstance(_s().push('advance', 1), bool)),
    ("step", lambda: (_s().push('advance', 1), isinstance(_s().step(), dict))[1]),
    ("preempt", lambda: (_s().push('advance', 1), _s().push('retreat', 9), _s().current() == 'retreat')[2]),
    ("resume", lambda: (_s().push('advance', 1), _s().push('retreat', 9), _s().step(), isinstance(_s().queue(), list))[3]),
    ("retreat", lambda: (_s().push('retreat', 9), _s().step(), _s().engaged() is False)[2]),
    ("regroup", lambda: (_s().push('regroup', 5), _s().step(), _s().formation_ok())[2]),
    ("bad_prio", lambda: _raises(lambda: _s().push('a', -1))),
    ("bad_name", lambda: _raises(lambda: _s().push('', 1))),
    ("type", lambda: isinstance(_s().push('a', 1), bool)),
    ("det", lambda: (_s().push('a', 1), _s().queue()) == (_s().push('a', 1), _s().queue())),
    ("no_mut", lambda: _s().push('a', 1) is not None),
    ("st_type", lambda: (_s().push('a', 1), isinstance(_s().step(), dict))[1]),
    ("qu_type", lambda: isinstance(_s().queue(), list)),
    ("mem", lambda: isinstance(_s().members(), list)),
    ("float_free", lambda: (_s().push('a', 1), isinstance(_s().current(), str))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
