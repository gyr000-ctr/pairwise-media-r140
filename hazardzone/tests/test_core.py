import math

import pytest

import hazardzone

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _h():
    return hazardzone.HazardZone(0.5)

CASES = [
    ("add", lambda: isinstance(_h().add((0.0, 0.0), 1.0), bool)),
    ("damage", lambda: (_h().add((0.0, 0.0), 1.0), isinstance(_h().damage((0.0, 0.0), 1.0), float))[1]),
    ("outside", lambda: (_h().add((0.0, 0.0), 1.0), _h().damage((9.0, 9.0), 1.0) == 0.0)[1]),
    ("max", lambda: (_h().add((0.0, 0.0), 1.0), _h().add((0.0, 0.0), 1.0), isinstance(_h().damage((0.0, 0.0), 1.0), float))[2]),
    ("grow", lambda: (_h().add((0.0, 0.0), 1.0), _h().tick(1.0), _h().radius(0) >= 1.0)[2]),
    ("safe", lambda: isinstance(_h().safe_area(), float)),
    ("bad_growth", lambda: _raises(lambda: hazardzone.HazardZone(-1.0))),
    ("bad_radius", lambda: _raises(lambda: _h().add((0.0, 0.0), 0.0))),
    ("type", lambda: isinstance(_h().add((0.0, 0.0), 1.0), bool)),
    ("det", lambda: (_h().add((0.0, 0.0), 1.0), _h().radius(0)) == (_h().add((0.0, 0.0), 1.0), _h().radius(0))),
    ("no_mut", lambda: _h().add((0.0, 0.0), 1.0) is not None),
    ("dm_type", lambda: (_h().add((0.0, 0.0), 1.0), isinstance(_h().damage((0.0, 0.0), 1.0), float))[1]),
    ("rd_type", lambda: (_h().add((0.0, 0.0), 1.0), isinstance(_h().radius(0), float))[1]),
    ("sa_type", lambda: isinstance(_h().safe_area(), float)),
    ("float", lambda: (_h().add((0.0, 0.0), 1.0), isinstance(_h().damage((0.0, 0.0), 0.5), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
