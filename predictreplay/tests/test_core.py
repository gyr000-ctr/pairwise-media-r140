import math

import pytest

import predictreplay

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return predictreplay.PredictReplay(8)

CASES = [
    ("predict", lambda: isinstance(_p().predict(0, {'k': 1}), bool)),
    ("reconcile", lambda: (_p().predict(0, {'k': 1}), isinstance(_p().reconcile(0, {'k': 2}), bool))[1]),
    ("state", lambda: (_p().predict(0, {'k': 1}), isinstance(_p().state(), dict))[1]),
    ("correction", lambda: (_p().predict(0, {'k': 1}), _p().reconcile(0, {'k': 2}), isinstance(_p().correction(), float))[2]),
    ("cached", lambda: (_p().predict(0, {'k': 1}), isinstance(_p().cached(), int))[1]),
    ("bad_depth", lambda: _raises(lambda: predictreplay.PredictReplay(0))),
    ("bad_frame", lambda: _raises(lambda: _p().predict(-1, {}))),
    ("bad_input", lambda: _raises(lambda: _p().predict(0, None))),
    ("type", lambda: isinstance(_p().predict(0, {'k': 1}), bool)),
    ("det", lambda: (_p().predict(0, {'k': 1}), _p().state()) == (_p().predict(0, {'k': 1}), _p().state())),
    ("no_mut", lambda: _p().predict(0, {'k': 1}) is not None),
    ("st_type", lambda: (_p().predict(0, {'k': 1}), isinstance(_p().state(), dict))[1]),
    ("co_type", lambda: (_p().predict(0, {'k': 1}), _p().reconcile(0, {'k': 2}), isinstance(_p().correction(), float))[2]),
    ("ca_type", lambda: (_p().predict(0, {'k': 1}), isinstance(_p().cached(), int))[1]),
    ("depth", lambda: _p().depth() == 8),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
