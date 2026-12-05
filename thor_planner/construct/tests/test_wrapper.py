"""Offline checks for the construct wrapper. Skipped when ai2thor is absent."""

import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("ai2thor")

CONSTRUCT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONSTRUCT))


def _fresh(name):
    sys.modules.pop(name, None)


def test_import_accepts_wrapper_flags():
    sys.argv = ["generate.py", "--per-level", "2", "--out", "x", "--seed", "1"]
    _fresh("generate")
    _fresh("make_construct")
    import generate
    import make_construct as mc

    assert mc.PER_LEVEL == 2
    assert mc.OUT == Path("x")
    assert mc.rng.getstate() == random.Random(1).getstate()
    assert generate.mc.PER_LEVEL == 2


def test_wrapped_step_records_spawn_kwargs():
    sys.argv = ["generate.py"]
    _fresh("generate")
    _fresh("make_construct")
    import generate  # noqa: F401
    import make_construct as mc

    class Controller:
        def __init__(self):
            self.calls = []

        def step(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return "passed"

    sim = mc.Sim.__new__(mc.Sim)
    sim.c = Controller()
    assert sim.step("GetReachablePositions") == "passed"
    assert sim.c.calls == [(("GetReachablePositions",), {})]
    assert not hasattr(sim, "last_spawn")
    assert sim.step("InitialRandomSpawn", randomSeed=4, forceVisible=True) == "passed"
    assert sim.last_spawn == {"randomSeed": 4, "forceVisible": True}
    assert sim.c.calls[-1] == (("InitialRandomSpawn",), {"randomSeed": 4, "forceVisible": True})
