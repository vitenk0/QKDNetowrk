"""Sanity tests. Run with `python -m pytest tests` or `python tests/test_bb84.py`."""
import math
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qkd import FiberParams, preset, simulate, theory  # noqa: E402
from qkd.postprocessing import cascade, toeplitz_hash  # noqa: E402


def test_fiber_loss():
    f = FiberParams(length_km=50, attenuation_db_per_km=0.2, connector_loss_db=1.0,
                    splice_loss_db=0.1, splice_spacing_km=10)
    assert f.splice_count() == 4
    assert math.isclose(f.loss_db(), 10 + 1 + 0.4)
    assert math.isclose(f.transmittance(), 10 ** (-1.14))


def test_toeplitz_matches_direct():
    rng = np.random.default_rng(0)
    n, m = 300, 77
    x = rng.integers(0, 2, n, dtype=np.uint8)
    seed = rng.integers(0, 2, n + m - 1, dtype=np.uint8)
    T = np.array([[seed[i - j + n - 1] for j in range(n)] for i in range(m)])
    assert np.array_equal(toeplitz_hash(x, m, seed), (T @ x) % 2)


def test_cascade_corrects():
    rng = np.random.default_rng(1)
    n, q = 20000, 0.04
    a = rng.integers(0, 2, n, dtype=np.uint8)
    b = a ^ (rng.random(n) < q).astype(np.uint8)
    bc, leak = cascade(a, b, q, 4, rng)
    assert np.array_equal(a, bc)
    f = leak / (n * (-q * math.log2(q) - (1 - q) * math.log2(1 - q)))
    assert 1.0 < f < 1.4


def test_gain_and_qber_match_theory():
    sp = preset("gys").with_distance(5).with_mu(0.3)
    sp = replace(sp, protocol=replace(sp.protocol, n_pulses=10_000_000, seed=5))
    res = simulate(sp)
    s = theory.stats(sp)
    assert abs(res.gain - s.Q) / s.Q < 0.03
    assert abs(res.qber_true - s.E) < 0.01
    assert res.keys_match or res.final_key_length == 0


def test_dead_time_reduces_gain():
    sp = preset("gys").with_distance(0).with_mu(0.5)
    sp = replace(sp, receiver=replace(sp.receiver, detector_efficiency=0.5, dead_time_gates=50),
                 protocol=replace(sp.protocol, n_pulses=2_000_000, seed=6))
    res = simulate(sp)
    assert res.gain < 0.8 * theory.stats(sp).Q


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
