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


def test_dead_time():
    sp = preset("gys").with_distance(0).with_mu(0.5)
    sp = replace(sp, receiver=replace(sp.receiver, detector_efficiency=0.5, dead_time_gates=50),
                 protocol=replace(sp.protocol, n_pulses=2_000_000, seed=6))
    s = theory.stats(sp)
    # Global dead time: gain per *armed* gate is unbiased; armed fraction = 1/(1+QD).
    res = simulate(sp)
    assert abs(res.gain - s.Q) / s.Q < 0.03
    assert abs(res.n_active_gates / res.n_pulses - s.active) < 0.01
    # Per-detector dead time: blind gates are not discarded, so gain drops.
    sp2 = replace(sp, receiver=replace(sp.receiver, dead_time_mode="per_detector"))
    assert simulate(sp2).gain < 0.8 * s.Q


def test_decoy_bounds_honest_channel():
    # With exact (theoretical) gains, the vacuum+weak bounds must be valid: Y1_L <= Y1, e1_U >= e1.
    from qkd.decoy import vacuum_weak_bounds
    sp = preset("gys").with_distance(50)
    s, sn = theory.stats(sp, 0.5), theory.stats(sp, 0.1)
    est = vacuum_weak_bounds(0.5, 0.1, s.Q, sn.Q, sn.E, s.Y0)
    assert 0.9 * s.Y1 < est.Y1_L <= s.Y1 * 1.0001
    assert s.e1 * 0.9999 <= est.e1_U < 1.3 * s.e1


def test_pns_attack():
    from qkd.bb84 import BB84Simulation
    from qkd.eve import PNSAttack
    base = preset("gys").with_distance(80)
    base = replace(base, protocol=replace(base.protocol, n_pulses=20_000_000, seed=8))
    # Naive analysis: Eve reproduces the honest gain and learns the whole key.
    sp = replace(base, protocol=replace(base.protocol, security="naive")).with_mu(0.1)
    honest = theory.stats(sp).Q
    res = BB84Simulation(sp, PNSAttack(sp.fiber, sp.receiver, 0.1)).run()
    assert abs(res.gain - honest) / honest < 0.05
    assert res.final_key_length > 0 and res.eve_info_final > 0.9 * res.final_key_length
    # Decoy analysis: the attack leaves no certified single photons -> no key.
    sp = base.with_mu(0.45).with_decoy()
    res = BB84Simulation(sp, PNSAttack(sp.fiber, sp.receiver, 0.45)).run()
    assert res.final_key_length == 0 and res.omega < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
