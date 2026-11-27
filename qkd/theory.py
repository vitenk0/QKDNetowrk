"""Analytic (asymptotic) model of BB84 over a lossy channel.

Follows Lo, Ma & Chen, "Decoy State Quantum Key Distribution",
PRL 94, 230504 (2005), arXiv:quant-ph/0411004.  Equation numbers below refer
to that paper.

    eta      = T_fiber * eta_Bob                     overall transmission
    eta_n    = 1 - (1 - eta)^n                       (7)
    Y_n      = eta_n + p_dark,   Y_0 = p_dark        (6)  [cross term neglected]
    e_n      = (e_det * eta_n + p_dark/2) / Y_n      (8),  e_0 = 1/2
    Q_mu     = sum_n Y_n e^-mu mu^n/n!               (2)  = Y0 + 1 - e^{-eta mu}
    E_mu Q_mu = sum_n e_n Y_n e^-mu mu^n/n!          (3)  = Y0/2 + e_det (1 - e^{-eta mu})
    Q_1      = Y_1 mu e^-mu                          (10)

Key rates (bits per pulse sent):
    decoy (11): S = q { -Q_mu f H2(E_mu) + Q_1 [1 - H2(e_1)] }
    GLLP  (12): S = q { -Q_mu f H2(E_mu) + Q_mu Omega [1 - H2(E_mu/Omega)] },
                1 - Omega = p_multi / Q_mu  (13)
The paper takes q = 1 ("for simplicity") and writes (12) at the Shannon limit
(f = 1).  Here q defaults to the actual sifting factor of the configured
protocol (1/2 for standard BB84) and f to ``ProtocolParams.f_ec``, so the theory
is comparable with the Monte Carlo; pass q=1 (and f=1 for GLLP) to reproduce
the paper's conventions exactly.

Upper bound: when e_1 >= 1/4 the single-photon statistics can be reproduced by
an intercept-resend attack, so no secure key is possible (208 km for GYS).

Global (non-paralysable) dead time of D gates is included as a throughput
factor: Bob is armed for a fraction 1/(1 + Q*D) of the gates, and only armed
gates count.  Afterpulsing is captured only by the Monte Carlo simulation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import SystemParams
from .postprocessing import h2

E1_INSECURE = 0.25  # e_1 at which intercept-resend reproduces Bob's single-photon data


@dataclass
class ChannelStats:
    eta: float       # overall single-photon detection probability
    Y0: float        # background yield p_dark (whole receiver)
    Q: float         # gain of the signal state, Eq. (2)
    E: float         # QBER of the signal state, Eq. (3)
    Y1: float        # single-photon yield, Eq. (6)
    e1: float        # single-photon error rate, Eq. (8)
    p_multi: float   # probability Alice emits >= 2 photons
    sift: float      # sifting factor q of the configured protocol
    active: float = 1.0  # fraction of gates Bob is armed (global dead time)


def stats(sp: SystemParams, mu: float | None = None) -> ChannelStats:
    mu = sp.source.mu if mu is None else mu
    rx = sp.receiver
    eta = sp.channel_efficiency()
    # p_dark of the whole system: any of Bob's detectors firing on a vacuum pulse.
    Y0 = 1.0 - (1.0 - rx.dark_count_prob) ** rx.n_detectors
    ed = rx.misalignment_error
    pa, pb = sp.source.prob_z_basis, rx.prob_z_basis
    sift = pa * pb + (1 - pa) * (1 - pb)

    Y1 = eta + Y0                                 # Eq. (6), n = 1
    e1 = (ed * eta + 0.5 * Y0) / Y1               # Eq. (8), n = 1
    if sp.source.single_photon:
        return ChannelStats(eta, Y0, Y1, e1, Y1, e1, 0.0, sift, _active(sp, Y1))

    det = 1.0 - math.exp(-eta * mu)               # sum_n eta_n p_n
    Q = Y0 + det                                  # Eq. (2) with (6), (7)
    E = (0.5 * Y0 + ed * det) / Q                 # Eq. (3) with (8)
    p_multi = 1.0 - math.exp(-mu) * (1.0 + mu)
    return ChannelStats(eta, Y0, Q, E, Y1, e1, p_multi, sift, _active(sp, Q))


def _active(sp: SystemParams, Q: float) -> float:
    rx = sp.receiver
    if rx.dead_time_gates <= 0 or rx.dead_time_mode != "global":
        return 1.0
    return 1.0 / (1.0 + Q * rx.dead_time_gates)


def _defaults(sp: SystemParams, s: ChannelStats, f, q):
    return (sp.protocol.f_ec if f is None else f), (s.sift if q is None else q)


def key_rate_gllp(sp: SystemParams, mu: float | None = None,
                  f: float | None = None, q: float | None = None) -> float:
    """GLLP secure key rate WITHOUT decoy states, Eqs. (12)-(13).

    Worst case allowed by a PNS adversary: every multi-photon pulse is
    detected and fully known to Eve, so 1 - Omega = p_multi / Q_mu and the
    single-photon error rate is bounded by E_mu / Omega.
    """
    s = stats(sp, mu)
    f, q = _defaults(sp, s, f, q)
    if s.Q <= 0:
        return 0.0
    omega = 1.0 - s.p_multi / s.Q                # Eq. (13)
    if omega <= 0.0:
        return 0.0
    e1_bound = s.E / omega
    if e1_bound >= E1_INSECURE or s.e1 >= E1_INSECURE:
        return 0.0
    r = q * (-s.Q * f * h2(s.E) + s.Q * omega * (1.0 - h2(e1_bound)))
    return max(r, 0.0) * s.active


def key_rate_decoy_ideal(sp: SystemParams, mu: float | None = None,
                         f: float | None = None, q: float | None = None) -> float:
    """Eq. (11): rate with infinitely many decoy states (Q_1, e_1 known exactly).
    This is the target for the upcoming decoy-state extension."""
    mu = sp.source.mu if mu is None else mu
    s = stats(sp, mu)
    f, q = _defaults(sp, s, f, q)
    if s.e1 >= E1_INSECURE:
        return 0.0
    Q1 = s.Q if sp.source.single_photon else s.Y1 * mu * math.exp(-mu)   # Eq. (10)
    r = q * (-s.Q * f * h2(s.E) + Q1 * (1.0 - h2(s.e1)))
    return max(r, 0.0) * s.active


def key_rate_decoy_vw(sp: SystemParams, mu: float | None = None,
                      f: float | None = None, q: float | None = None) -> float:
    """Practical vacuum+weak decoy protocol (Ma et al. PRA 72, 012326): Eq. (11)
    evaluated with the Y1/e1 bounds Alice and Bob would actually infer from
    the expected decoy gains.  Includes the cost of spending pulses on decoys."""
    from .decoy import decoy_config, vacuum_weak_bounds
    mu = sp.source.mu if mu is None else mu
    nu, _, _ = decoy_config(sp.source)
    if not nu < mu:
        return 0.0
    s, sn = stats(sp, mu), stats(sp, nu)
    f, q = _defaults(sp, s, f, q)
    if s.e1 >= E1_INSECURE:
        return 0.0
    est = vacuum_weak_bounds(mu, nu, s.Q, sn.Q, sn.E, s.Y0)
    if est.e1_U >= E1_INSECURE:
        return 0.0
    probs = sp.source.probabilities
    p_signal = probs[0] / sum(probs)
    # Mean click rate over all pulse classes sets the dead-time throughput.
    Qmix = sum(p * stats(sp, m).Q for p, m in zip(probs, sp.source.intensities)) / sum(probs)
    r = q * p_signal * (-s.Q * f * h2(s.E) + est.Q1_L * (1.0 - h2(est.e1_U)))
    return max(r, 0.0) * _active(sp, Qmix)


def key_rate_for(sp: SystemParams, mu: float | None = None, **kw) -> float:
    """Theoretical rate for the security analysis selected in sp.protocol."""
    sec = sp.protocol.security
    if sec == "decoy":
        return key_rate_decoy_vw(sp, mu, **kw)
    if sec == "naive":
        return key_rate_naive(sp, mu, **kw)
    return key_rate_gllp(sp, mu, **kw)


def key_rate_naive(sp: SystemParams, mu: float | None = None,
                   f: float | None = None, q: float | None = None) -> float:
    """INSECURE reference: ignores multi-photon pulses entirely (what you'd
    get if Eve could not do PNS)."""
    s = stats(sp, mu)
    f, q = _defaults(sp, s, f, q)
    return max(q * s.Q * (1 - h2(s.E) - f * h2(s.E)), 0.0) * s.active


def max_distance_e1_quarter(sp: SystemParams, hi_km: float = 2000.0) -> float:
    """Distance at which e_1 reaches 1/4 -- the paper's upper bound on secure
    BB84 (208 km for GYS).  e_1 does not depend on mu.  Solved by bisection so
    that connector and splice losses are handled exactly."""
    def e1(L):
        return stats(sp.with_distance(L)).e1
    if e1(0.0) >= E1_INSECURE:
        return 0.0
    if e1(hi_km) < E1_INSECURE:
        return float("inf")
    lo, hi = 0.0, hi_km
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if e1(mid) < E1_INSECURE else (lo, mid)
    return 0.5 * (lo + hi)


def optimal_mu(sp: SystemParams, rate_fn=key_rate_gllp, lo: float = 1e-4, hi: float = 1.0,
               **kw) -> tuple[float, float]:
    """Grid + refinement search for the intensity maximising ``rate_fn``."""
    grid = np.logspace(math.log10(lo), math.log10(hi), 400)
    rates = np.array([rate_fn(sp, m, **kw) for m in grid])
    i = int(np.argmax(rates))
    if rates[i] <= 0:
        return float("nan"), 0.0
    fine = np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 200)
    fr = np.array([rate_fn(sp, m, **kw) for m in fine])
    j = int(np.argmax(fr))
    return float(fine[j]), float(fr[j])
