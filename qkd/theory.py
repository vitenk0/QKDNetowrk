"""Analytic (asymptotic) model of BB84 over a lossy channel.

Standard model (e.g. Lo, Ma & Chen PRL 94, 230504; Ma et al. PRA 72, 012326):

    eta      = T_fiber * eta_Bob
    Y_n      = 1 - (1 - Y0)(1 - eta)^n          n-photon yield
    Q_mu     = 1 - (1 - Y0) e^{-eta mu}         overall gain
    E_mu Q_mu = e0 Y0 + e_d (1 - e^{-eta mu})   e0 = 1/2

Dead time and afterpulsing are *not* included here; they are captured only
by the Monte Carlo simulation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import SystemParams
from .postprocessing import h2


@dataclass
class ChannelStats:
    eta: float       # overall single-photon detection probability
    Y0: float        # background (dark-count) yield
    Q: float         # gain of the signal state
    E: float         # QBER of the signal state
    Y1: float        # single-photon yield
    e1: float        # single-photon error rate
    p_multi: float   # probability Alice emits >= 2 photons
    sift: float      # sifting factor q


def stats(sp: SystemParams, mu: float | None = None) -> ChannelStats:
    mu = sp.source.mu if mu is None else mu
    rx = sp.receiver
    eta = sp.channel_efficiency()
    Y0 = 1.0 - (1.0 - rx.dark_count_prob) ** rx.n_detectors
    ed = rx.misalignment_error
    pa, pb = sp.source.prob_z_basis, rx.prob_z_basis
    sift = pa * pb + (1 - pa) * (1 - pb)

    Y1 = 1.0 - (1.0 - Y0) * (1.0 - eta)
    e1 = (0.5 * Y0 + ed * eta) / Y1
    if sp.source.single_photon:
        return ChannelStats(eta, Y0, Y1, e1, Y1, e1, 0.0, sift)

    det = 1.0 - math.exp(-eta * mu)
    Q = 1.0 - (1.0 - Y0) * math.exp(-eta * mu)
    E = (0.5 * Y0 + ed * det) / Q
    p_multi = 1.0 - math.exp(-mu) * (1.0 + mu)
    return ChannelStats(eta, Y0, Q, E, Y1, e1, p_multi, sift)


def key_rate_gllp(sp: SystemParams, mu: float | None = None, f: float | None = None) -> float:
    """GLLP secure key rate (bits/pulse) WITHOUT decoy states.

    Assumes the worst case allowed by a PNS adversary: every multi-photon
    pulse is detected and fully known to Eve, so Q1 >= Q - P(n>=2).
    """
    f = sp.protocol.f_ec if f is None else f
    s = stats(sp, mu)
    if s.Q <= 0:
        return 0.0
    delta = s.p_multi / s.Q
    if delta >= 1.0:
        return 0.0
    e1 = s.E / (1.0 - delta)
    if e1 >= 0.5:
        return 0.0
    r = s.sift * (s.Q * (1.0 - delta) * (1.0 - h2(e1)) - f * s.Q * h2(s.E))
    return max(r, 0.0)


def key_rate_decoy_ideal(sp: SystemParams, mu: float | None = None, f: float | None = None) -> float:
    """Asymptotic rate with infinitely many decoy states (Q1, e1 known exactly).
    This is the target for the upcoming decoy-state extension."""
    f = sp.protocol.f_ec if f is None else f
    mu = sp.source.mu if mu is None else mu
    s = stats(sp, mu)
    if sp.source.single_photon:
        return max(s.sift * s.Q * (1 - h2(s.E) - f * h2(s.E)), 0.0)
    Q1 = s.Y1 * mu * math.exp(-mu)
    r = s.sift * (Q1 * (1.0 - h2(s.e1)) - f * s.Q * h2(s.E))
    return max(r, 0.0)


def key_rate_naive(sp: SystemParams, mu: float | None = None, f: float | None = None) -> float:
    """INSECURE reference: ignores multi-photon pulses entirely (what you'd
    get if Eve could not do PNS)."""
    f = sp.protocol.f_ec if f is None else f
    s = stats(sp, mu)
    return max(s.sift * s.Q * (1 - h2(s.E) - f * h2(s.E)), 0.0)


def optimal_mu(sp: SystemParams, rate_fn=key_rate_gllp, lo: float = 1e-4, hi: float = 1.0) -> tuple[float, float]:
    """Grid + refinement search for the intensity maximising ``rate_fn``."""
    grid = np.logspace(math.log10(lo), math.log10(hi), 400)
    rates = np.array([rate_fn(sp, m) for m in grid])
    i = int(np.argmax(rates))
    if rates[i] <= 0:
        return float("nan"), 0.0
    fine = np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 200)
    fr = np.array([rate_fn(sp, m) for m in fine])
    j = int(np.argmax(fr))
    return float(fine[j]), float(fr[j])
