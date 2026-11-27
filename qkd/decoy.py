"""Vacuum + weak decoy-state estimation.

Ma, Qi, Zhao & Lo, "Practical decoy state for quantum key distribution",
PRA 72, 012326 (2005) -- ref. [17] of Lo, Ma & Chen.  With a signal of
intensity mu, a weak decoy nu < mu and a vacuum decoy (which measures Y0
directly), the single-photon yield and error rate are bounded by

  Y1 >= Y1^L = mu / (mu nu - nu^2) * [ Q_nu e^nu - Q_mu e^mu nu^2/mu^2
                                       - (mu^2 - nu^2)/mu^2 * Y0 ]      (Eq. 34)
  e1 <= e1^U = (E_nu Q_nu e^nu - e0 Y0) / (Y1^L nu)                     (Eq. 37)
  Q1 >= Q1^L = Y1^L mu e^-mu

These bounds hold for ANY eavesdropping strategy that acts on photon number
only (which is all Eve can do: she cannot tell decoys from signals).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .params import SourceParams


@dataclass
class DecoyEstimate:
    Y1_L: float      # lower bound on single-photon yield
    Q1_L: float      # lower bound on single-photon gain of the signal state
    e1_U: float      # upper bound on single-photon error rate
    omega_L: float   # lower bound on fraction of signal detections from single photons


def decoy_config(src: SourceParams) -> tuple[float, int, int]:
    """Return (nu, index of weak decoy, index of vacuum decoy)."""
    ints = list(src.intensities)
    vac = [i for i, x in enumerate(ints) if i > 0 and x == 0.0]
    weak = [i for i, x in enumerate(ints) if i > 0 and x > 0.0]
    if not vac or not weak:
        raise ValueError("decoy analysis needs a vacuum decoy and a weak decoy; "
                         "use SystemParams.with_decoy()")
    w = min(weak, key=lambda i: ints[i])
    return float(ints[w]), w, vac[0]


def vacuum_weak_bounds(mu: float, nu: float, Q_mu: float, Q_nu: float, E_nu: float,
                       Y0: float) -> DecoyEstimate:
    if not 0.0 < nu < mu:
        raise ValueError("need 0 < nu < mu")
    Y1_L = mu / (mu * nu - nu ** 2) * (
        Q_nu * math.exp(nu) - Q_mu * math.exp(mu) * nu ** 2 / mu ** 2
        - (mu ** 2 - nu ** 2) / mu ** 2 * Y0)
    Y1_L = max(Y1_L, 0.0)
    Q1_L = Y1_L * mu * math.exp(-mu)
    if Y1_L > 0:
        e1_U = (E_nu * Q_nu * math.exp(nu) - 0.5 * Y0) / (Y1_L * nu)
        e1_U = min(max(e1_U, 0.0), 0.5)
    else:
        e1_U = 0.5
    omega_L = min(Q1_L / Q_mu, 1.0) if Q_mu > 0 else 0.0
    return DecoyEstimate(Y1_L, Q1_L, e1_U, omega_L)
