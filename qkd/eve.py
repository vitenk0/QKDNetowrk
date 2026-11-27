"""Eavesdroppers.

PNSAttack -- the photon-number-splitting attack (Brassard, Lutkenhaus, Mor &
Sanders, PRL 85, 1330 (2000)).  Eve sits at Alice's output and:

  1. performs a non-demolition measurement of the photon number n of every
     pulse (this does not disturb the polarisation/phase encoding),
  2. for n >= 2: splits off one photon into a quantum memory and sends the
     remaining n-1 photons to Bob through a LOSSLESS channel; after the public
     basis announcement she measures her copy in the right basis and learns
     the bit perfectly, without causing any errors,
  3. for n = 1: she cannot split, so she blocks these pulses (as many as needed),
  4. tunes the blocking so that Bob's signal-state gain equals what the honest
     lossy fiber would have given, making the attack invisible in Q_mu and E_mu.

Eve cannot tell signal pulses from decoy pulses -- she only sees n.  Her
blocking strategy is tuned for the signal intensity, so the decoy gains come
out wrong, which is exactly what the decoy-state method detects.
"""
from __future__ import annotations

import math

import numpy as np

from .channel import Channel, ChannelOutput
from .params import FiberParams, ReceiverParams
from .source import PulseTrain


class PNSAttack(Channel):
    def __init__(self, fiber: FiberParams, receiver: ReceiverParams, mu_signal: float, n_max: int = 40):
        self.fiber = fiber
        T = fiber.transmittance()
        eta_b = receiver.total_efficiency()
        mu = mu_signal
        self._T = T

        # Probability Bob registers a pulse in the honest lossy fiber (excl. dark counts).
        target = 1.0 - math.exp(-T * eta_b * mu)

        n = np.arange(n_max + 1)
        pn = np.exp(-mu + n * math.log(mu) - np.array([math.lgamma(k + 1) for k in n])) if mu > 0 else (n == 0) * 1.0
        P1 = float(pn[1])
        S_split = float(np.sum(pn[2:] * (1 - (1 - eta_b) ** (n[2:] - 1))))  # forward n-1 photons
        S_whole = float(np.sum(pn[2:] * (1 - (1 - eta_b) ** n[2:])))        # forward all n photons
        S_single = P1 * eta_b

        # Choose the strategy that reproduces the honest gain with maximum info for Eve.
        if S_split >= target:
            # Long-distance regime: multi-photon pulses alone exceed the honest gain.
            self.p_multi_fwd, self.p_single_fwd, self.p_split = target / S_split, 0.0, 1.0
        elif S_split + S_single >= target:
            # Forward all split multi-photon pulses, top up with some single photons.
            self.p_multi_fwd, self.p_split = 1.0, 1.0
            self.p_single_fwd = (target - S_split) / S_single
        else:
            # Very short fiber: even forwarding everything must leave some multi-photon
            # pulses unsplit to reach the honest gain.
            self.p_multi_fwd, self.p_single_fwd = 1.0, 1.0
            self.p_split = (S_whole + S_single - target) / (S_whole - S_split)
            self.p_split = min(max(self.p_split, 0.0), 1.0)

    def transmittance(self) -> float:
        return self._T

    def describe(self) -> str:
        return (f"PNS: blocks {1 - self.p_single_fwd:.1%} of single-photon pulses, "
                f"forwards {self.p_multi_fwd:.1%} of multi-photon pulses (splitting {self.p_split:.0%})")

    def transmit(self, pulses: PulseTrain, rng: np.random.Generator) -> ChannelOutput:
        n = pulses.photon_number
        N = len(n)
        out = np.zeros_like(n)
        copy = np.zeros(N, dtype=bool)

        single = np.flatnonzero(n == 1)
        fwd = single[rng.random(len(single)) < self.p_single_fwd]
        out[fwd] = 1

        multi = np.flatnonzero(n >= 2)
        multi = multi[rng.random(len(multi)) < self.p_multi_fwd]
        split = rng.random(len(multi)) < self.p_split
        out[multi] = n[multi] - split.astype(n.dtype)
        copy[multi[split]] = True
        return ChannelOutput(n_photons=out, bases=pulses.bases, bits=pulses.bits, eve_copy=copy)
