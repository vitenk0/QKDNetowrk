"""Alice's transmitter: weak coherent pulses with random BB84 encoding."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import SourceParams

Z, X = 0, 1  # basis labels: Z = rectilinear (H/V), X = diagonal (D/A)


@dataclass
class PulseTrain:
    """A batch of pulses leaving Alice's lab.

    ``photon_number`` is the *true* number of photons in each pulse.  Alice
    does not know it (phase-randomised WCP), but the simulation keeps it so
    that a channel adversary (e.g. a photon-number-splitting Eve) can act on
    it, and so that we can report hidden diagnostics.
    """

    bits: np.ndarray             # uint8, encoded bit value
    bases: np.ndarray            # uint8, Z=0 / X=1
    intensity_class: np.ndarray  # uint8, index into SourceParams.intensities (0 = signal)
    photon_number: np.ndarray    # int32, photons actually emitted

    def __len__(self) -> int:
        return len(self.bits)


class WeakCoherentSource:
    """Phase-randomised attenuated laser.

    The photon number of a phase-randomised coherent state with mean ``mu``
    is Poisson distributed: P(n) = e^{-mu} mu^n / n!.  Multi-photon pulses
    (n >= 2) are what make the PNS attack possible.
    """

    def __init__(self, params: SourceParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self.intensities = np.asarray(params.intensities, dtype=float)
        probs = np.asarray(params.probabilities, dtype=float)
        if len(probs) != len(self.intensities):
            raise ValueError("intensities and probabilities must have equal length")
        self.probs = probs / probs.sum()

    def emit(self, n: int) -> PulseTrain:
        rng = self.rng
        bits = rng.integers(0, 2, n, dtype=np.uint8)
        bases = (rng.random(n) >= self.p.prob_z_basis).astype(np.uint8)  # 0=Z w.p. prob_z
        if len(self.intensities) == 1:
            cls = np.zeros(n, dtype=np.uint8)
        else:
            cls = rng.choice(len(self.intensities), size=n, p=self.probs).astype(np.uint8)

        if self.p.single_photon:
            photons = np.ones(n, dtype=np.int32)
        else:
            photons = rng.poisson(self.intensities[cls]).astype(np.int32)
        return PulseTrain(bits=bits, bases=bases, intensity_class=cls, photon_number=photons)

    # ---- photon statistics helpers (used by theory & security bounds) ----
    def prob_multiphoton(self, cls: int = 0) -> float:
        if self.p.single_photon:
            return 0.0
        mu = self.intensities[cls]
        return float(1.0 - np.exp(-mu) * (1.0 + mu))
