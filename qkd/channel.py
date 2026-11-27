"""Quantum channels.

A channel maps Alice's ``PulseTrain`` to a ``ChannelOutput`` describing the
photons that reach Bob's receiver.  The interface is deliberately general so
that eavesdroppers can be dropped in later as alternative ``Channel``
subclasses (e.g. a PNS attack that wraps a ``FiberChannel`` and replaces the
lossy fiber with a lossless one plus selective blocking).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .params import FiberParams
from .source import PulseTrain


@dataclass
class ChannelOutput:
    """Photons arriving at Bob's receiver input, per time slot.

    All photons in a slot are assumed to share one polarisation/phase state
    (``bases``/``bits``).  An intercept-resend Eve would overwrite these with
    her own prepared states; a passive lossy fiber leaves them untouched.
    """

    n_photons: np.ndarray  # int32, photons reaching Bob
    bases: np.ndarray      # uint8, state basis of those photons
    bits: np.ndarray       # uint8, state bit value of those photons
    eve_copy: np.ndarray | None = None  # bool, Eve holds a photon in Alice's state (PNS)


class Channel(ABC):
    @abstractmethod
    def transmit(self, pulses: PulseTrain, rng: np.random.Generator) -> ChannelOutput: ...

    @abstractmethod
    def transmittance(self) -> float:
        """Nominal single-photon transmittance (used for reporting/theory)."""


class FiberChannel(Channel):
    """Passive lossy single-mode fiber.

    Loss is modelled at the single-photon level: each photon in a pulse
    independently survives with probability T = 10^(-loss_dB/10), so the
    surviving photon number is Binomial(n, T).  For a Poissonian input this
    yields a Poissonian output with mean mu*T, exactly as a beam splitter
    acting on a coherent state would.
    """

    def __init__(self, params: FiberParams):
        self.p = params
        self._T = params.transmittance()

    def transmittance(self) -> float:
        return self._T

    def transmit(self, pulses: PulseTrain, rng: np.random.Generator) -> ChannelOutput:
        n = pulses.photon_number
        if self._T >= 1.0:
            arrived = n.copy()
        else:
            arrived = np.zeros_like(n)
            nz = n > 0  # skip vacuum pulses (the vast majority at low mu)
            arrived[nz] = rng.binomial(n[nz], self._T)
        return ChannelOutput(n_photons=arrived, bases=pulses.bases, bits=pulses.bits)
