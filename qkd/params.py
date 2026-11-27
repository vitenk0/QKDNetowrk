"""Parameter containers and hardware presets for the BB84 simulation.

All physical parameters live here so that the simulation, the analytic
theory module, and (later) attack / decoy modules share a single source
of truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence


@dataclass
class SourceParams:
    """Alice's transmitter.

    A weak coherent pulse (WCP) laser emits a Poisson-distributed number of
    photons per pulse.  ``intensities``/``probabilities`` are lists so that
    decoy states can be added later simply by appending entries; index 0 is
    always the *signal* intensity used for key generation.
    """

    intensities: Sequence[float] = (0.1,)       # mean photon numbers (mu) per class
    probabilities: Sequence[float] = (1.0,)     # probability of choosing each class
    single_photon: bool = False                 # ideal single-photon source (for comparison)
    rep_rate_hz: float = 2e6                    # pulse repetition rate
    prob_z_basis: float = 0.5                   # Alice's basis-choice bias (0.5 = standard BB84)

    @property
    def mu(self) -> float:
        return float(self.intensities[0])


@dataclass
class FiberParams:
    """Standard single-mode fiber link between Alice and Bob."""

    length_km: float = 25.0
    attenuation_db_per_km: float = 0.21   # SMF-28 @1550 nm ~0.18-0.22 dB/km (incl. splices if spacing=0)
    connector_loss_db: float = 0.0         # total connector/patch-panel loss at both ends
    splice_loss_db: float = 0.0            # loss per fusion splice
    splice_spacing_km: float = 0.0         # spool length between splices (0 = splices folded into alpha)
    refractive_index: float = 1.468        # group index, used for time-of-flight only

    def splice_count(self) -> int:
        if self.splice_spacing_km <= 0 or self.length_km <= 0:
            return 0
        # Splices join consecutive spools; a link of k spools has k-1 splices.
        n_spools = int(-(-self.length_km // self.splice_spacing_km))  # ceil
        return max(n_spools - 1, 0)

    def loss_db(self) -> float:
        return (
            self.attenuation_db_per_km * self.length_km
            + self.connector_loss_db
            + self.splice_loss_db * self.splice_count()
        )

    def transmittance(self) -> float:
        return 10.0 ** (-self.loss_db() / 10.0)

    def time_of_flight_s(self) -> float:
        return self.length_km * 1e3 * self.refractive_index / 299_792_458.0


@dataclass
class ReceiverParams:
    """Bob's measurement apparatus (threshold single-photon detectors)."""

    detector_efficiency: float = 0.045     # per-detector quantum efficiency
    internal_loss_db: float = 0.0          # Bob's optics (modulators, BS, PBS, filters)
    dark_count_prob: float = 8.5e-7        # per detector, per gate
    misalignment_error: float = 0.033      # e_d: prob. a photon hits the wrong detector in the matching basis
    dead_time_gates: int = 0               # gates a detector is blind after a click (0 = disabled)
    dead_time_mode: str = "global"         # "global": all detectors blind together & blind gates discarded
                                           # "per_detector": detectors recover independently (attackable)
    afterpulse_prob: float = 0.0           # prob. a click triggers a later spurious click
    afterpulse_mean_delay_gates: float = 1.0  # mean delay (after dead time) of an afterpulse
    basis_choice: str = "active"           # "active" (modulator, 2 detectors) or "passive" (BS, 4 detectors)
    prob_z_basis: float = 0.5              # Bob's basis bias (active) / BS splitting ratio (passive)

    @property
    def n_detectors(self) -> int:
        return 2 if self.basis_choice == "active" else 4

    def internal_transmittance(self) -> float:
        return 10.0 ** (-self.internal_loss_db / 10.0)

    def total_efficiency(self) -> float:
        """eta_Bob: probability an arriving photon is registered."""
        return self.internal_transmittance() * self.detector_efficiency


@dataclass
class ProtocolParams:
    """Classical post-processing configuration."""

    n_pulses: int = 50_000_000
    sample_fraction: float = 0.1           # fraction of sifted bits sacrificed for QBER estimation
    error_correction: str = "cascade"      # "cascade" (actually run) or "shannon" (leak = f*n*h(E))
    f_ec: float = 1.16                     # EC inefficiency used by theory & "shannon" mode
    cascade_passes: int = 4
    verification_hash_bits: int = 64       # universal-hash check that EC succeeded
    eps_pa: float = 1e-10                  # privacy-amplification security parameter
    security: str = "gllp"                 # privacy-amplification analysis:
                                           #   "gllp"  - no decoys, all multi-photon pulses assumed tagged (Eq. 12)
                                           #   "decoy" - vacuum+weak decoy-state bounds on Y1, e1
                                           #   "naive" - INSECURE: pretends every pulse is a single photon
    finite_key: bool = False               # add Hoeffding correction to the estimated QBER
    eps_pe: float = 1e-10                  # parameter-estimation failure probability (finite_key)
    chunk_size: int = 2_000_000            # pulses simulated per vectorised batch
    seed: Optional[int] = None


@dataclass
class SystemParams:
    source: SourceParams = field(default_factory=SourceParams)
    fiber: FiberParams = field(default_factory=FiberParams)
    receiver: ReceiverParams = field(default_factory=ReceiverParams)
    protocol: ProtocolParams = field(default_factory=ProtocolParams)

    def with_distance(self, km: float) -> "SystemParams":
        return replace(self, fiber=replace(self.fiber, length_km=km))

    def with_mu(self, mu: float) -> "SystemParams":
        ints = list(self.source.intensities)
        ints[0] = mu
        return replace(self, source=replace(self.source, intensities=tuple(ints)))

    def with_decoy(self, nu: float = 0.1, probs: Sequence[float] = (0.8, 0.1, 0.1)) -> "SystemParams":
        """Vacuum + weak decoy protocol: intensities (mu, nu, 0), security = 'decoy'."""
        src = replace(self.source, intensities=(self.source.mu, nu, 0.0), probabilities=tuple(probs))
        return replace(self, source=src, protocol=replace(self.protocol, security="decoy"))

    def channel_efficiency(self) -> float:
        """eta: overall prob. that an emitted photon produces a detection."""
        return self.fiber.transmittance() * self.receiver.total_efficiency()


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

def preset(name: str = "gys") -> SystemParams:
    """Return a hardware preset.

    gys          Gobby, Yuan & Shields, APL 84, 3762 (2004).  The canonical
                 benchmark used in the decoy-state literature (Ma, Qi, Zhao,
                 Lo, PRA 72, 012326 (2005)): alpha=0.21 dB/km, e_d=3.3%,
                 Y0=1.7e-6, eta_Bob=4.5%, 2 MHz.
    ingaas       Representative modern gated InGaAs APD system (~100 MHz):
                 dead time + afterpulsing matter here.
    snspd        Representative modern SNSPD system (1 GHz): high efficiency,
                 very low dark counts, short dead time.
    """
    name = name.lower()
    if name == "gys":
        return SystemParams(
            source=SourceParams(rep_rate_hz=2e6),
            fiber=FiberParams(attenuation_db_per_km=0.21),
            receiver=ReceiverParams(
                detector_efficiency=0.045, internal_loss_db=0.0,
                dark_count_prob=8.5e-7, misalignment_error=0.033,
            ),
            protocol=ProtocolParams(f_ec=1.22),
        )
    if name == "ingaas":
        return SystemParams(
            source=SourceParams(rep_rate_hz=100e6),
            fiber=FiberParams(attenuation_db_per_km=0.20, connector_loss_db=0.5,
                              splice_loss_db=0.05, splice_spacing_km=5.0),
            receiver=ReceiverParams(
                detector_efficiency=0.20, internal_loss_db=3.0,
                dark_count_prob=5e-6, misalignment_error=0.015,
                dead_time_gates=100, afterpulse_prob=0.02,
                afterpulse_mean_delay_gates=10.0,
            ),
        )
    if name == "snspd":
        return SystemParams(
            source=SourceParams(rep_rate_hz=1e9),
            fiber=FiberParams(attenuation_db_per_km=0.20, connector_loss_db=0.5,
                              splice_loss_db=0.05, splice_spacing_km=5.0),
            receiver=ReceiverParams(
                detector_efficiency=0.85, internal_loss_db=2.0,
                dark_count_prob=1e-8, misalignment_error=0.01,
                dead_time_gates=40, afterpulse_prob=0.0,
            ),
        )
    raise ValueError(f"unknown preset {name!r} (choose gys, ingaas, snspd)")
