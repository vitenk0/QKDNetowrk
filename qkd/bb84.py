"""End-to-end BB84 Monte Carlo simulation.

Pipeline:
  1. quantum phase   Alice -> Channel -> Bob, simulated pulse by pulse in
                     vectorised batches (only clicks are kept)
  2. sifting         keep gates where Alice's and Bob's bases agree
  3. param. est.     publicly compare a random sample -> QBER estimate
  4. error corr.     Cascade (actually executed, leakage counted)
  5. verification    universal hash comparison of the corrected keys
  6. privacy amp.    Toeplitz hashing to the GLLP-secure length
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import theory
from .channel import Channel, FiberChannel
from .params import SystemParams
from .postprocessing import cascade, h2, random_seed, toeplitz_hash
from .receiver import Receiver
from .source import WeakCoherentSource


@dataclass
class BB84Result:
    params: SystemParams
    # quantum phase
    n_pulses: int = 0
    n_detections: int = 0
    n_double_clicks: int = 0
    n_dark_only: int = 0
    n_afterpulse: int = 0
    n_from_multiphoton: int = 0   # hidden diagnostic: detections from n>=2 pulses
    gain: float = 0.0             # Q: detections / pulse
    # sifting & estimation
    n_sifted: int = 0
    n_sample: int = 0
    qber_estimated: float = 0.0   # from the public sample
    qber_true: float = 0.0        # actual error rate in the raw key (hidden)
    # reconciliation
    n_raw_key: int = 0
    ec_leak_bits: int = 0
    ec_efficiency: float = float("nan")  # leak / (n h(E))
    ec_success: bool = False
    residual_errors: int = 0
    # privacy amplification
    delta_multi: float = 0.0      # upper bound on multi-photon fraction (PNS-pessimistic)
    e1_upper: float = 0.0         # upper bound on single-photon phase error rate
    final_key_length: int = 0
    keys_match: bool = False
    # rates
    key_rate_per_pulse: float = 0.0
    key_rate_bps: float = 0.0
    theory: dict = field(default_factory=dict)
    alice_key: np.ndarray | None = None
    bob_key: np.ndarray | None = None
    runtime_s: float = 0.0

    def summary(self) -> str:
        sp = self.params
        f, rx, src = sp.fiber, sp.receiver, sp.source
        th = self.theory
        lines = [
            "=" * 66,
            f" BB84 over {f.length_km:.1f} km fiber   (loss {f.loss_db():.2f} dB, T = {f.transmittance():.3e})",
            "=" * 66,
            f" Source        : {'ideal single photon' if src.single_photon else f'WCP, mu = {src.mu:.4f}'}"
            f"   @ {src.rep_rate_hz/1e6:g} MHz",
            f" Receiver      : {rx.basis_choice}, eta_Bob = {rx.total_efficiency():.4f}, "
            f"p_dark = {rx.dark_count_prob:.2e}, e_d = {rx.misalignment_error:.3f}",
            f"                 dead time = {rx.dead_time_gates} gates, afterpulse = {rx.afterpulse_prob:.3f}",
            f" Pulses sent   : {self.n_pulses:,}  ({self.n_pulses/src.rep_rate_hz:.3g} s of operation)",
            "-" * 66,
            f" Detections    : {self.n_detections:,}   gain Q = {self.gain:.4e}   (theory {th.get('Q', float('nan')):.4e})",
            f"   double clicks {self.n_double_clicks:,}, dark-only {self.n_dark_only:,}, afterpulse {self.n_afterpulse:,}",
            f"   from multi-photon pulses (hidden): {self.n_from_multiphoton:,} "
            f"({self.n_from_multiphoton/max(self.n_detections,1):.1%})",
            f" Sifted        : {self.n_sifted:,}   sample {self.n_sample:,}   raw key {self.n_raw_key:,}",
            f" QBER          : est {self.qber_estimated:.4f}   true {self.qber_true:.4f}   "
            f"(theory {th.get('E', float('nan')):.4f})",
            f" Cascade       : leaked {self.ec_leak_bits:,} bits, f_EC = {self.ec_efficiency:.3f}, "
            f"residual errors {self.residual_errors}, verified={self.ec_success}",
            f" Privacy amp.  : Delta_multi <= {self.delta_multi:.3f}, e1 <= {self.e1_upper:.4f}",
            f" Final key     : {self.final_key_length:,} bits   keys match = {self.keys_match}",
            f" Key rate      : {self.key_rate_per_pulse:.4e} bits/pulse  = {self.key_rate_bps:,.2f} bits/s",
            f"   theory GLLP : {th.get('R_gllp', float('nan')):.4e} bits/pulse (asymptotic)",
            f"   ideal decoy : {th.get('R_decoy', float('nan')):.4e} bits/pulse (asymptotic target)",
            f" Runtime       : {self.runtime_s:.2f} s",
            "=" * 66,
        ]
        return "\n".join(lines)


class BB84Simulation:
    def __init__(self, params: SystemParams, channel: Channel | None = None):
        self.sp = params
        self.rng = np.random.default_rng(params.protocol.seed)
        self.source = WeakCoherentSource(params.source, self.rng)
        self.channel = channel if channel is not None else FiberChannel(params.fiber)
        self.receiver = Receiver(params.receiver, self.rng)

    # ------------------------------------------------------------------
    def run_quantum_phase(self):
        """Simulate all pulses; return a dict of per-detection arrays."""
        proto = self.sp.protocol
        cols = {k: [] for k in ("gate", "a_bit", "a_basis", "cls", "n_emit",
                                "b_bit", "b_basis", "double", "photon", "ap")}
        sent = 0
        while sent < proto.n_pulses:
            n = min(proto.chunk_size, proto.n_pulses - sent)
            pulses = self.source.emit(n)
            out = self.channel.transmit(pulses, self.rng)
            det = self.receiver.detect(out, gate_offset=sent)
            i = det.local_index
            cols["gate"].append(i + sent)
            cols["a_bit"].append(pulses.bits[i])
            cols["a_basis"].append(pulses.bases[i])
            cols["cls"].append(pulses.intensity_class[i])
            cols["n_emit"].append(pulses.photon_number[i])
            cols["b_bit"].append(det.bob_bit)
            cols["b_basis"].append(det.bob_basis)
            cols["double"].append(det.double_click)
            cols["photon"].append(det.photon_click)
            cols["ap"].append(det.afterpulse)
            sent += n
        return {k: np.concatenate(v) for k, v in cols.items()}

    # ------------------------------------------------------------------
    def run(self, keep_keys: bool = False) -> BB84Result:
        t0 = time.perf_counter()
        sp, proto, rng = self.sp, self.sp.protocol, self.rng
        res = BB84Result(params=sp, n_pulses=proto.n_pulses)
        s = theory.stats(sp)
        res.theory = dict(Q=s.Q, E=s.E, eta=s.eta, R_gllp=theory.key_rate_gllp(sp),
                          R_decoy=theory.key_rate_decoy_ideal(sp))

        ev = self.run_quantum_phase()
        # Only signal-class pulses contribute to the key (decoys come later).
        sig = ev["cls"] == 0
        res.n_detections = int(sig.sum())
        res.n_double_clicks = int((ev["double"] & sig).sum())
        res.n_afterpulse = int((ev["ap"] & sig).sum())
        res.n_dark_only = int((~ev["photon"] & ~ev["ap"] & sig).sum())
        res.n_from_multiphoton = int(((ev["n_emit"] >= 2) & ev["photon"] & sig).sum())
        n_signal_pulses = proto.n_pulses * (sp.source.probabilities[0] / sum(sp.source.probabilities))
        res.gain = res.n_detections / n_signal_pulses

        # ---- 2. sifting (public basis announcement) ----
        keep = sig & (ev["a_basis"] == ev["b_basis"])
        a = ev["a_bit"][keep]
        b = ev["b_bit"][keep]
        res.n_sifted = len(a)

        # ---- 3. parameter estimation on a random public sample ----
        order = rng.permutation(res.n_sifted)
        n_sample = int(round(proto.sample_fraction * res.n_sifted))
        samp, rest = order[:n_sample], np.sort(order[n_sample:])
        res.n_sample = n_sample
        res.qber_estimated = float(np.mean(a[samp] != b[samp])) if n_sample else float("nan")
        a_raw, b_raw = a[rest], b[rest]
        res.n_raw_key = n = len(a_raw)
        res.qber_true = float(np.mean(a_raw != b_raw)) if n else float("nan")
        if n == 0:
            res.runtime_s = time.perf_counter() - t0
            return res

        # ---- 4. error correction ----
        q_est = res.qber_estimated if n_sample and res.qber_estimated > 0 else max(s.E, 1e-3)
        if proto.error_correction == "cascade":
            b_corr, leak = cascade(a_raw, b_raw, q_est, proto.cascade_passes, rng)
        elif proto.error_correction == "shannon":
            b_corr, leak = a_raw.copy(), int(math.ceil(proto.f_ec * n * h2(q_est)))
        else:
            raise ValueError("error_correction must be 'cascade' or 'shannon'")
        res.ec_leak_bits = leak
        res.residual_errors = int(np.sum(a_raw != b_corr))
        n_flipped = int(np.sum(b_raw != b_corr))  # Bob knows how many bits he flipped
        e_obs = n_flipped / n
        res.ec_efficiency = leak / (n * h2(e_obs)) if 0 < e_obs < 0.5 else float("nan")

        # ---- 5. verification (2-universal hash of both keys) ----
        hb = proto.verification_hash_bits
        vseed = random_seed(n, hb, rng)
        res.ec_success = bool(np.array_equal(toeplitz_hash(a_raw, hb, vseed),
                                             toeplitz_hash(b_corr, hb, vseed)))
        if not res.ec_success:
            res.runtime_s = time.perf_counter() - t0
            return res  # abort: keys not reconciled

        # ---- 6. privacy amplification (GLLP, no decoy) ----
        E = max(e_obs, res.qber_estimated if n_sample else 0.0)
        if proto.finite_key and n_sample:
            E = min(E + math.sqrt(math.log(1 / proto.eps_pe) / (2 * n_sample)), 0.5)
        p_multi = self.source.prob_multiphoton(0)
        delta = p_multi / res.gain if res.gain > 0 else 1.0
        res.delta_multi = min(delta, 1.0)
        if delta < 1.0:
            res.e1_upper = min(E / (1.0 - delta), 0.5)
            secure = n * (1.0 - delta) * (1.0 - h2(res.e1_upper))
        else:
            res.e1_upper = 0.5
            secure = 0.0
        ell = int(math.floor(secure - leak - hb - 2 * math.log2(1 / proto.eps_pa)))
        ell = max(ell, 0)
        res.final_key_length = ell
        if ell > 0:
            pseed = random_seed(n, ell, rng)
            ka = toeplitz_hash(a_raw, ell, pseed)
            kb = toeplitz_hash(b_corr, ell, pseed)
            res.keys_match = bool(np.array_equal(ka, kb))
            if keep_keys:
                res.alice_key, res.bob_key = ka, kb

        res.key_rate_per_pulse = ell / proto.n_pulses
        res.key_rate_bps = res.key_rate_per_pulse * sp.source.rep_rate_hz
        res.runtime_s = time.perf_counter() - t0
        return res


def simulate(params: SystemParams, **kw) -> BB84Result:
    return BB84Simulation(params).run(**kw)
