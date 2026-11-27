"""End-to-end BB84 Monte Carlo simulation.

Pipeline:
  1. quantum phase   Alice -> Channel (fiber, or Eve) -> Bob, simulated pulse by
                     pulse in vectorised batches (only clicks are kept)
  2. sifting         keep gates where Alice's and Bob's bases agree
  3. param. est.     publicly compare a random sample -> QBER estimate; decoy
                     pulses are fully revealed -> per-intensity gain & QBER
  4. error corr.     Cascade (actually executed, leakage counted)
  5. verification    universal hash comparison of the corrected keys
  6. privacy amp.    Toeplitz hashing to the secure length given by the chosen
                     security analysis (naive / GLLP / decoy)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import theory
from .channel import Channel, FiberChannel
from .decoy import DecoyEstimate, decoy_config, vacuum_weak_bounds
from .params import SystemParams
from .postprocessing import cascade, h2, random_seed, toeplitz_hash
from .receiver import Receiver
from .source import WeakCoherentSource

SECURITY_LABEL = {"naive": "naive (INSECURE)", "gllp": "GLLP, no decoys", "decoy": "vacuum+weak decoy"}


@dataclass
class ClassStats:
    intensity: float
    pulses: float
    detections: int
    gain: float
    qber: float


@dataclass
class BB84Result:
    params: SystemParams
    # quantum phase
    n_pulses: int = 0
    n_active_gates: int = 0       # gates Bob was armed (global dead time discards the rest)
    n_detections: int = 0         # signal-state detections
    n_double_clicks: int = 0
    n_dark_only: int = 0
    n_afterpulse: int = 0
    n_from_multiphoton: int = 0   # hidden diagnostic: detections from n>=2 pulses
    gain: float = 0.0             # Q_mu: signal detections / signal pulse
    classes: list = field(default_factory=list)  # ClassStats per intensity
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
    security: str = "gllp"
    omega: float = 0.0            # lower bound on fraction of detections from single photons
    e1_upper: float = 0.0         # upper bound on single-photon phase error rate
    decoy: DecoyEstimate | None = None
    final_key_length: int = 0
    keys_match: bool = False
    # eavesdropper (hidden ground truth -- Alice & Bob never see this)
    eve: str | None = None
    eve_detail: str = ""
    eve_known_raw: int = 0        # raw-key bits Eve knows exactly
    eve_info_final: int = 0       # lower bound on bits Eve knows about the final key
    # rates
    key_rate_per_pulse: float = 0.0
    key_rate_bps: float = 0.0
    theory: dict = field(default_factory=dict)
    alice_key: np.ndarray | None = None
    bob_key: np.ndarray | None = None
    runtime_s: float = 0.0

    @property
    def delta_multi(self) -> float:
        return 1.0 - self.omega

    # ------------------------------------------------------------------
    def _status(self) -> str:
        if not self.ec_success and self.n_raw_key:
            return "(error correction FAILED)"
        if self.final_key_length:
            return "(keys match)" if self.keys_match else "(KEYS DIFFER)"
        if self.theory.get("R", 0.0) <= 0:
            return f"(no secure key: beyond this setup's range with {SECURITY_LABEL[self.security]})"
        if (self.security == "decoy" and self.decoy is not None
                and self.omega < 0.5 * self.theory.get("omega", 1.0)):
            return "(no secure key: decoy states show missing single photons - eavesdropper?)"
        return "(no secure key - try more --pulses)"

    def _security_line(self) -> str:
        if self.security == "naive":
            return "  Security    naive: assumes every pulse is a single photon (INSECURE vs PNS)"
        return (f"  Security    {SECURITY_LABEL[self.security]}: >= {self.omega:.1%} of detections "
                f"from single photons, e1 <= {self.e1_upper:.2%}")

    def _eve_line(self) -> str | None:
        if not self.eve:
            return None
        known = self.eve_known_raw / max(self.n_raw_key, 1)
        if self.final_key_length == 0:
            verdict = "no key was produced"
        elif self.eve_info_final > 0:
            verdict = (f"final key COMPROMISED (Eve knows >= {self.eve_info_final:,} "
                       f"of {self.final_key_length:,} bits)")
        else:
            verdict = "final key safe (privacy amplification removed her information)"
        return f"  {'Eve (' + self.eve + ')':<12}knows {known:.0%} of raw key -> {verdict}"

    def summary(self) -> str:
        """Short result: the handful of numbers that matter."""
        sp = self.params
        if sp.source.single_photon:
            src = "single photon"
        elif self.security == "decoy":
            nu, _, _ = decoy_config(sp.source)
            src = f"mu = {sp.source.mu:.3g}, decoys nu = {nu:g} + vacuum"
        else:
            src = f"mu = {sp.source.mu:.3g}"
        lines = [
            f"BB84 | {sp.fiber.length_km:g} km fiber ({sp.fiber.loss_db():.1f} dB loss) | {src} | "
            f"{self.n_pulses:,} pulses",
            f"  QBER        {self.qber_true:.2%}",
            f"  Raw key     {self.n_raw_key:,} bits",
            f"  Secret key  {self.final_key_length:,} bits  {self._status()}",
            f"  Key rate    {self.key_rate_bps:,.1f} bits/s  "
            f"({self.key_rate_per_pulse:.2e} bits/pulse, theory {self.theory.get('R', float('nan')):.2e})",
            self._security_line(),
        ]
        eve = self._eve_line()
        if eve:
            lines.append(eve)
        return "\n".join(lines)

    def details(self) -> str:
        """Full breakdown of every stage (use --verbose)."""
        sp = self.params
        f, rx, src = sp.fiber, sp.receiver, sp.source
        th = self.theory
        lines = [
            "=" * 70,
            f" BB84 over {f.length_km:.1f} km fiber   (loss {f.loss_db():.2f} dB, T = {f.transmittance():.3e})",
            "=" * 70,
            f" Source        : {'ideal single photon' if src.single_photon else f'WCP, mu = {src.mu:.4f}'}"
            f"   @ {src.rep_rate_hz/1e6:g} MHz",
            f" Receiver      : {rx.basis_choice}, eta_Bob = {rx.total_efficiency():.4f}, "
            f"p_dark = {rx.dark_count_prob:.2e}, e_d = {rx.misalignment_error:.3f}",
            f"                 dead time = {rx.dead_time_gates} gates, afterpulse = {rx.afterpulse_prob:.3f}",
            f" Channel       : {self.eve_detail or 'honest fiber'}",
            f" Pulses sent   : {self.n_pulses:,}  ({self.n_pulses/src.rep_rate_hz:.3g} s of operation)",
            f" Armed gates   : {self.n_active_gates:,}  ({self.n_active_gates/max(self.n_pulses,1):.1%}; rest lost to dead time)",
            "-" * 70,
            f" Detections    : {self.n_detections:,}   gain Q = {self.gain:.4e}   (theory {th.get('Q', float('nan')):.4e})",
            f"   double clicks {self.n_double_clicks:,}, dark-only {self.n_dark_only:,}, afterpulse {self.n_afterpulse:,}",
            f"   from multi-photon pulses (hidden): {self.n_from_multiphoton:,} "
            f"({self.n_from_multiphoton/max(self.n_detections,1):.1%})",
        ]
        if len(self.classes) > 1:
            lines.append("   per intensity:  " + "   ".join(
                f"[{c.intensity:g}] Q={c.gain:.3e} E={c.qber:.3f}" for c in self.classes))
        lines += [
            f" Sifted        : {self.n_sifted:,}   sample {self.n_sample:,}   raw key {self.n_raw_key:,}",
            f" QBER          : est {self.qber_estimated:.4f}   true {self.qber_true:.4f}   "
            f"(theory {th.get('E', float('nan')):.4f})",
            f" Cascade       : leaked {self.ec_leak_bits:,} bits, f_EC = {self.ec_efficiency:.3f}, "
            f"residual errors {self.residual_errors}, verified={self.ec_success}",
            f" Privacy amp.  : {SECURITY_LABEL[self.security]}: single-photon fraction >= {self.omega:.3f}, "
            f"e1 <= {self.e1_upper:.4f}",
        ]
        if self.decoy is not None:
            lines.append(f"   decoy bounds: Y1 >= {self.decoy.Y1_L:.3e} (honest fiber: {th.get('Y1', float('nan')):.3e}), "
                         f"Q1 >= {self.decoy.Q1_L:.3e}")
        lines += [
            f" Final key     : {self.final_key_length:,} bits   keys match = {self.keys_match}",
            f" Key rate      : {self.key_rate_per_pulse:.4e} bits/pulse  = {self.key_rate_bps:,.2f} bits/s",
            f"   theory      : {th.get('R', float('nan')):.4e} bits/pulse ({SECURITY_LABEL[self.security]}, asymptotic)",
            f"   ideal decoy : {th.get('R_decoy', float('nan')):.4e} bits/pulse (infinite decoys, Eq. 11)",
            f" Single-photon : e1 = {th.get('e1', float('nan')):.4f} (theory); e1 = 1/4 upper bound at "
            f"{th.get('L_e1_quarter', float('nan')):.1f} km",
        ]
        eve = self._eve_line()
        if eve:
            lines.append(" " + eve.strip())
        lines += [f" Runtime       : {self.runtime_s:.2f} s", "=" * 70]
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
        """Simulate all pulses; return per-detection arrays and pulses per class."""
        proto = self.sp.protocol
        n_cls = len(self.sp.source.intensities)
        cols = {k: [] for k in ("gate", "a_bit", "a_basis", "cls", "n_emit",
                                "b_bit", "b_basis", "double", "photon", "ap", "eve")}
        class_counts = np.zeros(n_cls, dtype=np.int64)
        sent = 0
        while sent < proto.n_pulses:
            n = min(proto.chunk_size, proto.n_pulses - sent)
            pulses = self.source.emit(n)
            class_counts += np.bincount(pulses.intensity_class, minlength=n_cls)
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
            cols["eve"].append(out.eve_copy[i] if out.eve_copy is not None else np.zeros(len(i), bool))
            sent += n
        return {k: np.concatenate(v) for k, v in cols.items()}, class_counts

    # ------------------------------------------------------------------
    def run(self, keep_keys: bool = False) -> BB84Result:
        t0 = time.perf_counter()
        sp, proto, rng = self.sp, self.sp.protocol, self.rng
        res = BB84Result(params=sp, n_pulses=proto.n_pulses, security=proto.security)
        if not isinstance(self.channel, FiberChannel):
            res.eve_detail = getattr(self.channel, "describe", lambda: type(self.channel).__name__)()
            res.eve = res.eve_detail.split(":")[0]
        s = theory.stats(sp)
        res.theory = dict(Q=s.Q, E=s.E, eta=s.eta, Y1=s.Y1, e1=s.e1,
                          R=theory.key_rate_for(sp), R_gllp=theory.key_rate_gllp(sp),
                          R_decoy=theory.key_rate_decoy_ideal(sp),
                          omega=(s.Y1 * sp.source.mu * math.exp(-sp.source.mu) / s.Q
                                 if not sp.source.single_photon else 1.0),
                          L_e1_quarter=theory.max_distance_e1_quarter(sp))

        ev, class_counts = self.run_quantum_phase()

        # Gates where Bob was globally dead are announced and discarded, so all
        # statistics (gains, bounds) refer to armed gates only.
        rx = self.receiver
        blind = rx.blind_gates
        if blind:
            last = rx._states[0].last  # trim the final dead window to the run length
            blind -= max(0, last + sp.receiver.dead_time_gates - (proto.n_pulses - 1))
        res.n_active_gates = proto.n_pulses - blind
        armed = res.n_active_gates / proto.n_pulses
        matched = ev["a_basis"] == ev["b_basis"]

        # Per-intensity gain & QBER.  Decoy pulses are not used for key, so all of
        # their sifted bits are announced; the signal QBER here is hidden truth.
        for c, mu_c in enumerate(sp.source.intensities):
            in_c = ev["cls"] == c
            npulses = class_counts[c] * armed
            sm = in_c & matched
            res.classes.append(ClassStats(
                intensity=float(mu_c), pulses=float(npulses), detections=int(in_c.sum()),
                gain=in_c.sum() / npulses if npulses else 0.0,
                qber=float(np.mean(ev["a_bit"][sm] != ev["b_bit"][sm])) if sm.any() else 0.0))

        sig = ev["cls"] == 0
        res.n_detections = int(sig.sum())
        res.n_double_clicks = int((ev["double"] & sig).sum())
        res.n_afterpulse = int((ev["ap"] & sig).sum())
        res.n_dark_only = int((~ev["photon"] & ~ev["ap"] & sig).sum())
        res.n_from_multiphoton = int(((ev["n_emit"] >= 2) & ev["photon"] & sig).sum())
        res.gain = res.classes[0].gain
        if proto.security == "decoy":
            # Decoy bounds depend only on the announced per-intensity statistics.
            nu, iw, iv = decoy_config(sp.source)
            res.decoy = vacuum_weak_bounds(sp.source.mu, nu, res.gain, res.classes[iw].gain,
                                           res.classes[iw].qber, Y0=res.classes[iv].gain)

        # ---- 2. sifting (public basis announcement) ----
        keep = sig & matched
        a = ev["a_bit"][keep]
        b = ev["b_bit"][keep]
        eve_knows = ev["eve"][keep]
        res.n_sifted = len(a)

        # ---- 3. parameter estimation on a random public sample ----
        order = rng.permutation(res.n_sifted)
        n_sample = int(round(proto.sample_fraction * res.n_sifted))
        samp, rest = order[:n_sample], np.sort(order[n_sample:])
        res.n_sample = n_sample
        res.qber_estimated = float(np.mean(a[samp] != b[samp])) if n_sample else float("nan")
        a_raw, b_raw = a[rest], b[rest]
        res.n_raw_key = n = len(a_raw)
        res.eve_known_raw = int(eve_knows[rest].sum())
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

        # ---- 6. privacy amplification ----
        E = max(e_obs, res.qber_estimated if n_sample else 0.0)
        if proto.finite_key and n_sample:
            E = min(E + math.sqrt(math.log(1 / proto.eps_pe) / (2 * n_sample)), 0.5)
        res.omega, res.e1_upper = self._single_photon_bounds(res, E)
        if res.omega > 0 and res.e1_upper < theory.E1_INSECURE:
            secure = n * res.omega * (1.0 - h2(res.e1_upper))
        else:
            secure = 0.0  # no single photons left, or e_1 >= 1/4: no key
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

        # Eve's information about the final key (hidden ground truth).  Her
        # uncertainty about the raw key is at most the bits she doesn't hold a
        # copy of, minus everything leaked publicly; hashing cannot create
        # entropy, so any excess of ell over that is known to her.
        if res.eve and ell > 0:
            eve_entropy = n - res.eve_known_raw - leak - hb
            res.eve_info_final = int(max(0, ell - max(eve_entropy, 0)))

        res.key_rate_per_pulse = ell / proto.n_pulses
        res.key_rate_bps = res.key_rate_per_pulse * sp.source.rep_rate_hz
        res.runtime_s = time.perf_counter() - t0
        return res

    # ------------------------------------------------------------------
    def _single_photon_bounds(self, res: BB84Result, E: float) -> tuple[float, float]:
        """Return (Omega, e1 upper bound) for the selected security analysis."""
        sec = self.sp.protocol.security
        if sec == "naive":
            return 1.0, E
        if sec == "gllp":
            # Lo-Ma-Chen Eqs. (12)-(13): 1 - Omega = p_multi / Q_mu, e_1 <= E_mu / Omega.
            p_multi = self.source.prob_multiphoton(0)
            omega = 1.0 - p_multi / res.gain if res.gain > 0 else 0.0
            if omega <= 0:
                return 0.0, 0.5
            return omega, min(E / omega, 0.5)
        if sec == "decoy":
            return res.decoy.omega_L, res.decoy.e1_U
        raise ValueError(f"unknown security analysis {sec!r}")


def simulate(params: SystemParams, channel: Channel | None = None, **kw) -> BB84Result:
    return BB84Simulation(params, channel).run(**kw)
