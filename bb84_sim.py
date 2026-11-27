#!/usr/bin/env python
"""Command-line front end for the BB84 fiber simulation.

Examples
--------
  python bb84_sim.py run --distance 10
  python bb84_sim.py run --distance 50 --preset snspd --pulses 2e8
  python bb84_sim.py run --distance 5 --mu 0.05 --dead-time 100 --afterpulse 0.03
  python bb84_sim.py sweep --preset gys --max-distance 40 --step 5 --plot gys.png
  python bb84_sim.py run --distance 80 --decoy                 # vacuum+weak decoy states
  python bb84_sim.py run --distance 80 --naive --eve pns       # PNS attack vs. naive analysis
  python bb84_sim.py attack --distance 80                      # side-by-side showcase
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np

from qkd import preset, simulate, theory
from qkd.eve import PNSAttack


def build_params(a):
    sp = preset(a.preset)
    f, rx, src, pr = sp.fiber, sp.receiver, sp.source, sp.protocol
    f = replace(f, length_km=a.distance if hasattr(a, "distance") else f.length_km)
    if a.alpha is not None: f = replace(f, attenuation_db_per_km=a.alpha)
    if a.connector_loss is not None: f = replace(f, connector_loss_db=a.connector_loss)
    if a.splice_loss is not None: f = replace(f, splice_loss_db=a.splice_loss)
    if a.splice_spacing is not None: f = replace(f, splice_spacing_km=a.splice_spacing)
    if a.eta_det is not None: rx = replace(rx, detector_efficiency=a.eta_det)
    if a.bob_loss is not None: rx = replace(rx, internal_loss_db=a.bob_loss)
    if a.dark is not None: rx = replace(rx, dark_count_prob=a.dark)
    if a.ed is not None: rx = replace(rx, misalignment_error=a.ed)
    if a.dead_time is not None: rx = replace(rx, dead_time_gates=a.dead_time)
    if a.afterpulse is not None: rx = replace(rx, afterpulse_prob=a.afterpulse)
    if a.passive: rx = replace(rx, basis_choice="passive")
    if a.rep_rate is not None: src = replace(src, rep_rate_hz=a.rep_rate)
    if a.single_photon: src = replace(src, single_photon=True)
    pr = replace(pr, n_pulses=int(float(a.pulses)), seed=a.seed,
                 error_correction=a.ec, finite_key=a.finite_key)
    sp = replace(sp, fiber=f, receiver=rx, source=src, protocol=pr)
    if getattr(a, "decoy", False):
        sp = sp.with_decoy(nu=a.nu, probs=decoy_probs(a))
    if getattr(a, "naive", False):
        sp = replace(sp, protocol=replace(sp.protocol, security="naive"))
    return sp


def decoy_probs(a):
    return tuple(float(x) for x in a.decoy_probs.split(","))


def make_channel(sp, eve):
    """None -> honest fiber; 'pns' -> photon-number-splitting Eve tuned to the signal mu."""
    if eve == "pns":
        return PNSAttack(sp.fiber, sp.receiver, mu_signal=sp.source.mu)
    return None


def resolve_mu(sp, mu_arg):
    if sp.source.single_photon:
        return sp, None
    if mu_arg == "auto":
        if sp.protocol.security == "naive":
            return sp.with_mu(0.1), 0.1  # the "conventional" choice criticised by Lo-Ma-Chen
        lo = 1e-4
        if sp.protocol.security == "decoy":
            lo = 1.05 * min(x for x in sp.source.intensities[1:] if x > 0)  # mu must exceed nu
        mu, r = theory.optimal_mu(sp, rate_fn=theory.key_rate_for, lo=lo)
        if not math.isfinite(mu):
            mu = 0.5 if sp.protocol.security == "decoy" else 0.1  # no positive key anywhere
        return sp.with_mu(mu), mu
    return sp.with_mu(float(mu_arg)), float(mu_arg)


def cmd_run(a):
    sp = build_params(a)
    sp, mu = resolve_mu(sp, a.mu)
    res = simulate(sp, make_channel(sp, a.eve))
    print(res.details() if a.verbose else res.summary())


def cmd_attack(a):
    """Showcase: the PNS attack against three security analyses."""
    base = build_params(a)
    scenarios = [
        ("naive", "naive (assume 1 photon)"),
        ("gllp", "GLLP (no decoys)"),
        ("decoy", "decoy (vacuum + weak)"),
    ]
    L = base.fiber.length_km
    print(f"PNS attack showcase | preset '{a.preset}' | {L:g} km | {base.protocol.n_pulses:,} pulses")
    print()
    print(f"{'analysis':<24} {'Eve':<4} {'mu':>6} {'gain Q':>10} {'QBER':>6} {'1-photon':>9} "
          f"{'secret':>8} {'Eve knows':>10}  verdict")
    print("-" * 112)
    for sec, label in scenarios:
        sp = replace(base, protocol=replace(base.protocol, security=sec))
        if sec == "decoy":
            sp = sp.with_decoy(nu=a.nu, probs=decoy_probs(a))
        sp, mu = resolve_mu(sp, a.mu)
        for eve in (None, "pns"):
            res = simulate(sp, make_channel(sp, eve))
            omega = f"{res.omega:.0%}" if res.n_raw_key else "-"
            known = f"{res.eve_known_raw / max(res.n_raw_key, 1):.0%} raw" if eve else "-"
            print(f"{label:<24} {'yes' if eve else 'no':<4} {mu:6.3f} {res.gain:10.3e} {res.qber_true:6.2%} "
                  f"{omega:>9} {res.final_key_length:8,} {known:>10}  {verdict(res, eve)}")
    print()
    print("Eve tunes her blocking so Bob's signal gain and QBER look like an honest fiber.")
    print("'1-photon' = fraction of detections the analysis certifies as single-photon (kept by PA).")


def verdict(res, eve, short=False):
    """Classify a result using the hidden ground truth about Eve."""
    sec, ell = res.security, res.final_key_length
    if eve is None:
        if not ell:
            return "no key" if short else "no key (out of range)"
        if sec == "naive":
            return "unproven" if short else "key OK only because no Eve (unproven)"
        return "secure"
    if ell == 0:
        if sec == "decoy" and res.decoy is not None and res.omega < 0.5 * res.theory.get("omega", 1.0):
            return "DETECTED" if short else "attack DETECTED: decoys show missing single photons"
        return "safe, no key" if short else "safe: bound leaves no key"
    if res.eve_info_final > 0:
        frac = res.eve_info_final / ell
        return f"BROKEN {frac:.0%}" if short else f"COMPROMISED: Eve knows >= {frac:.0%} of key"
    if sec == "naive":
        return "lucky" if short else "survived by luck: PA happened to remove more than Eve knows"
    return "safe" if short else "safe: PA removed Eve's info"


def describe_setup(sp, a):
    from qkd.bb84 import SECURITY_LABEL
    sec = SECURITY_LABEL[sp.protocol.security]
    if sp.protocol.security == "decoy":
        probs = "/".join(f"{p:g}" for p in sp.source.probabilities)
        sec += f" (nu = {a.nu:g} + vacuum, signal/weak/vacuum = {probs})"
    eve = "PNS Eve" if a.eve == "pns" else "honest fiber"
    return f"preset '{a.preset}' | {sec} | channel: {eve} | {sp.protocol.n_pulses:,} pulses per point"


def cmd_sweep(a):
    a.distance = 0.0
    base = build_params(a)
    decoy, eve = base.protocol.security == "decoy", a.eve is not None
    dists = np.arange(0.0, a.max_distance + 1e-9, a.step)

    print("Sweep | " + describe_setup(base, a))
    print()
    hdr = f"{'km':>5} {'mu':>6} {'QBER':>6} {'1-photon':>9}"
    if decoy:
        hdr += f" {'decoy Y1':>9}"
    hdr += f" {'secret bits':>12} {'bits/s':>12}"
    if eve:
        hdr += f" {'Eve knows':>10}  verdict"
    print(hdr)
    print("-" * len(hdr) if not eve else "-" * (len(hdr) + 10))

    rows = []
    for L in dists:
        sp = base.with_distance(float(L))
        sp, mu = resolve_mu(sp, a.mu)
        res = simulate(sp, make_channel(sp, a.eve))
        th = res.theory
        rows.append((L, res.key_rate_per_pulse, th["R_gllp"], th["R_decoy"]))
        omega = f"{res.omega:.0%}" if res.n_raw_key else "-"
        line = f"{L:5g} {(mu or 0):6.3f} {res.qber_true:6.2%} {omega:>9}"
        if decoy:
            y1 = f"{res.decoy.Y1_L / th['Y1']:.0%}" if res.decoy is not None and th["Y1"] > 0 else "-"
            line += f" {y1:>9}"
        line += f" {res.final_key_length:12,} {res.key_rate_bps:12,.0f}"
        if eve:
            known = f"{res.eve_known_raw / max(res.n_raw_key, 1):.0%}" if res.n_raw_key else "-"
            line += f" {known:>10}  {verdict(res, a.eve, short=True)}"
        print(line)

    print()
    print("1-photon  = share of detections the security analysis certifies as single-photon (kept by PA)")
    if decoy:
        print("decoy Y1  = single-photon yield certified by the decoys, vs. an honest fiber (~100% = no attack)")
    if eve:
        print("Eve knows = share of the raw key Eve holds exactly (hidden ground truth)")

    if a.plot:
        plot_sweep(base, rows, a)


def plot_sweep(base, rows, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ls = np.linspace(0, max(a.max_distance * 1.5, 1), 300)
    def curve(fn):
        out = []
        for L in Ls:
            sp = base.with_distance(float(L))
            if sp.source.single_photon:
                out.append(fn(sp))
            else:
                _, r = theory.optimal_mu(sp, rate_fn=fn)
                out.append(r)
        return np.array(out)

    fig, ax = plt.subplots(figsize=(8, 5))
    if base.source.single_photon:
        ax.semilogy(Ls, curve(theory.key_rate_naive), label="Single-photon source (theory)")
    else:
        ax.semilogy(Ls, curve(theory.key_rate_gllp), label="GLLP, no decoy (theory, optimal $\\mu$)")
        if base.protocol.security == "decoy":
            ax.semilogy(Ls, curve(theory.key_rate_decoy_vw), label="Vacuum+weak decoy (theory)")
        ax.semilogy(Ls, curve(theory.key_rate_decoy_ideal), "--", label="Ideal decoy states (theory, target)")
    sim = np.array([(L, r) for L, r, *_ in rows if r > 0])
    if len(sim):
        ax.semilogy(sim[:, 0], sim[:, 1], "o", color="k", label="Monte Carlo (Cascade + PA)" + (", PNS Eve on the line" if a.eve else ""))
    ax.set_xlabel("Fiber length [km]")
    ax.set_ylabel("Secure key rate [bits/pulse]")
    from qkd.bb84 import SECURITY_LABEL
    ax.set_title(f"BB84 over lossy fiber - preset '{a.preset}', {SECURITY_LABEL[base.protocol.security]}"
                 + (" - PNS Eve" if a.eve else ""))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.plot, dpi=150)
    print(f"plot saved to {a.plot}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--preset", default="gys", choices=["gys", "ingaas", "snspd"])
        p.add_argument("--mu", default="auto",
                       help="signal mean photon number, or 'auto' (optimum for the chosen analysis)")
        p.add_argument("--pulses", default="5e7", help="number of pulses Alice sends")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--alpha", type=float, help="fiber attenuation [dB/km]")
        p.add_argument("--connector-loss", type=float, help="total connector loss [dB]")
        p.add_argument("--splice-loss", type=float, help="loss per splice [dB]")
        p.add_argument("--splice-spacing", type=float, help="km between splices")
        p.add_argument("--eta-det", type=float, help="detector efficiency")
        p.add_argument("--bob-loss", type=float, help="Bob internal optical loss [dB]")
        p.add_argument("--dark", type=float, help="dark count prob per detector per gate")
        p.add_argument("--ed", type=float, help="optical misalignment error e_d")
        p.add_argument("--dead-time", type=int, help="detector dead time [gates]")
        p.add_argument("--afterpulse", type=float, help="afterpulse probability")
        p.add_argument("--rep-rate", type=float, help="pulse repetition rate [Hz]")
        p.add_argument("--passive", action="store_true", help="passive basis choice (4 detectors)")
        p.add_argument("--single-photon", action="store_true", help="ideal single-photon source")
        p.add_argument("--ec", default="cascade", choices=["cascade", "shannon"])
        p.add_argument("--finite-key", action="store_true", help="Hoeffding correction on QBER")
        p.add_argument("--verbose", "-v", action="store_true", help="full stage-by-stage breakdown")
        p.add_argument("--nu", type=float, default=0.1, help="weak decoy intensity")
        p.add_argument("--decoy-probs", default="0.8,0.1,0.1",
                       help="probabilities of signal,weak,vacuum pulses")

    def security(p):
        p.add_argument("--decoy", action="store_true", help="add vacuum+weak decoy states (decoy analysis)")
        p.add_argument("--naive", action="store_true",
                       help="INSECURE analysis that ignores multi-photon pulses (for attack demos)")
        p.add_argument("--eve", choices=["pns"], default=None, help="insert an eavesdropper")

    r = sub.add_parser("run", help="simulate one link")
    r.add_argument("--distance", type=float, default=10.0, help="fiber length [km]")
    common(r)
    security(r)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("sweep", help="key rate vs distance")
    s.add_argument("--max-distance", type=float, default=40.0)
    s.add_argument("--step", type=float, default=5.0)
    s.add_argument("--plot", default=None, help="save a PNG of the sweep")
    common(s)
    security(s)

    t = sub.add_parser("attack", help="showcase the PNS attack against naive / GLLP / decoy analyses")
    t.add_argument("--distance", type=float, default=80.0, help="fiber length [km]")
    common(t)
    t.set_defaults(func=cmd_attack)
    s.set_defaults(func=cmd_sweep)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
