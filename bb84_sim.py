#!/usr/bin/env python
"""Command-line front end for the BB84 fiber simulation.

Examples
--------
  python bb84_sim.py run --distance 10
  python bb84_sim.py run --distance 50 --preset snspd --pulses 2e8
  python bb84_sim.py run --distance 5 --mu 0.05 --dead-time 100 --afterpulse 0.03
  python bb84_sim.py sweep --preset gys --max-distance 40 --step 5 --plot gys.png
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np

from qkd import preset, simulate, theory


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
    return replace(sp, fiber=f, receiver=rx, source=src, protocol=pr)


def resolve_mu(sp, mu_arg):
    if sp.source.single_photon:
        return sp, None
    if mu_arg == "auto":
        mu, r = theory.optimal_mu(sp)
        if not math.isfinite(mu):
            mu = 0.1  # no positive GLLP key anywhere; fall back
        return sp.with_mu(mu), mu
    return sp.with_mu(float(mu_arg)), float(mu_arg)


def cmd_run(a):
    sp = build_params(a)
    sp, mu = resolve_mu(sp, a.mu)
    if a.mu == "auto" and mu is not None:
        print(f"[auto] GLLP-optimal mu at {sp.fiber.length_km} km = {mu:.4f}")
    res = simulate(sp)
    print(res.summary())


def cmd_sweep(a):
    a.distance = 0.0
    base = build_params(a)
    dists = np.arange(0.0, a.max_distance + 1e-9, a.step)
    print(f"{'L[km]':>6} {'mu':>7} {'Q_sim':>10} {'Q_th':>10} {'E_sim':>7} {'E_th':>7} "
          f"{'R_sim':>10} {'R_gllp':>10} {'R_decoy*':>10} {'bits/s':>10}")
    rows = []
    for L in dists:
        sp = base.with_distance(float(L))
        sp, mu = resolve_mu(sp, a.mu)
        res = simulate(sp)
        th = res.theory
        rows.append((L, res.key_rate_per_pulse, th["R_gllp"], th["R_decoy"]))
        print(f"{L:6.1f} {(mu or 0):7.4f} {res.gain:10.3e} {th['Q']:10.3e} {res.qber_true:7.4f} "
              f"{th['E']:7.4f} {res.key_rate_per_pulse:10.3e} {th['R_gllp']:10.3e} "
              f"{th['R_decoy']:10.3e} {res.key_rate_bps:10.2f}")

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
        ax.semilogy(Ls, curve(theory.key_rate_decoy_ideal), "--", label="Ideal decoy states (theory, target)")
    sim = np.array([(L, r) for L, r, *_ in rows if r > 0])
    if len(sim):
        ax.semilogy(sim[:, 0], sim[:, 1], "o", color="k", label="Monte Carlo (Cascade + PA)")
    ax.set_xlabel("Fiber length [km]")
    ax.set_ylabel("Secure key rate [bits/pulse]")
    ax.set_title(f"BB84 over lossy fiber - preset '{a.preset}'")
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
        p.add_argument("--mu", default="auto", help="signal mean photon number, or 'auto' (GLLP optimum)")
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

    r = sub.add_parser("run", help="simulate one link")
    r.add_argument("--distance", type=float, default=10.0, help="fiber length [km]")
    common(r)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("sweep", help="key rate vs distance")
    s.add_argument("--max-distance", type=float, default=40.0)
    s.add_argument("--step", type=float, default=5.0)
    s.add_argument("--plot", default=None, help="save a PNG of the sweep")
    common(s)
    s.set_defaults(func=cmd_sweep)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
